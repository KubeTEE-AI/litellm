# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Whether the workload RedPill's gateway evidence names is one RedPill released and signed.

RedPill's release workflow signs, for each stable gateway release, a statement of what that release measures. This
module looks the statement up by the measured compose hash, verifies its signature and compares every value of that
one release with what the verified quote and its evidence say (``kubetee_tdx_quote``, ``kubetee_redpill_evidence``).

Lookup: ``GET https://api.github.com/repos/Dstack-TEE/private-ai-gateway/attestations/sha256:<compose hash>``, public,
no token, once per compose hash this process has not matched yet. Nothing else is fetched: the Sigstore keys are the
file ``kubetee_sigstore_trusted_root.json`` in this image, which CI compares with Sigstore's own TUF repository in
every build and once a day.

The accepted signer is fixed here, not a setting: the workflow ``gateway-release.yml`` of that repository, run by
GitHub Actions for a tag ``gateway-stable-*``. A release signed by hand from a branch is refused, also RedPill's own
(their 2026-12-07 release was signed from ``main``).

Outcomes:

- ``workload_matches_signed_release``: one signed release has every compared value.
- ``workload_matches_signed_release_identity_changed``: the same, but its app id, KMS root or OS image differs from
  the last accepted release. Accepted; one WARNING line and a counter name the change, once per change. Decided for
  each release, also when two releases share one compose file.
- ``workload_differs_from_signed_release``: the compose file is a released one, but another value is not that release's.
- ``workload_has_no_signed_release``: GitHub answered, and holds no statement from the accepted signer.
- ``workload_not_compared``: no verdict: GitHub not reachable, a statement of unknown form, no verification library,
  or a signature under a Sigstore key this image does not know (counted apart: this image is too old).

What a match does NOT say: that the released code is good, or that the measured compose file fetches only what it
names. It says RedPill's release workflow vouches for exactly these measurements. Nor that the release is the newest:
an older signed one matches the same way, and with an identity accepted before it raises no alert.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import json
import logging
import re
import secrets
import ssl
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Final

import httpx

REPOSITORY: Final = "Dstack-TEE/private-ai-gateway"
REPOSITORY_URL: Final = f"https://github.com/{REPOSITORY}"
REPOSITORY_ID: Final = "1244047930"  # GitHub's number for it: a new repository under the same name has another
WORKFLOW: Final = f"{REPOSITORY_URL}/.github/workflows/gateway-release.yml"
ISSUER: Final = "https://token.actions.githubusercontent.com"
TAG: Final = re.compile(r"gateway-stable-[0-9A-Za-z._-]{1,64}")
PAYLOAD_TYPE: Final = "application/vnd.in-toto+json"
STATEMENT_TYPE: Final = "https://in-toto.io/Statement/v1"
PREDICATE_FAMILY: Final = f"{REPOSITORY_URL}/gateway-measurements/"
PREDICATE_TYPE: Final = f"{PREDICATE_FAMILY}v2"
SCHEMA: Final = "gateway-measurements/v2"
COMPOSE_SUBJECT: Final = "app_compose.json"

LOOKUP_URL: Final = f"https://api.github.com/repos/{REPOSITORY}/attestations/sha256:"
# This API version answers with the signed bundles themselves, and GitHub supports it until 2028-03-10. The next one
# (2026-03-10) gives only links to another host, which this gateway does not contact.
LOOKUP_HEADERS: Final = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
LOOKUP_SECONDS: Final = 15.0  # the whole lookup; a request in enforce may wait for it
MAX_LOOKUP_BYTES: Final = 4 * 1024 * 1024  # two statements were 29 KB on 2026-12-24
MAX_STATEMENTS: Final = 8  # signatures verified per lookup
# GitHub allows 60 lookups an hour per address without a token, for all processes behind it.
LOOKUPS_PER_HOUR: Final = 12
RETRY_FIRST: Final = 60.0  # a compose hash without a match is looked up again after this long, then twice as long
RETRY_LONGEST: Final = 1_800.0
MAX_WORKLOADS: Final = 64  # compose hashes remembered; the oldest goes first

TRUST_ROOT: Final = Path(__file__).with_name("kubetee_sigstore_trusted_root.json")

MATCHES: Final = "workload_matches_signed_release"
MATCHES_NEW_IDENTITY: Final = "workload_matches_signed_release_identity_changed"
DIFFERS: Final = "workload_differs_from_signed_release"
UNSIGNED: Final = "workload_has_no_signed_release"
NOT_COMPARED: Final = "workload_not_compared"
ACCEPTED: Final = frozenset({MATCHES, MATCHES_NEW_IDENTITY})

_log: Final = logging.getLogger("kubetee.redpill_receipts")


@dataclass(frozen=True)
class Running:
    """What the verified quote and its evidence say is running."""

    compose_hash: str
    app_id: str
    commit: str
    images: frozenset[str]  # every image the measured compose file names
    kms_root: str
    kms_ca: str
    os_image_hash: str
    registers: Mapping[str, str]
    tls_keys: frozenset[str]  # SPKI digests the attested keyset lists for our host


@dataclass(frozen=True)
class Release:
    """The values one signed statement gives for one release."""

    tag: str
    compose_hash: str
    app_id: str
    commit: str
    launcher_image: str
    kms_root: str
    kms_ca: str
    os_image_hash: str
    mrtd: str
    rtmr0: str
    rtmr1: str
    rtmr2: str
    tls_key: str  # for our host


@dataclass(frozen=True)
class Identity:
    """What stays the same from release to release until RedPill moves its gateway."""

    app_id: str
    kms_root: str
    os_image_hash: str


# The identity of gateway-stable-2026-12-24, running when this image was made. Without it a restart would forget a
# change: a new process measures the first release it accepts against this one.
REFERENCE_IDENTITY: Final = Identity(
    app_id="6d86f66284694c6aa0db98edcf538248aeb3f10f",
    kms_root="026f8ca0d039b0b110583a126420fbc738c5bea4870175a2247f8ea22044635bee",
    os_image_hash="e6cd2f2dad00b90830f6e4b647d98056e580590adbf70b3449830c6e69de7ca5",
)


@dataclass(frozen=True)
class ReleaseCheck:
    """One of the outcomes above, and text made of public values only."""

    outcome: str
    reason: str
    trust_root_outdated: bool = False


class SignerRefused(Exception):
    """The certificate is genuine, but of another signer than the accepted one."""


class SignatureInvalid(Exception):
    """The bundle does not verify under the Sigstore keys of this image."""


class TrustRootOutdated(Exception):
    """The bundle names a Sigstore key this image does not know."""


class UnknownForm(Exception):
    """The statement, or the answer that carries it, has a form this module does not read."""


# --- signature ------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _verifier() -> Any:
    from sigstore.models import TrustedRoot
    from sigstore.verify import Verifier
    return Verifier(trusted_root=TrustedRoot.from_file(str(TRUST_ROOT)))  # makes no request


def assert_library() -> None:
    """Raise unless the verification library and the trust root load (enforce at gateway start)."""
    try:
        _verifier()
        _known_keys()
    except ImportError as error:
        raise RuntimeError(f"RedPill release check: {error.name} is not installed") from None
    except Exception as error:
        raise RuntimeError(
            f"RedPill release check: the Sigstore trust root does not load ({type(error).__name__})") from None


class _AcceptedSigner:
    """The library calls ``verify`` once the certificate has chained to Sigstore's CA."""

    tag = ""

    def verify(self, cert: Any) -> None:
        from cryptography import x509
        from sigstore.errors import VerificationError
        from sigstore.verify import policy
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        uris = names.get_values_for_type(x509.UniformResourceIdentifier)
        prefix = f"{WORKFLOW}@refs/tags/"
        if len(names) != 1 or len(uris) != 1 or not uris[0].startswith(prefix):
            raise SignerRefused("signed, but not by the release workflow for a tag")
        tag = uris[0][len(prefix):]
        if not TAG.fullmatch(tag):
            raise SignerRefused("signed by the release workflow, but not for a gateway-stable tag")
        try:
            policy.AllOf([
                policy.OIDCIssuerV2(ISSUER), policy.OIDCBuildSignerURI(uris[0]),
                policy.OIDCSourceRepositoryURI(REPOSITORY_URL), policy.OIDCSourceRepositoryIdentifier(REPOSITORY_ID),
                policy.OIDCSourceRepositoryRef(f"refs/tags/{tag}"),
            ]).verify(cert)
        except VerificationError:
            raise SignerRefused("signed, but the certificate names another issuer, repository or ref") from None
        self.tag = tag


def _certificate(der: str) -> Any:
    from cryptography import x509
    return x509.load_der_x509_certificate(base64.b64decode(der, validate=True))


@functools.lru_cache(maxsize=1)
def _known_keys() -> tuple[frozenset[str], frozenset[bytes], frozenset[bytes]]:
    """What the trust root names: transparency logs, certificate logs, and the certificate authorities' key ids."""
    from cryptography import x509
    root = json.loads(TRUST_ROOT.read_bytes())
    authorities = [_certificate(certificate["rawBytes"]) for authority in root["certificateAuthorities"]
                   for certificate in authority["certChain"]["certificates"]]
    return (frozenset(log["logId"]["keyId"] for log in root["tlogs"]),
            frozenset(base64.b64decode(log["logId"]["keyId"]) for log in root["ctlogs"]),
            frozenset(authority.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value.digest
                      for authority in authorities))


def unknown_key(bundle: Mapping[str, Any]) -> str | None:
    """Which Sigstore key a bundle names that the trust root does not have. Decides nothing: it explains a failure."""
    from cryptography import x509
    logs, certificate_logs, authorities = _known_keys()
    material = bundle["verificationMaterial"]
    if any(entry["logId"]["keyId"] not in logs for entry in material.get("tlogEntries") or []):
        return "transparency log"
    extensions = _certificate(material["certificate"]["rawBytes"]).extensions
    if extensions.get_extension_for_class(x509.AuthorityKeyIdentifier).value.key_identifier not in authorities:
        return "certificate authority"
    stamps = extensions.get_extension_for_class(x509.PrecertificateSignedCertificateTimestamps).value
    if any(stamp.log_id not in certificate_logs for stamp in stamps):
        return "certificate log"
    return None


def verify_bundle(bundle: Mapping[str, Any]) -> tuple[str, bytes]:
    """The tag it was signed for and the signed statement. Runs without a network."""
    from sigstore.errors import Error
    from sigstore.models import Bundle
    signer = _AcceptedSigner()
    try:
        kind, payload = _verifier().verify_dsse(Bundle.from_json(json.dumps(bundle)), signer)
    except SignerRefused:
        raise
    except (Error, ValueError) as error:
        try:
            unknown = unknown_key(bundle)
        except Exception:  # noqa: BLE001 -- a bundle too malformed to name its keys is simply not valid
            unknown = None
        if unknown is not None:
            raise TrustRootOutdated(unknown) from None
        raise SignatureInvalid(type(error).__name__) from None
    if kind != PAYLOAD_TYPE:
        raise UnknownForm("the signed payload is not an in-toto statement")
    return signer.tag, payload


# --- statement ------------------------------------------------------------------------------------------------------

def _statement(bundle: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"], validate=True))


def read_statement(payload: bytes, tag: str, compose_hash: str, host: str) -> Release:
    """The release a verified statement describes, if it is the one for ``compose_hash``."""
    try:
        document = json.loads(payload)
        if document["_type"] != STATEMENT_TYPE or document["predicateType"] != PREDICATE_TYPE:
            raise UnknownForm("the signed statement has another type or version")
        predicate = document["predicate"]
        app, kms, image = predicate["app"], predicate["kms"], predicate["os"]
        subjects = [subject["digest"]["sha256"] for subject in document["subject"]
                    if subject.get("name") == COMPOSE_SUBJECT]
        release = Release(
            tag=predicate["release"], compose_hash=app["compose_hash"], app_id=app["app_id"],
            commit=app["repo_commit"], launcher_image=app["launcher_image"], kms_root=kms["k256_public_key"],
            kms_ca=kms["ca_public_key"], os_image_hash=image["image_hash"], mrtd=image["mrtd"], rtmr0=image["rtmr0"],
            rtmr1=image["rtmr1"], rtmr2=image["rtmr2"], tls_key=predicate["tls"][host])
    except (LookupError, TypeError, ValueError, AttributeError):
        raise UnknownForm("the signed statement lacks a value this gateway compares") from None
    if predicate.get("schema") != SCHEMA or not all(
            isinstance(getattr(release, item.name), str) for item in fields(Release)):
        raise UnknownForm("the signed statement has another schema")
    if release.tag != tag or subjects != [compose_hash] or release.compose_hash != compose_hash:
        raise UnknownForm("the signed statement does not agree with itself or with the lookup")
    return release


def differences(release: Release, running: Running) -> list[str]:
    """The names of the values of ``release`` that are not the running ones."""
    pairs = {
        "compose file": release.compose_hash == running.compose_hash,
        "app id": release.app_id == running.app_id,
        "commit": release.commit == running.commit,
        "launcher image": release.launcher_image in running.images,
        "KMS root": release.kms_root == running.kms_root,
        "KMS CA key": release.kms_ca == running.kms_ca,
        "OS image": release.os_image_hash == running.os_image_hash,
        "MRTD": release.mrtd == running.registers.get("mrtd"),
        "RTMR0": release.rtmr0 == running.registers.get("rtmr0"),
        "RTMR1": release.rtmr1 == running.registers.get("rtmr1"),
        "RTMR2": release.rtmr2 == running.registers.get("rtmr2"),
        "TLS key": running.tls_keys == {release.tls_key},
    }
    return [name for name, equal in pairs.items() if not equal]


# --- lookup ---------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


async def fetch_statements(compose_hash: str) -> tuple[int, bytes]:
    """GitHub's answer for one compose hash. A client per lookup: there are a few a month.

    GitHub's cache keeps an answer for a minute without regard to the API version asked for, so another caller's
    request could decide the form of ours. The random parameter, which GitHub ignores, gives each lookup its own entry.
    """
    url = f"{LOOKUP_URL}{compose_hash}?per_page=100&fresh={secrets.token_hex(8)}"
    context = await asyncio.to_thread(_ssl_context)
    async with (httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(verify=context), timeout=LOOKUP_SECONDS,
                                  follow_redirects=False) as client,
                client.stream("GET", url, headers=LOOKUP_HEADERS) as response):
        chunks: list[bytes] = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > MAX_LOOKUP_BYTES:
                raise httpx.ReadError("answer larger than the limit")
            chunks.append(chunk)
        return response.status_code, b"".join(chunks)


@dataclass(frozen=True)
class Lookup:
    """The signed releases of one compose hash, and the verdict when none of them matches."""

    releases: tuple[Release, ...]
    otherwise: ReleaseCheck | None = None  # None: they were all read, so what does not match differs


def read_answer(body: bytes, compose_hash: str, host: str,
                verify: Callable[[Mapping[str, Any]], tuple[str, bytes]] = verify_bundle) -> Lookup:
    """Verify the statements in GitHub's answer."""
    releases: list[Release] = []
    refused: list[str] = []
    unread: list[ReleaseCheck] = []
    try:
        entries = json.loads(body)["attestations"]
        if any("bundle" not in entry and "bundle_url" in entry for entry in entries):
            return Lookup((), ReleaseCheck(
                NOT_COMPARED, "GitHub's answer links to the statements instead of holding them"))
        bundles = [entry["bundle"] for entry in entries]
        # GitHub keeps statements of other kinds for the same digest, such as its own release attestation.
        candidates = [bundle for bundle in bundles
                      if str(_statement(bundle)["predicateType"]).startswith(PREDICATE_FAMILY)]
    except (LookupError, TypeError, ValueError, AttributeError, RecursionError):
        return Lookup((), ReleaseCheck(NOT_COMPARED, "GitHub's answer has a form this gateway does not read"))
    if len(candidates) > MAX_STATEMENTS:
        unread.append(ReleaseCheck(NOT_COMPARED, "GitHub holds more statements than this gateway verifies"))
    for bundle in candidates[:MAX_STATEMENTS]:
        try:
            tag, payload = verify(bundle)
            releases.append(read_statement(payload, tag, compose_hash, host))
        except SignerRefused as reason:
            refused.append(str(reason))
        except SignatureInvalid:
            refused.append("its signature does not verify")
        except TrustRootOutdated as unknown:
            unread.insert(0, ReleaseCheck(
                NOT_COMPARED, f"this image's Sigstore trust root does not know the {unknown} of the signature", True))
        except UnknownForm as reason:
            unread.append(ReleaseCheck(NOT_COMPARED, str(reason)))
        except ImportError:
            unread.append(ReleaseCheck(NOT_COMPARED, "the signature library is not installed"))
        except Exception as error:  # noqa: BLE001 -- not a verdict on the release
            unread.append(ReleaseCheck(NOT_COMPARED, f"signature check failed ({type(error).__name__})"))
    if unread:
        return Lookup(tuple(releases), unread[0])
    if releases:
        return Lookup(tuple(releases))
    return Lookup((), ReleaseCheck(
        UNSIGNED, refused[0] if refused else "GitHub holds no release statement for the compose hash"))


# --- the whole ------------------------------------------------------------------------------------------------------

def _counter(name: str, text: str, labels: tuple[str, ...] = ()) -> Any:
    try:
        from prometheus_client import REGISTRY
        from prometheus_client import Counter as PromCounter
    except ImportError:
        return None
    existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}_total")
    return existing if existing is not None else PromCounter(name, text, labels)


_prometheus_identity: Final = _counter(
    "kubetee_redpill_identity_changes",
    "Changes of RedPill's gateway identity accepted with a signed release, by changed value.", ("value",))
_prometheus_trust_root: Final = _counter(
    "kubetee_redpill_trust_root_outdated",
    "RedPill release checks without a verdict because this image's Sigstore trust root is too old.")


def _count(counter: Any, **labels: str) -> None:
    if counter is not None:
        try:
            (counter.labels(**labels) if labels else counter).inc()
        except Exception:  # noqa: BLE001 -- a metrics failure must not reach the request
            pass


@dataclass
class _Workload:
    releases: tuple[Release, ...] = ()
    otherwise: ReleaseCheck | None = None
    retry_at: float = 0.0
    failures: int = 0
    accepted: dict[Release, bool] = field(default_factory=dict)  # whether accepting it changed the identity


@dataclass
class Releases:
    """What GitHub said about each compose hash, kept for as long as the process runs."""

    host: str
    fetch: Callable[[str], Awaitable[tuple[int, bytes]]] = fetch_statements
    verify: Callable[[Mapping[str, Any]], tuple[str, bytes]] = verify_bundle
    clock: Callable[[], float] = time.monotonic
    _workloads: dict[str, _Workload] = field(default_factory=dict)
    _lookups: deque[float] = field(default_factory=lambda: deque(maxlen=LOOKUPS_PER_HOUR))
    _accepted: set[Identity] = field(default_factory=lambda: {REFERENCE_IDENTITY})
    _last: Identity = REFERENCE_IDENTITY

    async def check(self, running: Running) -> ReleaseCheck:
        """Compare the running workload with its signed release. Raises only on cancellation."""
        check = await self._check(running)
        if check.trust_root_outdated:
            _count(_prometheus_trust_root)
        return check

    async def _check(self, running: Running) -> ReleaseCheck:
        workload = self._workloads.get(running.compose_hash)
        if workload is None:
            workload = _Workload()
            while len(self._workloads) >= MAX_WORKLOADS:
                self._workloads.pop(next(iter(self._workloads)))
            self._workloads[running.compose_hash] = workload
        verdict = self._compare(workload, running)
        if verdict.outcome in ACCEPTED or self.clock() < workload.retry_at:
            return verdict
        now = self.clock()
        if len(self._lookups) == LOOKUPS_PER_HOUR and now - self._lookups[0] < 3_600:
            return verdict
        self._lookups.append(now)
        found = await self._look_up(running.compose_hash)
        # A statement verified once stays valid; a new lookup can only add another release of the same compose file.
        workload.releases = tuple(dict.fromkeys(workload.releases + found.releases))
        if found.releases or not workload.releases:
            workload.otherwise = found.otherwise
        verdict = self._compare(workload, running)
        if verdict.outcome not in ACCEPTED:
            workload.retry_at = self.clock() + min(RETRY_FIRST * 2 ** workload.failures, RETRY_LONGEST)
            workload.failures = min(workload.failures + 1, 16)
        return verdict

    async def _look_up(self, compose_hash: str) -> Lookup:
        try:
            async with asyncio.timeout(LOOKUP_SECONDS):
                status, body = await self.fetch(compose_hash)
            if status == 404:
                return Lookup((), ReleaseCheck(UNSIGNED, "GitHub holds no statement for the compose hash"))
            if status != 200:
                return Lookup((), ReleaseCheck(NOT_COMPARED, f"release lookup at GitHub: status {status}"))
            # The library's first import takes a moment, and the checks are mostly pure Python: not on the event loop.
            return await asyncio.to_thread(read_answer, body, compose_hash, self.host, self.verify)
        except Exception as error:  # noqa: BLE001 -- not a verdict on the release
            return Lookup((), ReleaseCheck(NOT_COMPARED, f"release lookup at GitHub failed ({type(error).__name__})"))

    def _compare(self, workload: _Workload, running: Running) -> ReleaseCheck:
        differing: list[tuple[Release, list[str]]] = []
        for release in workload.releases:
            unequal = differences(release, running)
            if not unequal:
                return self._accept(workload, release)
            differing.append((release, unequal))
        if workload.otherwise is not None:
            return workload.otherwise
        if not differing:
            return ReleaseCheck(NOT_COMPARED, "the release was not looked up: too many lookups in an hour")
        release, unequal = min(differing, key=lambda item: len(item[1]))
        return ReleaseCheck(DIFFERS, f"not as signed for {release.tag}: {', '.join(unequal)}")

    def _accept(self, workload: _Workload, release: Release) -> ReleaseCheck:
        changed = workload.accepted.get(release)
        if changed is None:
            identity = Identity(release.app_id, release.kms_root, release.os_image_hash)
            # Old and new gateways answer side by side during a rollout: an identity accepted before is no change.
            changed = workload.accepted[release] = identity not in self._accepted
            if changed:
                self._alert(identity)
            self._accepted.add(identity)
            self._last = identity
        outcome = MATCHES_NEW_IDENTITY if changed else MATCHES
        return ReleaseCheck(outcome, f"signed release {release.tag}")

    def _alert(self, identity: Identity) -> None:
        changes = []
        for item in fields(Identity):
            old, new = getattr(self._last, item.name), getattr(identity, item.name)
            if old != new:
                changes.append(f"{item.name} {old} -> {new}")
                _count(_prometheus_identity, value=item.name)
        _log.warning("redpill identity change accepted with a signed release: %s", "; ".join(changes))
