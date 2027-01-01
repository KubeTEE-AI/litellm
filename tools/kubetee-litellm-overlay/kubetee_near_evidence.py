# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The check of NEAR AI's TDX machines, ahead of the requests sent to them, and of the receipt after the answer.

``KUBETEE_NEAR_EVIDENCE=off|record|enforce`` (unset: off; any other value stops the start):

- ``off``: nothing here runs;
- ``record``: requests go out as with ``off``, and none waits. The checks run beside them; what they find is counted
  and logged. Where a client asks for the evidence of an answer, its receipt is checked too, and also only counted
  and logged: the client is told, as with ``off``, that no evidence is available;
- ``enforce``: a chat completion is sent only while a check of its model has passed, over a TLS connection whose key is
  named by that check or by an earlier one, up to ``LAST_PASS_FOR`` seconds old, with the same key of the model's
  machines (NEAR AI has more than one gateway). Otherwise it is answered 502 here, so that the group's next provider gets it. A
  client that asks gets the evidence (``kubetee_aci_evidence`` keeps the exchanges of a call and hands them to
  ``finding``), with the check that names the key of the connection.

**A check** (``Checks``) reads NEAR AI's public report for one model, with a nonce of this gateway and without its key:

1. every TDX quote verifies against Intel's collateral, under ``KUBETEE_NEAR_TCB_POLICY`` (the JSON form of
   ``kubetee_tdx_quote``; default: ``UpToDate`` only), and no guest runs in debug mode;
2. each quote carries the nonce, with the signing address of its machine and, for NEAR AI's gateway, its TLS key;
3. the event log replays to the quote; the start file in the report is the measured one, also by MRCONFIGID;
4. NEAR AI's signed list (``github.com/nearai/golden-measurements``; the signature is verified here, offline, with
   the Sigstore root of this image) has the operating system with these boot measurements, every image of the start
   file, the application id and the program of the key service;
5. what that list does not have is compared with ``KNOWN``, values of this module: the text of the start file, which
   decides what a machine runs and with which rights, and the public key of the key service;
6. each model machine signs the log of what it started since. Every file that log shows as running is on the list, and
   so is every image it names by digest; the number of images it names without one is stated (``images_without_digest``).
   One of the files serves the model that is asked for. Every file that a machine started or prepared since the
   list began is on it too, stopped or not: the log has commands, not their results, for a start as for a stop. A log
   does not show that a service ended by itself either: the services in ``ONE_TIME`` run once and end, and are stated
   (``one_time_tasks``) where their file is not on the list;
7. the GPU evidence carries the nonce. NVIDIA's signatures in it are not verified.

The report has to come over a connection with the TLS key of the gateway it is about; else it counts as not read.

Machines that share a signing key are one group: all of them pass, or none does. A machine without a TDX quote is not
checked, so its group does not pass (``hardware_not_checked``). Requests go to one group; the others are stated.

An entry the list announces for the next hours (NEAR AI publishes each entry four hours before it is valid) passes, and
the result says so. One the list does not have, or has revoked, does not.

**When a check runs** (``Ahead``, on ``kubetee_checks_ahead``): beside the requests, from the start of the proxy app on, for
each model that has a row. After a pass the next one starts in time to end before ``GOOD_FOR`` is over; after a check that
did not pass the pause doubles from ``RETRY_AFTER`` to ``RETRY_MAX``, to ``RETRY_DOWN_MAX`` where something could not be
read, and to ``RETRY_BUSY_MAX`` where the report route is busy, or as long as that route asks for, up to ``RETRY_MAX``.
A new or changed row is checked at once, and without a row nothing is asked. A process asks for one report at a time, and
a check asks once. With ``enforce`` the app is ready after the first checks, or after ``START_LIMIT``.

No request waits for a check while a pass is at hand, nor after a check that did not pass, nor where another provider's
row comes next: that one gets it at once. Otherwise, with ``enforce``, it waits up to ``REQUEST_WAIT`` for the check that
runs.

**While sending** (``Exchanges``): the TLS key is compared inside the handshake, before the first byte of the request.
``X-Model-Pub-Key`` names the key of the machines that were checked: NEAR AI's gateway then sends the request to a
machine with this key, or answers 421. NEAR AI does not take that header with a text completion, so with ``enforce`` none
is sent to it: the group's rows at other hosts are the only ones to choose from (``rows_for``), and a group without one
answers 400.

**The receipt** (``read_receipt``) is a signature over the SHA-256 of the request and of the answer as they were sent
and received here, by the key of the checked model machines or by that of the checked gateway: NEAR AI's gateway signs
where it changed one of the two, which it does with every stream.

Kind ``near-receipt/1`` of the evidence has ``checks`` and ``exchanges`` (``facts``). A pass does not show which files of
weights a machine loaded: ``told_to_load`` is what its running file says. A log can leave out what is older than about
seven days, except the last start of the program that starts the files and that of each file's current version
(``logs_from``: the oldest entry of each log). ``starts_logged`` counts the machines whose log has the start of the
model's own service.
"""
from __future__ import annotations

import asyncio
import base64
import contextvars
import datetime
import functools
import hashlib
import json
import logging
import os
import re
import secrets
import ssl
import struct
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import httpx

import kubetee_checks_ahead as checks_ahead
import kubetee_provider_evidence
import kubetee_redpill_receipts as receipts

if TYPE_CHECKING:  # what a check needs is imported by the check: ``off`` loads none of it
    import kubetee_tdx_quote as tdx

MODE_ENV: Final = "KUBETEE_NEAR_EVIDENCE"
TCB_POLICY_ENV: Final = "KUBETEE_NEAR_TCB_POLICY"
OFF: Final = "off"
RECORD: Final = "record"
ENFORCE: Final = "enforce"
MODES: Final = (OFF, RECORD, ENFORCE)

HOST: Final = "cloud-api.near.ai"
ORIGIN: Final = f"https://{HOST}"
CHAT_PATH: Final = "/v1/chat/completions"
SIGNATURE_PATH: Final = "/v1/signature/"
MODEL_KEY: Final = "X-Model-Pub-Key"
ANSWER_HEADER: Final = "inference-id"  # names an answer of NEAR AI; its receipt goes by the ``id`` in the body

LIST_REPOSITORY: Final = "https://github.com/nearai/golden-measurements"
LIST_URL: Final = f"{LIST_REPOSITORY}/releases/latest/download/golden-measurements.json"
LIST_SIGNATURE_URL: Final = f"{LIST_URL}.sigstore.json"
LIST_SIGNER: Final = f"{LIST_REPOSITORY}/.github/workflows/publish.yml@refs/heads/main"
LIST_HOSTS: Final = frozenset({"github.com", "release-assets.githubusercontent.com"})
FILE_HOST: Final = "raw.githubusercontent.com"

GOOD_FOR: Final = 300.0  # seconds a passed check admits requests, and on until the check that renews it has ended
RENEW_AFTER: Final = 240.0  # the next check comes this long after a pass; this and each pause below up to 15% later
LAST_PASS_FOR: Final = 1_800.0  # while the report, the list or Intel's collateral cannot be read
RETRY_AFTER: Final = 30.0  # the pause after a check that did not pass; doubled each time, up to:
RETRY_MAX: Final = 900.0  # where something was found wrong, or another kind of machine
RETRY_DOWN_MAX: Final = 120.0  # where something could not be read
RETRY_BUSY_MAX: Final = 480.0  # where the report route is busy (429); longer, up to RETRY_MAX, where it says so itself
REQUEST_WAIT: float = 5.0  # the most a request without a result waits for a check; none with another provider after it
REPORT_SECONDS: Final = 10.0
CHECK_SECONDS: Final = 60.0  # of one check, all it reads together
# The checks ahead of requests (``Ahead``).
LOOK_EVERY: Final = 15.0  # seconds between two looks at a model; a look asks for nothing before a check is due
START_LIMIT: Final = 60.0  # the longest a start is held: one check, and another where the first could not read
LIST_EVERY: Final = 1_800.0
LIST_AGAIN: Final = 600.0  # the earliest next try after a miss or a failure, while a list is held
LIST_LAST: Final = 86_400.0  # a verified list that cannot be read again is used for this long
ANNOUNCED_FOR: Final = 5 * 3_600.0  # an entry further ahead than this is not taken as announced
RECEIPT_AGAIN: Final = 0.5
ANSWER_LASTS: Final = 1_800.0  # ``record``: the longest a receipt's check waits for the end of the answer
MAX_REPORT_BYTES: Final = 8 * 1024 * 1024
MAX_LIST_BYTES: Final = 8 * 1024 * 1024
MAX_FILE_BYTES: Final = 2 * 1024 * 1024
MAX_RECEIPT_BYTES: Final = 64 * 1024
MAX_ANSWER_BYTES: Final = 32 * 1024 * 1024  # of a whole answer, kept until its receipt was asked for
MAX_MACHINES: Final = 32
MAX_FILES: Final = 16

# What a check found. The first two pass. TEMPORARY: nothing was found wrong, something could not be read.
VERIFIED: Final = "verified"
VERIFIED_ANNOUNCED: Final = "verified_announced"
PASSES: Final = (VERIFIED, VERIFIED_ANNOUNCED)
REFUSALS: Final = ("quote_invalid", "firmware_not_current", "identity_mismatch", "evidence_contradiction", "not_listed",
                   "revoked", "wrong_model", "hardware_not_checked", "start_file_unknown", "key_service_unknown")
TEMPORARY: Final = frozenset({"report_unavailable", "list_unavailable", "collateral_unavailable"})
# What a receipt says of an answer.
BY_MODEL: Final = "signed_by_model"
BY_GATEWAY: Final = "signed_by_gateway"
MISMATCH: Final = "receipt_mismatch"
UNAVAILABLE: Final = "receipt_unavailable"
OTHER_PROVIDER: Final = "other_serving_provider"
OTHER_ANSWER: Final = "the receipt is for another answer"

KIND: Final = "near-receipt/1"
LISTED, ANNOUNCED = "listed", "announced"

_log: Final = logging.getLogger("kubetee.near_evidence")
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_ADDRESS: Final = re.compile(r"0x[0-9a-f]{40}")
_ANSWER_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,128}")
# An image by digest, as the list's guide reads them (docs/reading.md, section 4.1): name, an optional tag, digest.
_IMAGE: Final = re.compile(
    r"([A-Za-z0-9][A-Za-z0-9._/-]*(?::[0-9]+/[A-Za-z0-9._/-]+)?)(?::[A-Za-z0-9._-]+)?@(sha256:[0-9a-f]{64})")
_DIGEST: Final = re.compile(r"@sha256:[0-9a-f]{64}")
_HOST_LABEL: Final = re.compile(r"((?:INSTANCE_LABEL|REPLICA_STATE_HOST_ID)=)[A-Za-z0-9-]+")
_COMMENT: Final = re.compile(r"(?:\A|(?<=[ \t\r\n]))#[^\r\n]*")
_REPOSITORY: Final = re.compile(r"https://github\.com/([\w-]+/[\w.-]+)")
_FILE_PATH: Final = re.compile(r"(?!.*\.\.)[\w-][\w./-]{0,255}")
_WEIGHTS: Final = r"models--([\w.-]+?)--([\w.-]+)/snapshots/([0-9a-f]{40})\s+--served-model-name[\s=]+{model}(?=\s|$)"


def mode_from_env() -> str:
    """The state the setting names. Unset or empty is ``off``; any other unknown value refuses the start."""
    value: Final = os.environ.get(MODE_ENV, "").strip().lower()
    if value and value not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}")
    return value or OFF


MODE: str = mode_from_env()


def tcb_policy() -> tdx.TcbPolicy:
    """The TCB policy NEAR AI's machines are held to; ValueError when the setting does not parse."""
    import kubetee_tdx_quote as tdx
    try:
        return tdx.parse_policy(os.environ.get(TCB_POLICY_ENV))
    except ValueError as error:  # the shared parser names its own setting
        raise ValueError(str(error).replace(tdx.POLICY_ENV, TCB_POLICY_ENV)) from None


def assert_from_env() -> str:
    """The start check of the entrypoint: the settings are readable and, unless off, the checks can run."""
    mode: Final = mode_from_env()
    if mode != OFF:
        import yaml  # noqa: F401 -- LiteLLM's own dependency; the start and running files are read with it

        import kubetee_redpill_evidence as measured
        import kubetee_redpill_release as release
        import kubetee_tdx_quote as tdx
        tcb_policy()
        tdx.collateral_url()
        tdx.assert_library()
        measured.assert_library()
        release.assert_library()
    return f"{MODE_ENV}={mode}"


class Refused(Exception):
    """A check did not pass. ``outcome`` is one of the words above; ``reason`` is text of this module, with at most
    names and digests of the public list or report. ``busy``: the seconds a server that is busy asks to be left alone."""

    def __init__(self, outcome: str, reason: str, busy: float | None = None) -> None:
        super().__init__(f"{outcome}: {reason}")
        self.outcome = outcome
        self.reason = reason
        self.busy = busy


# --- what NEAR AI's list does not have ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Known:
    """Values this gateway compares with, where NEAR AI's list has none."""
    start_texts: Mapping[str, frozenset[str]]  # ``start_text_sha256`` of the start files that were read, by kind of machine
    key_service: str  # the public key of the service that gives the machines their keys


# From NEAR AI's public reports of 2026-12-31. The four start files were read whole. All their images are named by digest,
# or by a variable that the machine's own programs set to one. NEAR AI's launcher can later replace two of them, the program
# that starts the files and the one that sends logs, by images that a workflow of their repository signed.
# Another text is refused until it was read and its value is here: ``start_file_unknown`` names the value.
KNOWN: Known = Known(
    start_texts={
        "cloud_api": frozenset({"ce9c79c25e7e3dfa6439240a66ab1c385f80ff85f0a520dc8156fc0635acc718"}),
        "inference": frozenset({"bc5b41e79c56360aae73fe73b91f5783ec1582355f2cd30f98671c7aac9f5488",
                                "24b047efc091ecb55c3df834a611833c7ae9574fb529372c338bf49057335335",
                                "5f459d749d323eb59f22ceddf00e7ba198acf71757424844045f12321a9e69a7"})},
    key_service="3059301306072a8648ce3d020106082a8648ce3d03010703420004394aaed2c745e6a457cb835f7f47423f57ff3ead71b92abff6bdc14"
                "d905b319f2e13961b42c50740dae4498d9c51dd7a2e227660c9e5c504083cda06b6c11682")


def start_text_sha256(text: str) -> str:
    """The SHA-256 of a start file without what differs between machines that run the same: the digests, which are looked
    up on the list, and the name of the host in two labels. With sed: ``s/@sha256:[0-9a-f]{64}/@sha256:*/g`` and
    ``s/(INSTANCE_LABEL|REPLICA_STATE_HOST_ID)=[A-Za-z0-9-]+/\\1=*/g``."""
    return hashlib.sha256(_HOST_LABEL.sub(r"\1*", _DIGEST.sub("@sha256:*", text)).encode()).hexdigest()


# --- counters -------------------------------------------------------------------------------------------------------

_counts: Final[Counter[tuple[str, str]]] = Counter()
_prometheus: Final[Mapping[str, Any]] = {name: receipts._check_counter(f"kubetee_near_{name}", text, (label,)) for name, label, text in (
    ("checks", "outcome", "Checks of NEAR AI's gateway and model machines, by outcome."),
    ("requests", "outcome", "Requests for NEAR AI, by whether a check admitted them."),
    ("receipts", "outcome", "Receipts of NEAR AI that a client asked for, by outcome."),
    ("waits", "outcome", "Requests that found no result of a check and waited for one, by what came of it."),
    ("others", "outcome", "Groups of machines with another signing key than the one asked for, in reports that passed, by outcome."),
    ("changes", "value", "Changes of a value that a passed check states and does not compare, by value."))}


def _count(what: str, outcome: str, reason: str = "", *, level: int = logging.INFO) -> None:
    _counts[(what, outcome)] += 1
    if _prometheus[what] is not None:
        try:
            _prometheus[what].labels(outcome).inc()
        except Exception:  # noqa: BLE001, S110 -- a metrics failure must not reach the request
            pass
    if reason or level > logging.INFO:
        _log.log(level, "near evidence: %s=%s %s", what, outcome, reason)


def counts(what: str) -> dict[str, int]:
    return {outcome: number for (kind, outcome), number in _counts.items() if kind == what}


# --- the signed list ------------------------------------------------------------------------------------------------

def _time(value: object) -> float:
    parsed: Final = datetime.datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        raise ValueError("a time without a zone")
    return parsed.timestamp()


LIST_BEGAN: Final = _time("2026-12-11T20:39:17Z")  # the first entries: what machines started before is on no list


@dataclass(frozen=True)
class SignedList:
    """NEAR AI's list, once its signature verified."""
    document: Mapping[str, Any] = field(repr=False)
    sha256: str
    published_at: float


def verify_list(body: bytes, signature: bytes) -> SignedList:
    """The list these bytes hold, if NEAR AI's publishing workflow signed them. Makes no request."""
    from sigstore.errors import Error
    from sigstore.models import Bundle
    from sigstore.verify import policy

    import kubetee_redpill_release as release
    try:
        release._verifier().verify_artifact(
            body, Bundle.from_json(signature), policy.Identity(identity=LIST_SIGNER, issuer=release.ISSUER))
    except (Error, ValueError) as error:
        raise Refused("list_unavailable", f"the signature of the list does not verify ({type(error).__name__})") from None
    try:
        document: Final = receipts.parse_json(body)
        if document["environment"] != "prod" or document["schema_version"] != 1:
            raise ValueError("another list")
        for part in ("images", "compose_files", "os_images", "keys"):
            if not isinstance(document[part], dict):
                raise TypeError(part)
        return SignedList(document, receipts.sha256_hex(body), _time(document["published_at"]))
    except (LookupError, TypeError, ValueError):
        raise Refused("list_unavailable", "the list has another form than this gateway reads") from None


class Lookups:
    """Lookups in one list at one time. ``announced``: whether one of them is not valid yet."""

    def __init__(self, signed: SignedList, now: float) -> None:
        self.signed: Final = signed
        self.now: Final = now
        self.announced = False

    def need(self, entry: object, what: str) -> Mapping[str, Any]:
        """The entry, if it counts now or is announced; else ``Refused``."""
        if not isinstance(entry, Mapping):
            raise Refused("not_listed", f"the list has no entry for {what}")
        try:
            revoked: Final = entry.get("revoked_at") is not None and _time(entry["revoked_at"]) <= self.now
            ahead: Final = _time(entry["valid_from"]) - self.now
        except (LookupError, TypeError, ValueError):
            raise Refused("not_listed", f"the list's entry for {what} has no readable time") from None
        if revoked:
            raise Refused("revoked", f"the list has revoked {what}")
        if ahead > ANNOUNCED_FOR:
            raise Refused("not_listed", f"the list's entry for {what} is not valid yet")
        self.announced = self.announced or ahead > 0
        return entry

    def images(self, found: Iterable[tuple[str, str]]) -> None:
        for name, digest in sorted(set(found)):
            versions = self.signed.document["images"].get(name)
            self.need(versions.get(digest) if isinstance(versions, Mapping) else None, f"image {name}@{digest[:19]}")

    def system(self, quote: tdx.VerifiedQuote, image_hash: str, kind: str) -> None:
        """The measured operating system is on the list for this kind of machine, with these boot registers. They hold
        the machine's shape too (processors, memory, GPUs), so the list's description of it is not compared."""
        entry: Final = self.need(self.signed.document["os_images"].get(image_hash), f"operating system {image_hash[:12]}")
        if entry.get("kind") != kind:
            raise Refused("not_listed", "the operating system is listed for another kind of machine")
        names: Final = ("mrtd", "rtmr0", "rtmr1", "rtmr2")
        registers: Final = quote.registers()
        for shape in entry["shapes"]:
            if all(shape.get(name) == registers[name] for name in names):
                self.need({"valid_from": entry["valid_from"], **shape}, "this machine shape")
                return
        raise Refused("not_listed", "the list has no such boot measurements for the operating system")

    def keys(self, app_id: str, key_service: str, kind: str) -> None:
        listed: Final = self.signed.document["keys"]
        if app_id != listed["app_ids"].get(kind):
            raise Refused("not_listed", "the application id is not the listed one")
        if key_service not in listed["accepted_mr_kms"]:
            raise Refused("not_listed", "the key service is not a listed one")


def images_in(text: str) -> set[tuple[str, str]]:
    """Every image a text names by digest, under the name the list uses."""
    found = set()
    for name, digest in _IMAGE.findall(text):
        short = re.sub(r"^(?:docker\.io|index\.docker\.io|registry-1\.docker\.io)/", "", name.lower())
        found.add((short.removeprefix("library/"), digest))
    return found


# --- one machine ----------------------------------------------------------------------------------------------------

def _loaded(value: Any) -> Any:
    """Parts of a report are JSON inside a JSON string."""
    return json.loads(value) if isinstance(value, str) else value


def _hex(value: str) -> bytes:
    return bytes.fromhex(value.removeprefix("0x"))


def _yaml(text: str) -> Mapping[str, Any]:
    import yaml
    document: Final = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # noqa: S506 -- both are safe
    if not isinstance(document, dict) or not isinstance(document.get("services"), dict):
        raise ValueError("not a compose file")
    return document


def _event_log(log: Any) -> list[dict[str, Any]]:
    """The log with the digests of its runtime events: a report leaves them empty."""
    return [{**event, "digest": hashlib.sha384(
        struct.pack("<I", event["event_type"]) + b":" + event["event"].encode() + b":" + bytes.fromhex(event["event_payload"])
    ).hexdigest()} if event["imr"] == 3 and not event["digest"] else event for event in _loaded(log)]


def _events(log: Any, quote: tdx.VerifiedQuote) -> dict[str, bytes]:
    import kubetee_redpill_evidence as measured
    return measured._measured_events({"event_log": _event_log(log)}, quote.registers())


def address_of(public_key: bytes) -> str:
    """The address of an uncompressed secp256k1 key, without its first byte: the end of its Keccak-256."""
    import kubetee_redpill_evidence as measured
    if len(public_key) != 64:
        raise ValueError("not a public key of 64 bytes")
    keccak: Final = measured._libraries()[0]
    return "0x" + keccak.new(digest_bits=256, data=public_key).digest()[-20:].hex()


def _start_file(info: Mapping[str, Any], events: Mapping[str, bytes], lookups: Lookups, kind: str) -> str:
    """The measured start file's SHA-256. Its text is one that was read here, and every image it names is on the list."""
    text: Final = _loaded(info["tcb_info"])["app_compose"]
    digest: Final = hashlib.sha256(text.encode()).digest()
    if digest != events["compose-hash"]:
        raise Refused("evidence_contradiction", "the start file is not the measured one")
    read: Final = start_text_sha256(text)
    if read not in KNOWN.start_texts[kind]:
        raise Refused("start_file_unknown", f"the start file has a text that is not known here: {read}")
    application: Final = json.loads(text)
    parts: Final = f"{application['docker_compose_file']}\n{application.get('pre_launch_script', '')}"
    if len(_IMAGE.findall(parts)) != len(_DIGEST.findall(text)):  # each digest that was left out above is looked up
        raise Refused("evidence_contradiction", "a digest of the start file is not one of an image")
    lookups.images(images_in(parts))  # of the whole text, comments too, as the list's guide says
    return digest.hex()


def _machine(entry: Mapping[str, Any], quote: tdx.VerifiedQuote, lookups: Lookups, kind: str) -> tuple[dict[str, bytes], str]:
    """The checks a gateway and a model machine share: its measured events, and its start file's SHA-256."""
    import kubetee_redpill_evidence as measured
    info: Final = _loaded(entry["info"])
    events: Final = _events(entry["event_log"], quote)
    measured._config_id(events, quote.registers())
    lookups.system(quote, events["os-image-hash"].hex(), kind)
    lookups.keys(events["app-id"].hex(), events["mr-kms"].hex(), kind)
    if json.loads(events["key-provider"]) != {"name": "kms", "id": KNOWN.key_service}:
        raise Refused("key_service_unknown", "the machine has its keys from a key service that is not known here")
    return events, _start_file(info, events, lookups, kind)


def _bound(quote: tdx.VerifiedQuote, first: bytes, nonce: str, what: str) -> None:
    if quote.report_data[:32] != first:
        raise Refused("identity_mismatch", f"the quote does not carry {what}")
    if quote.report_data[32:] != bytes.fromhex(nonce):
        raise Refused("identity_mismatch", "the quote does not carry the nonce of this check")


def _address(entry: Mapping[str, Any]) -> str:
    address: Final = str(entry["signing_address"]).lower()
    if _ADDRESS.fullmatch(address) is None or entry["signing_algo"] != "ecdsa":
        raise Refused("identity_mismatch", "the report names no ECDSA signing address")
    return address


def _tls_key(entry: Mapping[str, Any]) -> str:
    key: Final = str(entry.get("tls_cert_fingerprint") or "").lower().removeprefix("0x")
    if _HEX64.fullmatch(key) is None:
        raise Refused("identity_mismatch", "the report names no TLS key")
    return key


def _with_tls_key(address: str, key: str) -> bytes:
    return hashlib.sha256(_hex(address) + bytes.fromhex(key)).digest()


@dataclass(frozen=True)
class Gateway:
    address: str
    tls_spki_sha256: str
    start_file: str


def check_gateway(entry: Mapping[str, Any], quote: tdx.VerifiedQuote, nonce: str, lookups: Lookups) -> Gateway:
    address: Final = _address(entry)
    key: Final = _tls_key(entry)
    _bound(quote, _with_tls_key(address, key), nonce, "the gateway's address and TLS key")
    return Gateway(address, key, _machine(entry, quote, lookups, "cloud_api")[1])


@dataclass(frozen=True)
class RunningFile:
    """A file a machine runs, by the list: where it is published, and the services of it that the log shows."""
    sha256: str
    path: str
    commit: str
    repository: str
    services: frozenset[str]


OneTime = tuple[str, str, str]  # path, SHA-256 and service

# Services that run once and end (``restart: "no"`` and a script with an end), read in the published file with this hash.
# Their file is from before the list. Every other service of a file that is not on the list is refused.
ONE_TIME: Final[frozenset[OneTime]] = frozenset({
    ("prod/GLM-5.3-Flash-SGL-TP4.yaml", "b2d8b87cf185ff809f662ce276c2487da852e9903fe5fe0f0dbc3980af49f4ba", "hf-cleanup"),
})


@dataclass(frozen=True)
class Machine:
    instance: str
    address: str
    public_key: str
    start_file: str
    gpus: int
    files: tuple[RunningFile, ...]
    one_time: tuple[OneTime, ...]
    log_from: float  # of the oldest entry in its log
    unlisted_before: int  # starts, before the list began, of files that are not on it


ALL: Final = "*"  # a start or stop that names no service is of all of them


def _listed(path: str, digest: str, lookups: Lookups, what: str) -> Mapping[str, Any]:
    """The list's entry for a file under this path."""
    entry: Final = lookups.need(lookups.signed.document["compose_files"].get(digest), f"{what} {path[:80]} ({digest[:12]})")
    if entry["path"] != path:
        raise Refused("not_listed", f"a {what} is listed under another path")
    return entry


def _history(actions: Sequence[Mapping[str, Any]], lookups: Lookups) -> int:
    """Everything a machine was told to start or prepare since the list began is on it; how many starts before that are
    not. To prepare a file (``compose_stage``) builds its images, which runs commands of the file."""
    managers: Final = [action for action in actions if action["action"] == "compose_manager_started"]
    for manager in managers:  # the program that starts the files may have updated itself
        if _time(manager["timestamp"]) >= LIST_BEGAN or manager is managers[-1]:
            found = images_in(str(manager.get("image")))
            if not found:
                raise Refused("not_listed", "the log names no image of the program that starts the files")
            lookups.images(found)
    before = 0
    for action in actions:
        if action["action"] in ("compose_up", "compose_stage"):
            digest = str(action.get("file_sha256"))
            if _time(action["timestamp"]) >= LIST_BEGAN:
                _listed(str(action.get("file")), digest, lookups, "file started since the list began")
            elif action["action"] == "compose_up" and digest not in lookups.signed.document["compose_files"]:
                before += 1
    return before


def _running(actions: Sequence[Mapping[str, Any]], lookups: Lookups) -> tuple[tuple[RunningFile, ...], tuple[OneTime, ...]]:
    """The files a machine runs, and the services of ``ONE_TIME`` it once started. The last start of each service counts,
    not only of each file: a start of one service leaves the others as an earlier version of the file started them."""
    started: dict[tuple[str, str], str | None] = {}
    for action in actions:
        name, path = action["action"], action.get("file")
        if name not in ("compose_up", "compose_down"):
            continue
        services = [str(service) for service in action.get("services") or (ALL,)]
        if name == "compose_down" or ALL in services:
            for key in [key for key in started if key[0] == path and (ALL in services or key[1] in services)]:
                del started[key]
        if name == "compose_up":
            started.update({(str(path), service): action.get("file_sha256") for service in services})
    files: dict[tuple[str, str], set[str]] = {}
    for (path, service), digest in started.items():
        files.setdefault((path, str(digest)), set()).add(service)
    if len(files) > MAX_FILES:
        raise Refused("evidence_contradiction", "the log shows too many running files")
    running: list[RunningFile] = []
    one_time: list[OneTime] = []
    for (path, digest), services in sorted(files.items()):
        tasks = [(path, digest, service) for service in sorted(services)]
        if digest not in lookups.signed.document["compose_files"] and ONE_TIME.issuperset(tasks):
            one_time.extend(tasks)
            continue
        listed = _listed(path, digest, lookups, "running file")
        running.append(RunningFile(digest, path, listed["commit"], listed["repo"], frozenset(services)))
    if not running:
        raise Refused("evidence_contradiction", "the log shows no running file")
    return tuple(running), tuple(one_time)


def check_machine(entry: Mapping[str, Any], quote: tdx.VerifiedQuote, log_quote: tdx.VerifiedQuote, nonce: str,
                  model: str, lookups: Lookups) -> Machine:
    if entry["model_name"] != model:
        raise Refused("wrong_model", "the report is about another model")
    address: Final = _address(entry)
    public_key: Final = str(entry["signing_public_key"]).lower().removeprefix("0x")
    if address_of(bytes.fromhex(public_key)) != address:
        raise Refused("identity_mismatch", "the public key does not give the signing address")
    # Asked for TLS keys, a machine puts its own beside the address. Nothing connects to it: only the address is used.
    first: Final = (_hex(address).ljust(32, b"\0") if entry.get("tls_cert_fingerprint") is None
                    else _with_tls_key(address, _tls_key(entry)))
    _bound(quote, first, nonce, "the machine's signing address")
    events, start_file = _machine(entry, quote, lookups, "inference")

    log: Final = _loaded(entry["compose_manager_attestation"])
    stated: Final = json.dumps(log["actions"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    _bound(log_quote, hashlib.sha256(stated).digest(), nonce, "the log of started files")
    ours, theirs = quote.registers(), log_quote.registers()
    if any(ours[name] != theirs[name] for name in ours if name != "rtmr3") or (
            _events(log["event_log"], log_quote)["instance-id"] != events["instance-id"]):
        raise Refused("identity_mismatch", "the log of started files comes from another machine")

    gpus: Final = _loaded(entry["nvidia_payload"])["evidence_list"]
    # Each GPU's part begins with the question it answers: four bytes and the nonce.
    if not gpus or any(base64.b64decode(gpu["evidence"][:48])[4:36] != bytes.fromhex(nonce) for gpu in gpus):
        raise Refused("identity_mismatch", "the GPU evidence does not carry the nonce of this check")
    actions: Final = sorted(log["actions"], key=lambda action: _time(action["timestamp"]))
    running, one_time = _running(actions, lookups)
    return Machine(events["instance-id"].hex(), address, public_key, start_file, len(gpus), running, one_time,
                   _time(actions[0]["timestamp"]), _history(actions, lookups))


@dataclass(frozen=True)
class FileFacts:
    """What the text of a running file says: its images, and what serves the model."""
    images: frozenset[tuple[str, str]]
    model_services: frozenset[str]
    weights: frozenset[str]  # repository@revision
    without_digest: frozenset[str]  # what its services name as their image without a digest: a tag, or a variable


def _command(service: Any) -> str:
    command: Final = service.get("command") if isinstance(service, Mapping) else None
    return " ".join(map(str, command)) if isinstance(command, list) else str(command or "")


def read_file(body: bytes, sha256: str, model: str) -> FileFacts:
    """The facts of a file with this SHA-256. ``Refused`` for another text."""
    if hashlib.sha256(body).hexdigest() != sha256:
        raise Refused("evidence_contradiction", "the published text of a running file has another hash")
    text: Final = body.decode()
    served: Final = re.compile(rf"--served-model-name[\s=]+{re.escape(model)}(?=\s|$)")
    weights: Final = re.compile(_WEIGHTS.replace("{model}", re.escape(model)))
    services: Final = _yaml(text)["services"]
    commands: Final = {str(name): _command(service) for name, service in services.items()}
    named: Final = {str(service["image"]) for service in services.values() if isinstance(service, Mapping) and "image" in service}
    serving: Final = {name: command for name, command in commands.items() if served.search(command)}
    return FileFacts(frozenset(images_in(_COMMENT.sub("", text))), frozenset(serving), frozenset(
        f"{owner}/{name}@{revision}" for command in serving.values() for owner, name, revision in weights.findall(command)),
        frozenset(name for name in named if _DIGEST.search(name) is None))


# --- one report -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Pass:
    """A check that passed."""
    model: str
    nonce: str
    checked_at: float
    gateway: Gateway
    address: str  # of the model machines
    public_key: str
    machines: int
    starts_logged: int  # machines whose log has the start of a service that serves the model
    start_files: tuple[str, ...]
    running_files: int  # all of them, on the list
    files: tuple[RunningFile, ...]  # those that serve the model
    without_digest: int  # images the running files name without a digest: which ones those are is not known
    one_time: tuple[OneTime, ...]
    weights: tuple[str, ...]
    gpus: tuple[int, ...]
    logs_from: tuple[float, ...]  # by machine, as ``gpus``
    unlisted_before: int  # of all of them
    entries: int  # in the report; a machine can be in it twice
    others: tuple[tuple[int, str], ...]  # the entries of each other signing key, and what the check of them found
    signed: SignedList
    state: str

    @property
    def outcome(self) -> str:
        return VERIFIED if self.state == LISTED else VERIFIED_ANNOUNCED

    def facts(self) -> dict[str, Any]:
        return {
            "model": self.model, "nonce": self.nonce, "checked_at": int(self.checked_at),
            "tls_spki_sha256": self.gateway.tls_spki_sha256,
            "gateway": {"signing_address": self.gateway.address, "start_file_sha256": self.gateway.start_file},
            "machines": {
                "signing_address": self.address, "count": self.machines, "entries": self.entries,
                "other_keys": [{"entries": entries, "outcome": outcome} for entries, outcome in self.others],
                "starts_logged": self.starts_logged, "logs_from": [int(at) for at in self.logs_from],
                "unlisted_before": self.unlisted_before,
                "start_files_sha256": list(self.start_files), "running_files": self.running_files,
                "files": [{"path": file.path, "commit": file.commit, "sha256": file.sha256} for file in self.files],
                "images_without_digest": self.without_digest,
                "one_time_tasks": [
                    {"path": path, "sha256": digest, "service": service} for path, digest, service in self.one_time],
                "told_to_load": list(self.weights), "gpus": list(self.gpus), "gpu_check": "stated by NEAR, not verified"},
            "list": {"published_at": int(self.signed.published_at), "sha256": self.signed.sha256, "state": self.state}}


Quotes = Mapping[str, "tdx.VerifiedQuote | Refused"]  # by the quote's hex
Verify = Callable[[bytes, float], "Awaitable[tdx.VerifiedQuote]"]

_QUOTE_OUTCOMES: Final = {"tcb_policy": "firmware_not_current", "collateral_unavailable": "collateral_unavailable"}


async def verify_quote(raw: bytes, now: float) -> tdx.VerifiedQuote:
    import kubetee_tdx_quote as tdx
    return await tdx.verify(raw, now, tcb_policy())


async def _verified(quotes: Iterable[str], now: float, verify: Verify) -> Quotes:
    import kubetee_tdx_quote as tdx
    results: dict[str, tdx.VerifiedQuote | Refused] = {}
    for quote in dict.fromkeys(quotes):
        try:
            results[quote] = await verify(bytes.fromhex(quote), now)
        except tdx.QuoteRejected as rejected:
            results[quote] = Refused(_QUOTE_OUTCOMES.get(rejected.outcome, "quote_invalid"), f"{rejected.outcome}: {rejected.reason}")
        except ValueError:
            results[quote] = Refused("quote_invalid", "the quote is not hexadecimal")
    return results


def _quote(quotes: Quotes, name: object) -> tdx.VerifiedQuote:
    found: Final = quotes[name] if isinstance(name, str) and name else Refused("hardware_not_checked", "a machine has no TDX quote")
    if isinstance(found, Refused):
        raise found
    return found


def _checked(check: Callable[[], Any]) -> Any:
    """The result of ``check``; whatever a malformed report makes it raise is a refusal."""
    import kubetee_redpill_evidence as measured
    try:
        return check()
    except (Refused, asyncio.CancelledError):
        raise
    except (measured.Contradiction, measured.Incomplete) as error:  # fixed texts
        raise Refused("evidence_contradiction", str(error)) from None
    except Exception as error:  # noqa: BLE001 -- a part of the report is missing or has another form
        raise Refused("evidence_contradiction", f"the report is missing a part or malformed ({type(error).__name__})") from None


@dataclass(frozen=True)
class Report:
    """A report as NEAR AI sent it: the gateway's entry, and the machines' by the signing key they name."""
    gateway: Mapping[str, Any]
    groups: tuple[tuple[Mapping[str, Any], ...], ...]

    def quotes(self) -> list[str]:
        entries: Final = [self.gateway, *(entry for group in self.groups for entry in group)]
        logs: Final = [_loaded(entry.get("compose_manager_attestation") or "{}") for entry in entries]
        return [quote for quote in (*(entry.get("intel_quote") for entry in entries), *(log.get("quote") for log in logs))
                if isinstance(quote, str) and quote]


def read_report(body: bytes) -> Report:
    document: Final = receipts.parse_json(body)
    entries: Final = document["model_attestations"]
    if not isinstance(entries, list) or not 0 < len(entries) <= MAX_MACHINES:
        raise Refused("evidence_contradiction", "the report has no entry for the model, or too many")
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(str(entry.get("signing_address")).lower(), []).append(entry)
    return Report(document["gateway_attestation"], tuple(map(tuple, groups.values())))


Texts = Callable[[RunningFile, str], Awaitable[FileFacts]]


async def check_report(body: bytes, tls_key: str | None, nonce: str, model: str, signed: SignedList, now: float, texts: Texts,
                       verify: Verify = verify_quote) -> Pass:
    """``Pass`` for a report that holds up in every check above; else ``Refused``. ``tls_key``: of the connection the
    report came over. A report that another server hands on says nothing about where requests go."""
    report: Final = await asyncio.to_thread(_checked, lambda: read_report(body))
    if tls_key != _checked(lambda: _tls_key(report.gateway)):
        raise Refused("report_unavailable", "the report came over a connection with another TLS key than its gateway's")
    quotes: Final = await _verified(report.quotes(), now, verify)

    def gateway() -> tuple[Gateway, Lookups]:
        lookups = Lookups(signed, now)
        return check_gateway(report.gateway, _quote(quotes, report.gateway.get("intel_quote")), nonce, lookups), lookups

    def group(entries: Sequence[Mapping[str, Any]]) -> tuple[list[Machine], Lookups]:
        lookups = Lookups(signed, now)
        return [check_machine(entry, _quote(quotes, entry.get("intel_quote")),
                              _quote(quotes, _loaded(entry["compose_manager_attestation"])["quote"]),
                              nonce, model, lookups) for entry in entries], lookups
    front, front_lookups = await asyncio.to_thread(_checked, gateway)

    async def of_group(entries: Sequence[Mapping[str, Any]]) -> Pass:
        machines, lookups = await asyncio.to_thread(_checked, functools.partial(group, entries))
        files = {file.sha256: file for machine in machines for file in machine.files}
        facts = {digest: await texts(file, model) for digest, file in files.items()}
        for fact in facts.values():
            lookups.images(fact.images)
        if not all(any(facts[file.sha256].model_services for file in machine.files) for machine in machines):
            raise Refused("wrong_model", "no running file of a machine serves this model")
        distinct = {machine.instance: machine for machine in machines}.values()
        return Pass(
            model=model, nonce=nonce, checked_at=now, gateway=front, address=machines[0].address,
            public_key=machines[0].public_key, machines=len(distinct),
            starts_logged=sum(any(facts[file.sha256].model_services & file.services or (
                ALL in file.services and facts[file.sha256].model_services) for file in machine.files) for machine in distinct),
            start_files=tuple(sorted({machine.start_file for machine in machines})),
            running_files=len(files), files=tuple(sorted((file for digest, file in files.items() if facts[digest].model_services),
                                                         key=lambda file: file.path)),
            without_digest=len({name for fact in facts.values() for name in fact.without_digest}),
            one_time=tuple(sorted({task for machine in machines for task in machine.one_time})),
            weights=tuple(sorted({name for fact in facts.values() for name in fact.weights})),
            gpus=tuple(machine.gpus for machine in distinct), logs_from=tuple(machine.log_from for machine in distinct),
            unlisted_before=sum(machine.unlisted_before for machine in distinct),
            entries=sum(map(len, report.groups)), others=(), signed=signed,
            state=ANNOUNCED if front_lookups.announced or lookups.announced else LISTED)
    passed: Pass | None = None
    refusal: Refused | None = None
    others: list[tuple[int, str]] = []
    for entries in sorted(report.groups, key=len, reverse=True):  # the first key whose machines all pass is asked for
        try:
            found = await of_group(entries)
        except Refused as refused:
            refusal = refusal or refused
            others.append((len(entries), refused.outcome))
            continue
        if passed is None:
            passed = found
        else:
            others.append((len(entries), found.outcome))
    if passed is None:
        raise refusal or Refused("evidence_contradiction", "the report has no entry for the model")
    return replace(passed, others=tuple(others))


# --- reading NEAR AI, its list and its files ------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _public_tls() -> ssl.SSLContext:
    import certifi
    context: Final = ssl.create_default_context(cafile=certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


class Answer(NamedTuple):
    status: int
    headers: httpx.Headers
    body: bytes
    tls_key: str | None  # SHA-256 of the public key of the connection's certificate


async def _get(url: str, limit: int, *, headers: Mapping[str, str] | None = None, tls: ssl.SSLContext | None = None,
               hosts: frozenset[str] = frozenset()) -> Answer:
    """One GET, with at most ``limit`` bytes of answer. Redirects are followed to ``hosts`` only."""
    context: Final = tls or await asyncio.to_thread(_public_tls)
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(verify=context), timeout=REPORT_SECONDS,
                                 follow_redirects=False) as client:
        for _ in range(4):
            async with client.stream("GET", url, headers=headers) as response:
                if response.next_request is not None:
                    target = response.next_request.url
                    if target.scheme != "https" or target.host not in hosts:
                        raise httpx.UnsupportedProtocol("a redirect to another host")
                    url = str(target)
                    continue
                tls_key = receipts.peer_spki_sha256(response)
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise httpx.ReadError("answer larger than the limit")
                    chunks.append(chunk)
                return Answer(response.status_code, response.headers, b"".join(chunks), tls_key)
    raise httpx.TooManyRedirects("too many redirects")


async def _read(what: str, outcome: str, work: Awaitable[Any], seconds: float = REPORT_SECONDS) -> Any:
    """The result of ``work`` within ``seconds``; a failure to read is ``outcome``."""
    try:
        async with asyncio.timeout(seconds):
            return await work
    except Refused:
        raise
    except Exception as error:  # noqa: BLE001 -- a connection, a timeout, a status or an answer that is too large
        raise Refused(outcome, f"{what} could not be read ({type(error).__name__})") from None


async def fetch_report(model: str, nonce: str) -> tuple[bytes, str | None]:
    """NEAR AI's report for one model, with our nonce and without our key, and the TLS key of the connection it came over."""
    url: Final = httpx.URL(f"{ORIGIN}/v1/attestation/report", params={
        "model": model, "provider": "near", "signing_algo": "ecdsa", "include_tls_fingerprint": "true", "nonce": nonce})
    answer: Final = await _get(str(url), MAX_REPORT_BYTES, headers={"x-no-aliasing": "true"})
    if answer.status == 429:
        wait: Final = answer.headers.get("retry-after", "")
        raise Refused("report_unavailable", "the report route is busy (status 429)",
                      float(wait) if wait.isascii() and wait.isdigit() else 0.0)
    if answer.status != 200:
        raise Refused("report_unavailable", f"the report route answered status {answer.status}")
    return answer.body, answer.tls_key


async def fetch_list() -> tuple[bytes, bytes]:
    """The newest list and its signature."""
    parts = []
    for url in (LIST_URL, LIST_SIGNATURE_URL):
        answer = await _get(url, MAX_LIST_BYTES, hosts=LIST_HOSTS)
        if answer.status != 200:
            raise Refused("list_unavailable", f"the list's address answered status {answer.status}")
        parts.append(answer.body)
    return parts[0], parts[1]


async def fetch_file(file: RunningFile) -> bytes:
    """The text of a running file, at the commit the list names."""
    repository: Final = _REPOSITORY.fullmatch(file.repository)
    if repository is None or not _FILE_PATH.fullmatch(file.path) or not re.fullmatch(r"[0-9a-f]{40}", file.commit):
        raise Refused("not_listed", "the list names no readable place for a running file")
    answer: Final = await _get(f"https://{FILE_HOST}/{repository[1]}/{file.commit}/{file.path}", MAX_FILE_BYTES)
    if answer.status != 200:
        raise Refused("list_unavailable", f"the text of a running file: status {answer.status}")
    return answer.body


class ListHolder:
    """The newest verified list. It is read again every ``LIST_EVERY``, or sooner where an entry is missing. ``clock`` is
    for these pauses only: a clock that is never set."""

    def __init__(self, fetch: Callable[[], Awaitable[tuple[bytes, bytes]]] = fetch_list,
                 verify: Callable[[bytes, bytes], SignedList] = verify_list, clock: Callable[[], float] = time.monotonic) -> None:
        self._fetch: Final = fetch
        self._verify: Final = verify
        self._clock: Final = clock
        self._held: SignedList | None = None
        self._read_at = 0.0
        self._tried_at = 0.0

    async def get(self, *, missed: bool = False) -> SignedList:
        """``missed``: an entry was not in the list this returned before."""
        now: Final = self._clock()
        due: Final = self._held is None or missed or now - self._read_at >= LIST_EVERY
        if due and (self._held is None or now - self._tried_at >= LIST_AGAIN):
            self._tried_at = now
            try:
                body, signature = await _read("the list", "list_unavailable", self._fetch())
                found = await asyncio.to_thread(self._verify, body, signature)
                if self._held is not None and found.published_at < self._held.published_at:
                    raise Refused("list_unavailable", "the list that was read is older than the one held")
                self._held, self._read_at = found, now
            except Refused as refused:
                if self._held is None:
                    raise
                _log.warning("near evidence: the list held before stays in use: %s", refused.reason)
        if now - self._read_at > LIST_LAST:
            raise Refused("list_unavailable", "the list could not be read for a day")
        assert self._held is not None  # noqa: S101 -- read above, or held before
        return self._held


class FileHolder:
    """The facts of running files. A file is read once: its hash is its name."""

    def __init__(self, fetch: Callable[[RunningFile], Awaitable[bytes]] = fetch_file) -> None:
        self._fetch: Final = fetch
        self._facts: Final[dict[tuple[str, str], FileFacts]] = {}

    async def __call__(self, file: RunningFile, model: str) -> FileFacts:
        key: Final = (file.sha256, model)
        if key not in self._facts:
            body: Final = await _read("the text of a running file", "list_unavailable", self._fetch(file))
            facts: Final = await asyncio.to_thread(_checked, lambda: read_file(body, file.sha256, model))
            while len(self._facts) >= 64:
                self._facts.pop(next(iter(self._facts)))
            self._facts[key] = facts
        return self._facts[key]


# --- the checks that admit requests ---------------------------------------------------------------------------------

@dataclass
class _State:
    """Every time here is of ``Checks``' ``ticks``."""
    passed: Pass | None = None
    passed_at: float = 0.0
    refused: Refused | None = None  # of the last check, where it did not pass
    failures: int = 0  # checks in a row that did not pass
    next_at: float = 0.0  # when the next check is due
    ended_at: float = 0.0  # of the last check
    started_at: float = 0.0
    running: asyncio.Event | None = None  # set when the check that runs has ended
    covering: dict[str, tuple[Pass, float]] = field(default_factory=dict)  # the last pass that named each TLS key, and its time

    @property
    def runs(self) -> bool:
        return self.running is not None and not self.running.is_set()


class Checks:
    """The last check of each model. One check of a model runs at a time, and one report is asked for at a time.

    A check is due ``RENEW_AFTER`` seconds after a pass. After one that did not pass the pause grows from
    ``RETRY_AFTER``, so a model whose machines cannot be checked is asked for ever more rarely. Whoever comes first
    starts the check that is due: the looks beside the requests (``Ahead``) or a request.

    ``clock`` is the time of day, which a check states and compares dates with. Ages and pauses go by ``ticks``, which
    nobody sets: a clock that is set back makes no pass younger.
    """

    def __init__(self, *, fetch: Callable[[str, str], Awaitable[tuple[bytes, str | None]]] = fetch_report, holder: ListHolder | None = None,
                 texts: Texts | None = None, verify: Verify = verify_quote, clock: Callable[[], float] = time.time,
                 ticks: Callable[[], float] = time.monotonic) -> None:
        self._fetch: Final = fetch
        self._list: Final = holder or ListHolder(clock=ticks)
        self._texts: Final = texts or FileHolder()
        self._verify: Final = verify
        self._clock: Final = clock
        self._ticks: Final = ticks
        self._states: Final[dict[str, _State]] = {}
        self._turn: Final = checks_ahead.LoopLock()
        self._told: Final[dict[tuple[str, str], object]] = {}

    def _state(self, model: str) -> _State:
        return self._states.setdefault(model, _State())

    def _usable(self, state: _State) -> Pass | None:
        """The last pass, while it admits requests: longer than ``GOOD_FOR`` where the check that renews it began in that
        time and still runs, or where the last check could not read what it needs."""
        if state.passed is None:
            return None
        renewed: Final = state.runs and state.started_at - state.passed_at < GOOD_FOR
        lasts: Final = GOOD_FOR if state.refused is None and not renewed else LAST_PASS_FOR
        return state.passed if self._ticks() - state.passed_at < lasts else None

    def _start(self, model: str, state: _State) -> None:
        """Start a check if one is due and none runs."""
        now: Final = self._ticks()
        if now < state.next_at or state.runs:
            return
        running: Final = asyncio.Event()
        state.running, state.started_at = running, now

        async def work() -> None:
            try:
                await self._check(model, state)
            finally:
                running.set()
        if not receipts._in_background(work):  # the process is stopping
            running.set()

    def _pause(self, state: _State) -> None:
        """Set when the check after one that did not pass is due."""
        state.failures += 1
        refused: Final = state.refused
        busy: Final = None if refused is None else refused.busy
        longest: Final = (RETRY_MAX if refused is None or refused.outcome not in TEMPORARY else
                          RETRY_DOWN_MAX if busy is None else RETRY_BUSY_MAX)
        pause: Final = min(RETRY_AFTER * 2 ** min(state.failures - 1, 16), longest)
        state.next_at = self._ticks() + checks_ahead.spread(max(pause, min(busy or 0.0, RETRY_MAX)))

    async def _check(self, model: str, state: _State) -> None:
        try:
            try:
                async with asyncio.timeout(CHECK_SECONDS):
                    passed, passed_at = await self._made(model)
            except TimeoutError:
                raise Refused("report_unavailable", "the check did not end in time") from None
        except Refused as refused:
            state.refused = Refused(refused.outcome, refused.reason, refused.busy)  # without what the check still held
            if refused.outcome not in TEMPORARY:  # what was read is wrong: the pass before it says nothing now
                state.passed = None
                state.covering.clear()
            _count("checks", refused.outcome, f"model={model} {refused.reason}", level=logging.WARNING)
        except Exception as error:  # noqa: BLE001 -- not foreseen: no pass comes from it
            state.refused, state.passed = Refused("evidence_contradiction", f"the check failed ({type(error).__name__})"), None
            _count("checks", state.refused.outcome, f"model={model} {state.refused.reason}", level=logging.ERROR)
        else:
            state.refused, state.passed, state.passed_at, state.failures = None, passed, passed_at, 0
            state.next_at = passed_at + checks_ahead.spread(RENEW_AFTER)
            state.covering[passed.gateway.tls_spki_sha256] = passed, passed_at
            _count("checks", passed.outcome, f"model={model} machines={passed.machines} files={[file.path for file in passed.files]}")
            self._tell(passed)
        finally:
            state.ended_at = self._ticks()
            if state.refused is not None:
                self._pause(state)

    async def _made(self, model: str) -> tuple[Pass, float]:
        """The pass, and when its report was there."""
        nonce: Final = secrets.token_hex(32)
        async with self._turn.get():
            signed: Final = await self._list.get()
            body, tls_key = await _read("the report", "report_unavailable", self._fetch(model, nonce))
        read_at: Final = self._ticks()
        try:
            return await check_report(body, tls_key, nonce, model, signed, self._clock(), self._texts, self._verify), read_at
        except Refused as refused:
            if refused.outcome != "not_listed":
                raise
            newer: Final = await self._list.get(missed=True)
            if newer is signed:
                raise
            return await check_report(body, tls_key, nonce, model, newer, self._clock(), self._texts, self._verify), read_at

    def _tell(self, passed: Pass) -> None:
        """Machines of the report that requests are not sent to; and values a pass states and does not compare: a new one is
        logged and counted."""
        for entries, outcome in passed.others:
            _count("others", outcome, f"model={passed.model} entries={entries} of {passed.entries}", level=logging.WARNING)
        for value, now in (("gateway_start_file", passed.gateway.start_file), ("machine_start_files", passed.start_files),
                           ("weights", passed.weights)):
            before = self._told.setdefault((passed.model, value), now)
            if before != now:
                self._told[(passed.model, value)] = now
                _count("changes", value, f"model={passed.model} now={now}", level=logging.WARNING)

    async def current(self, model: str, *, elsewhere: bool = False) -> Pass:
        """The pass that admits a request for this model now; else ``Refused``.

        With a pass at hand nothing is waited for, and after a check that did not pass neither: the next one is due when
        it is due. Only where there is no result yet, or the last pass has ended, does a request wait for the check that
        runs, up to ``REQUEST_WAIT``. ``elsewhere``: another provider can take the request, so it does not wait at all.
        """
        state: Final = self._state(model)
        self._start(model, state)
        passed = self._usable(state)
        if passed is None and state.runs and state.failures == 0 and not elsewhere:
            # A check that already took this long is late for every request: only without any pass is it waited for.
            spent: Final = self._ticks() - state.started_at if state.passed is not None else 0.0
            try:
                await asyncio.wait_for(state.running.wait(), max(REQUEST_WAIT - spent, 0))
                passed = self._usable(state)
            except TimeoutError:
                passed = state.passed if self._ticks() - state.passed_at < LAST_PASS_FOR else None
            _count("waits", "no result" if state.runs else "refused" if passed is None else "admitted")
        if passed is None:  # a new exception each time: one that is kept would keep the requests it was raised for
            raise Refused("report_unavailable", "no check has ended in time") if state.refused is None else (
                Refused(state.refused.outcome, state.refused.reason))
        return passed

    async def look(self, model: str) -> float:
        """Start the check that is due, if one is, and see it end; the seconds until the next one is due."""
        state: Final = self._state(model)
        self._start(model, state)
        if state.running is not None:
            await state.running.wait()
        return max(state.next_at - self._ticks(), 1.0)

    def again(self, model: str) -> None:
        """A row of this model is new or was changed: a pause after checks that did not pass is over."""
        state: Final = self._state(model)
        if state.failures:
            state.failures, state.next_at = 0, 0.0

    def settled(self, model: str) -> bool:
        """Whether waiting longer brings nothing new: a check has passed, or found something wrong."""
        state: Final = self._state(model)
        return self._usable(state) is not None or (state.refused is not None and state.refused.outcome not in TEMPORARY)

    def beside(self, model: str) -> Pass | None:
        """For ``record``: starts the check that is due; the pass there is, without waiting."""
        state: Final = self._state(model)
        self._start(model, state)
        return self._usable(state)

    def why(self, model: str) -> str:
        """The outcome of the last check that did not pass."""
        refused: Final = self._state(model).refused
        return "no check yet" if refused is None else refused.outcome

    def tls_keys(self, admitted: Pass) -> dict[str, Pass]:
        """The TLS keys a request that ``admitted`` admits may be sent to, each with the last pass that named it: those of
        the last ``LAST_PASS_FOR`` seconds, with the same key of the model's machines. NEAR AI has more than one gateway, and
        they do not all change their keys together."""
        now: Final = self._ticks()
        return {key: passed for key, (passed, at) in self._state(admitted.model).covering.items()
                if now - at < LAST_PASS_FOR and passed.public_key == admitted.public_key}

    def new_tls_key(self, model: str) -> None:
        """A gateway showed a key no pass names: check again now, at most every ``RETRY_AFTER``."""
        state: Final = self._state(model)
        if state.refused is None and state.passed is not None and self._ticks() - state.ended_at >= RETRY_AFTER:
            state.refused = Refused("report_unavailable", "NEAR AI's gateway showed a TLS key that no check covers")
            state.next_at = 0.0
            self._start(model, state)

    def drop(self, admitted: Pass, reason: str) -> None:
        """This pass is no longer true; the next check comes after ``RETRY_AFTER``. A later one that names another key of
        the machines stays: a request can come back after it."""
        state: Final = self._state(admitted.model)
        if state.passed is not None and state.passed.public_key != admitted.public_key:
            return
        state.passed, state.refused, state.failures = None, Refused("identity_mismatch", reason), 0
        self._pause(state)


CHECKS: Checks = Checks()


# --- the checks ahead of requests -----------------------------------------------------------------------------------

def chat_rows() -> set[tuple[str, str]]:
    """The model of every NEAR AI ``tee`` chat row the router holds now and has not blocked, each once, with a name for
    its rows: another key, order or mode, or another row, makes another name."""
    rows: Final[dict[str, list[str]]] = {}
    for model, params, info in checks_ahead.chat_rows(HOST):
        rows.setdefault(model, []).append(repr([params.get("api_key"), params.get("order"), info.get("order"),
                                                info.get("id"), info.get("mode")]))
    return {(model, hashlib.sha256("\n".join(sorted(named)).encode()).hexdigest()) for model, named in rows.items()}


class Ahead(checks_ahead.Ahead[tuple[str, str]]):
    """Checks the machines of every NEAR AI model this process has a row for, beside the requests and before them.

    It looks at each model every ``LOOK_EVERY`` seconds and starts the check that is due (``Checks``), so a request finds
    a fresh result also after an hour without one. A new or changed row is checked at once, whatever the pause was. A
    start is held until each model has a pass or a check that found something wrong.
    """

    name = "near evidence"
    start_limit = START_LIMIT

    def __init__(self, rows: Callable[[], set[tuple[str, str]]] = chat_rows, checks: Checks | None = None) -> None:
        super().__init__(rows)
        self._checks: Final = CHECKS if checks is None else checks
        self._known: Final[set[tuple[str, str]]] = set()

    def label(self, row: tuple[str, str]) -> str:
        return row[0]

    def settled(self, row: tuple[str, str]) -> bool:
        return self._checks.settled(row[0])

    def left(self, row: tuple[str, str]) -> None:
        self._known.discard(row)

    async def look(self, row: tuple[str, str]) -> float:
        if row not in self._known:
            self._known.add(row)
            self._checks.again(row[0])
        return min(LOOK_EVERY, await self._checks.look(row[0]))


def install_checks_ahead(proxy: Any) -> None:
    """The proxy app checks the machines of its NEAR AI rows from its start on; in ``enforce`` it is ready after the
    first checks, or ``START_LIMIT``. Off, the app stays as it is."""
    if MODE != OFF:
        checks_ahead.install(proxy, "near", lambda: Ahead(), hold=MODE == ENFORCE)


def assert_checks_ahead(app: Any) -> None:
    """Raise unless the proxy app checks NEAR AI's machines ahead of requests, in ``record`` and ``enforce``."""
    if MODE != OFF and not checks_ahead.installed(app, "near"):
        raise RuntimeError("kubetee_near_evidence: the proxy app does not check NEAR AI's machines ahead of requests")


def note_call(kwargs: Mapping[str, Any]) -> None:
    """A provider call is about to be made: notes for one at NEAR AI whether another provider can take it instead."""
    if MODE == ENFORCE and checks_ahead.host_of(kwargs.get("api_base")) == HOST:
        checks_ahead.OTHER_PROVIDER.set(checks_ahead.other_provider(kwargs))


# --- the choice of a row --------------------------------------------------------------------------------------------

def chooses(request_kwargs: Mapping[str, Any]) -> bool:
    """Whether the rows of this request are narrowed by ``rows_for``: a text completion, with ``enforce``."""
    return MODE == ENFORCE and getattr(request_kwargs.get("litellm_logging_obj"), "call_type", None) == "atext_completion"


def rows_for(group: str, rows: list[Any], request_kwargs: Mapping[str, Any]) -> list[Any]:
    """The rows of ``group`` a text completion can go to: none of NEAR AI's, where the group has a row at another host.

    ``Exchanges`` sends no text completion, and LiteLLM asks no next row after a streamed one that failed. Where the
    router goes on to rows with a higher ``order`` and has none that is left, the client gets the error of the row that
    failed before, as from a group without NEAR AI's.
    """
    from litellm.utils import get_deployment_order

    def elsewhere(row: Any) -> bool:
        return checks_ahead.host_of(checks_ahead.mapping(row.get("litellm_params")).get("api_base")) != HOST
    left: Final = list(filter(elsewhere, rows)) if checks_ahead.has_row_elsewhere(group, HOST) else rows
    order: Final = request_kwargs.get("_target_order")
    if order is not None and all(get_deployment_order(row) != order for row in left):
        kept: Final = getattr(request_kwargs.get("litellm_logging_obj"), "_failure_exception_ref", None)
        failed: Final = None if kept is None else kept()
        if isinstance(failed, Exception):
            raise failed
    return left


# --- TLS ------------------------------------------------------------------------------------------------------------

class UnknownTlsKey(ssl.SSLCertVerificationError):
    """The server's certificate is valid, and its key is not one a check covers."""


# The keys the request that opens a connection may be sent to. Unset: none.
_ACCEPTED: Final[contextvars.ContextVar[frozenset[str]]] = contextvars.ContextVar("kubetee_near_tls_keys", default=frozenset())


class _CheckedTls(ssl.SSLObject):
    """Compares the server's key at the end of the handshake, before anything can be written to the connection."""

    def do_handshake(self) -> None:
        super().do_handshake()
        from cryptography import x509
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        certificate: Final = self.getpeercert(True)
        key: Final = None if certificate is None else receipts.sha256_hex(
            x509.load_der_x509_certificate(certificate).public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo))
        if key not in _ACCEPTED.get():
            raise UnknownTlsKey("the TLS key is not one a check covers")


def checked_tls(context: ssl.SSLContext) -> ssl.SSLContext:
    """``context`` with the comparison above and TLS 1.3. Every connection made with it needs ``_ACCEPTED``."""
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.sslobject_class = _CheckedTls
    return context


@functools.lru_cache(maxsize=1)
def _receipt_tls() -> ssl.SSLContext:
    import certifi
    return checked_tls(ssl.create_default_context(cafile=certifi.where()))


def _unknown_key(error: BaseException | None) -> bool:
    """Whether the comparison above is what made a connection fail."""
    while error is not None:
        if isinstance(error, UnknownTlsKey):
            return True
        error = error.__cause__ or error.__context__
    return False


# --- sending --------------------------------------------------------------------------------------------------------

@dataclass
class Exchange(receipts.Capture):
    """A captured exchange, with the check that admitted it (``record``: the one there was, if any). Once the connection is
    known, this is the check that named its TLS key."""
    admitted: Pass | None = field(default=None, repr=False)
    tls_keys: Mapping[str, Pass] = field(default_factory=dict, repr=False)  # the keys it may be sent to
    other_provider: bool = False  # the answer names another serving provider, and was not used
    answer_sha256: str | None = None  # as the receipt states it; known once ``read_answer`` ran
    found: Finding | None = field(default=None, repr=False)
    _head: bytearray = field(default_factory=bytearray, repr=False)  # a stream: up to its first event with an id; else all
    _answer_id: str | None = None

    def update(self, chunk: bytes) -> None:
        super().update(chunk)
        if self.status != 200 or self._answer_id is not None or len(self._head) > MAX_ANSWER_BYTES:
            return
        self._head += chunk
        if self.stream:
            self._answer_id = next(filter(None, map(_event_id, bytes(self._head).splitlines(keepends=True))), None)
            if self._answer_id is not None:
                self._head.clear()
            else:
                del self._head[:-MAX_RECEIPT_BYTES]

    def read_answer(self) -> str | None:
        """The id its receipt goes by, after the last byte; sets ``answer_sha256``. That hash is of the answer without a
        content coding, which only ``record`` can meet: it changes no request, and the client library accepts codings."""
        if self.stream:
            if self.content_encoding in (None, "", "identity"):
                self.answer_sha256 = self.response_sha256
            return self._answer_id
        try:
            body: Final = httpx.Response(200, headers={"content-encoding": self.content_encoding or "identity"},
                                         content=bytes(self._head)).content
            found: Final = json.loads(body).get("id")
        except (httpx.DecodingError, ValueError, AttributeError, RecursionError):
            return None
        self.answer_sha256 = receipts.sha256_hex(body)
        return found if isinstance(found, str) else None


def _event_id(line: bytes) -> str | None:
    """The ``id`` in a complete ``data:`` line of a stream."""
    if not line.startswith(b"data:") or not line.endswith((b"\n", b"\r")):
        return None
    try:
        found: Final = json.loads(line[5:]).get("id")
    except (ValueError, AttributeError, RecursionError):
        return None
    return found if isinstance(found, str) and found else None


# LiteLLM adds advice of its own to an error whose text has certain words: the proxy tests hold the whole texts.
_NO_MACHINE_BODY: Final = json.dumps({"error": {
    "message": "The provider's gateway found no machine with the key this gateway checked, and did not answer the request.",
    "type": "upstream_attestation_error", "code": "upstream_attestation_unverified"}}).encode()
_CHAT_ONLY_BODY: Final = json.dumps({"error": {
    "message": "This endpoint is not available for this model: its requests are sent as chat completions only.",
    "type": "invalid_request_error", "code": "unsupported_endpoint"}}).encode()


def not_sent(request: httpx.Request) -> httpx.Response:
    """For a request this gateway did not send. The client library does not try again; the next provider gets it."""
    return receipts._refusal(request, receipts._NOT_SENT_BODY)


Forward = Callable[[httpx.Request], Awaitable[httpx.Response]]
Refusal = Callable[[httpx.Response], "httpx.Response | None"]


class Exchanges:
    """What the transport of a NEAR AI row does with a request, around the HTTP transport itself (``forward``).

    ``refuse``: the row's own rules for an answer; what they return replaces it. ``note``: told of every request, sent
    or not, with the row's key (``kubetee_aci_evidence``).
    """

    def __init__(self, *, api_key: str | None, note: Callable[[receipts.Capture, str], None]) -> None:
        self._api_key: Final = api_key or ""
        self._note: Final = note

    def refused(self, request: httpx.Request) -> None:
        """The row's own rules kept this request from leaving."""
        self._note(self._exchange(request, sent=False), self._api_key)

    @staticmethod
    def _exchange(request: httpx.Request, **more: Any) -> Exchange:
        try:
            body = request.content
        except httpx.RequestNotRead:
            body = b""
        model, stream = receipts._request_fields(body)
        return Exchange(endpoint=request.url.path, model=model, stream=stream, host=HOST,
                        request_sha256=receipts.sha256_hex(body), sent_at=time.time(), **more)

    async def send(self, request: httpx.Request, forward: Forward, refuse: Refusal) -> httpx.Response:
        return await (self._admitted if MODE == ENFORCE else self._beside)(request, forward, refuse)

    async def _beside(self, request: httpx.Request, forward: Forward, refuse: Refusal) -> httpx.Response:
        exchange: Final = self._exchange(request)
        try:
            exchange.admitted = CHECKS.beside(exchange.model or "")
            exchange.tls_keys = {} if exchange.admitted is None else CHECKS.tls_keys(exchange.admitted)
        except Exception as error:  # noqa: BLE001 -- the request goes out as without the checks
            _log.error("near evidence: no check was started: %s", type(error).__name__)
        response: Final = await self._forward(request, exchange, forward)
        admits: Final = exchange.admitted is not None and exchange.connection_spki_sha256 in exchange.tls_keys
        _count("requests", "sent_checked" if admits else "sent_unchecked", "" if admits else
               f"model={exchange.model} last check: {CHECKS.why(exchange.model or '') if exchange.admitted is None else 'another TLS key'}")
        return await self._answer(response, exchange, refuse)

    async def _admitted(self, request: httpx.Request, forward: Forward, refuse: Refusal) -> httpx.Response:
        exchange: Final = self._exchange(request, sent=False)
        model: Final = exchange.model or ""

        def held_back(reason: str) -> None:
            self._note(exchange, self._api_key)
            _count("requests", "not_sent", f"model={model} {reason}", level=logging.WARNING)
        if request.url.path != CHAT_PATH:  # the caller's choice: 400, so that the router does not rest the row for it
            held_back("only a chat completion can be held to the checked machines")
            return httpx.Response(400, headers={"content-type": "application/json", "x-should-retry": "false"},
                                  content=_CHAT_ONLY_BODY, request=request)
        try:
            exchange.admitted = await CHECKS.current(model, elsewhere=checks_ahead.OTHER_PROVIDER.get())
        except Refused as refused:
            held_back(refused.outcome)
            return not_sent(request)
        exchange.tls_keys = CHECKS.tls_keys(exchange.admitted)
        request.headers[MODEL_KEY] = exchange.admitted.public_key
        request.headers["Accept-Encoding"] = "identity"  # the receipt is over the answer without a content coding
        exchange.sent, exchange.sent_at = True, time.time()
        accepted: Final = _ACCEPTED.set(frozenset(exchange.tls_keys))
        try:
            response: Final = await self._forward(request, exchange, forward)
        except httpx.ConnectError as error:
            if not _unknown_key(error):
                raise
            CHECKS.new_tls_key(model)
            _count("requests", "tls_key_not_checked", f"model={model}", level=logging.WARNING)
            return not_sent(request)
        finally:
            _ACCEPTED.reset(accepted)
        if response.status_code == 421:
            await response.aclose()
            CHECKS.drop(exchange.admitted, "NEAR AI has no machine with the checked key")
            _count("requests", "no_machine_for_key", f"model={model}", level=logging.WARNING)
            return receipts._refusal(request, _NO_MACHINE_BODY)
        _count("requests", "sent_checked")
        return await self._answer(response, exchange, refuse)

    async def _forward(self, request: httpx.Request, exchange: Exchange, forward: Forward) -> httpx.Response:
        try:
            response: Final = await forward(request)
        except BaseException as error:
            exchange.sent = not isinstance(error, receipts._NOT_SENT)
            self._note(exchange, self._api_key)
            raise
        self._note(exchange, self._api_key)
        exchange.status = response.status_code
        exchange.receipt_id = response.headers.get(ANSWER_HEADER)
        exchange.content_encoding = response.headers.get("content-encoding")
        try:
            exchange.connection_spki_sha256 = receipts.peer_spki_sha256(response)
        except Exception:  # noqa: BLE001 -- the connection then counts as one no check covers
            exchange.connection_spki_sha256 = None
        exchange.admitted = exchange.tls_keys.get(exchange.connection_spki_sha256 or "", exchange.admitted)
        return response

    async def _answer(self, response: httpx.Response, exchange: Exchange, refuse: Refusal) -> httpx.Response:
        instead: Final = refuse(response)
        if instead is not None:
            exchange.status, exchange.other_provider = instead.status_code, True
            await response.aclose()
            return instead
        if kubetee_provider_evidence.MODE != kubetee_provider_evidence.OFF:
            response.stream = receipts.ObservedStream(  # type: ignore[arg-type]
                response.stream, exchange, lambda _: None, receipts._content_length(response))
        return response


# --- the receipt ----------------------------------------------------------------------------------------------------

class _HideReceiptRequests(logging.Filter):
    """httpx logs each request's URL at INFO; a receipt's URL carries the id of the answer. Drop those lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        return f"{ORIGIN}{SIGNATURE_PATH}" not in record.getMessage()  # the text: LiteLLM's own filter may have formatted it already


if not any(isinstance(existing, _HideReceiptRequests) for existing in logging.getLogger("httpx").filters):
    logging.getLogger("httpx").addFilter(_HideReceiptRequests())


def signer_of(text: str, signature: str) -> str:
    """The address whose key signed ``text`` as an Ethereum message (EIP-191)."""
    import kubetee_redpill_evidence as measured
    message: Final = text.encode()
    recover: Final = measured._recover.__wrapped__  # its cache is for records that stay the same
    compressed: Final = recover(b"\x19Ethereum Signed Message:\n" + str(len(message)).encode() + message, _hex(signature))
    _, api, backend, _ = measured._libraries()
    return address_of(api(backend).PublicKey.from_compressed_bytes(compressed).to_bytes())


def read_receipt(document: Any, *, request_sha256: str, answer_sha256: str, admitted: Pass) -> str:
    """Who signed for this exchange: ``BY_MODEL`` or ``BY_GATEWAY``. ``Refused(MISMATCH)`` for anything else."""
    import kubetee_redpill_evidence as measured
    try:
        text, signer = document["text"], signer_of(document["text"], document["signature"])
    except (LookupError, TypeError, ValueError, AttributeError, measured.Contradiction):
        raise Refused(MISMATCH, "the receipt has no readable signature") from None
    hashes: Final = f"{request_sha256}:{answer_sha256}"
    signers: Final = {admitted.address: (BY_MODEL, f"{admitted.model}:{hashes}"), admitted.gateway.address: (BY_GATEWAY, hashes)}
    if signer not in signers:
        raise Refused(MISMATCH, "the receipt is signed by a key that no check covers")
    outcome, expected = signers[signer]
    if text != expected:
        parts: Final = text.split(":")
        raise Refused(MISMATCH, "the receipt is for another request" if parts[-2:-1] != [request_sha256] else
                      OTHER_ANSWER if parts[-1] != answer_sha256 else "the receipt is for another model")
    return outcome


async def fetch_receipt(answer_id: str, api_key: str, tls_keys: frozenset[str] | None) -> tuple[int, bytes]:
    """The status and body NEAR AI has for the receipt of an answer. ``tls_keys``: the only keys to send ours to."""
    accepted: Final = _ACCEPTED.set(tls_keys or frozenset())
    try:
        answer: Final = await _get(
            f"{ORIGIN}{SIGNATURE_PATH}{answer_id}?signing_algo=ecdsa", MAX_RECEIPT_BYTES,
            headers={"Authorization": f"Bearer {api_key}"}, tls=None if tls_keys is None else _receipt_tls())
    finally:
        _ACCEPTED.reset(accepted)
    return answer.status, answer.body


@dataclass(frozen=True)
class Finding:
    """The result for one exchange, as ``kubetee_aci_evidence`` states it."""
    verified: bool
    outcome: str
    label: str
    reason: str
    receipt: Mapping[str, Any] | None = None


LABEL: Final = "NEAR gateway and model machines verified before the request; answer signed by "
SIGNERS: Final = {BY_MODEL: "the model machines' key", BY_GATEWAY: "NEAR's gateway"}
SIGNED_BY: Final = {BY_MODEL: "model", BY_GATEWAY: "gateway"}


def _failed(outcome: str, reason: str) -> Finding:
    return Finding(False, outcome, f"receipt check: {outcome}", reason)


async def _receipt(exchange: Exchange, api_key: str, until: float) -> Finding:
    if exchange.admitted is None:
        return _failed(UNAVAILABLE, "no check had passed when the request was sent")
    if not exchange.completed:
        return _failed(UNAVAILABLE, "the answer was not read to its end")
    answer_id: Final = await asyncio.to_thread(exchange.read_answer)
    answer_sha256: Final = exchange.answer_sha256
    if answer_id is None or answer_sha256 is None or _ANSWER_ID.fullmatch(answer_id) is None:
        return _failed(UNAVAILABLE, "the answer has no readable id")
    tls_keys: Final = frozenset(exchange.tls_keys) if MODE == ENFORCE else None
    while True:
        try:
            async with asyncio.timeout(until - time.monotonic()):
                status, body = await fetch_receipt(answer_id, api_key, tls_keys)
        except TimeoutError:
            return _failed(UNAVAILABLE, "the receipt did not come in time")
        except httpx.HTTPError as error:
            return _failed(UNAVAILABLE, f"the receipt could not be read ({type(error).__name__})")
        if status != 404 or time.monotonic() + RECEIPT_AGAIN >= until:  # 404: it can still come
            break
        await asyncio.sleep(RECEIPT_AGAIN)
    try:
        document: Final = receipts.parse_json(body) if status == 200 else {}
    except ValueError:
        return _failed(UNAVAILABLE, "the receipt is not JSON")
    if status != 200 or not isinstance(document, dict) or "error_code" in document:
        return _failed(UNAVAILABLE, f"NEAR AI has no receipt for the answer (status {status})")
    try:
        outcome: Final = await asyncio.to_thread(
            read_receipt, document, request_sha256=exchange.request_sha256, answer_sha256=answer_sha256, admitted=exchange.admitted)
    except Refused as refused:
        return _failed(refused.outcome, refused.reason)
    return Finding(True, outcome, LABEL + SIGNERS[outcome], "", {
        "id": answer_id, "text": document["text"], "signature": document["signature"],
        "signed_by": SIGNED_BY[outcome]})


async def finding(exchange: Exchange, api_key: str, until: float) -> Finding:
    """What is known of one exchange by ``until`` (``time.monotonic()``). A receipt is checked once."""
    if exchange.status is None:
        return Finding(False, "no_answer", "receipt check: no_answer", "the request may have been sent and nothing came back")
    if exchange.other_provider:
        return _failed(OTHER_PROVIDER, "an answer that names another serving provider was not used")
    if exchange.admitted is not None and exchange.connection_spki_sha256 != exchange.admitted.gateway.tls_spki_sha256:
        return _failed(UNAVAILABLE, "no check covers the TLS key of the connection")
    if exchange.status != 200:
        if exchange.admitted is not None and MODE == ENFORCE:  # sent to checked machines; no receipt is expected
            return Finding(True, receipts.NOT_APPLICABLE, "", f"status {exchange.status}")
        return _failed(UNAVAILABLE, f"status {exchange.status}")
    if exchange.found is None:
        found: Final = await _receipt(exchange, api_key, until)
        _count("receipts", found.outcome, f"model={exchange.model} stream={exchange.stream} {found.reason}",
               level=logging.INFO if found.verified else logging.WARNING)
        exchange.found = found
    return exchange.found


async def beside(exchange: Exchange, api_key: str, seconds: float) -> None:
    """For ``record``: the check of a receipt a client asked for, off the request path. The result is only counted."""
    try:
        await asyncio.wait_for(exchange.ended.wait(), ANSWER_LASTS)
    except TimeoutError:
        pass  # ``_receipt`` says that the answer was not read to its end
    await finding(exchange, api_key, time.monotonic() + seconds)


def facts(items: Sequence[tuple[Exchange, Finding]], served: Exchange) -> dict[str, Any]:
    """The facts of an envelope: each check once, and the exchanges with the number of theirs."""
    checks: Final = list(dict.fromkeys(exchange.admitted.nonce for exchange, _ in items if exchange.admitted is not None))
    by_nonce: Final = {exchange.admitted.nonce: exchange.admitted for exchange, _ in items if exchange.admitted is not None}
    return {"checks": [by_nonce[nonce].facts() for nonce in checks], "exchanges": [{
        "endpoint": exchange.endpoint, "model": exchange.model, "stream": exchange.stream, "sent_at": int(exchange.sent_at),
        "status": exchange.status, "answered": exchange is served, "request_sha256": exchange.request_sha256,
        "response_sha256": (exchange.answer_sha256 or exchange.response_sha256) if exchange.completed else None,
        "tls_spki_sha256": exchange.connection_spki_sha256,
        "check": None if exchange.admitted is None else checks.index(exchange.admitted.nonce),
        "receipt": found.receipt, "outcome": found.outcome, "verified": found.verified} for exchange, found in items]}


# --- the start check of the client ----------------------------------------------------------------------------------

def assert_installed(build_client: Callable[..., Any], transport: type, sync_transport: type, model: str) -> None:
    """The clients of a NEAR AI row have the checked transports unless off; with ``enforce`` nothing goes around them."""
    for is_async, expected in ((True, transport), (False, sync_transport)):
        client = build_client(is_async=is_async, api_base=f"{ORIGIN}/v1", api_key="assert-installed", model=model,
                              litellm_params={"model_info": {"tags": ["origin=near", "tee"]}})
        found = isinstance(client._client._transport, expected)
        asyncio.run(client.close()) if is_async else client.close()
        if found != (MODE != OFF):
            raise RuntimeError(f"kubetee_near_evidence: a client of a NEAR AI row does not match {MODE_ENV}={MODE}")
    if MODE == ENFORCE and os.environ.get(receipts.BYPASS_ENV, "").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError(f"kubetee_near_evidence: {receipts.BYPASS_ENV} routes chat around the checked transport")
    if MODE == ENFORCE:  # what ``rows_for`` is called by and reads
        from litellm.integrations.custom_logger import CustomLogger
        from litellm.litellm_core_utils.litellm_logging import Logging
        for owner, name in ((CustomLogger, "async_filter_deployments"), (CustomLogger, "filters_deployments_for"),
                            (Logging, "_failure_exception_ref")):
            if not hasattr(owner, name):
                raise RuntimeError(f"kubetee_near_evidence: LiteLLM's {owner.__name__} has no {name}")
