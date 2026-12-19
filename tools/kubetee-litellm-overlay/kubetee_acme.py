# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""TLS certificate for a key generated in the guest (Phase 6 tls_possession).

Runs from kubetee-entrypoint.sh before LiteLLM when KUBETEE_ACME_DIRECTORY is
set. Every container start generates a new P-256 key in guest memory and
orders a certificate for KUBETEE_TLS_DOMAIN with the dns-persist-01 challenge
(draft-ietf-acme-dns-persist-01): a static `_validation-persist.<domain>` TXT
record names the ACME account, so the guest holds no DNS credential, only the
account key the sealed bundle delivered. The pair goes to KUBETEE_TLS_DIR
(guest memory), replacing whatever is there: a pair this process did not
generate is never served or attested. The account key file is deleted once
used, so LiteLLM never has it; a restart unseals it again. kubetee_ephemeral
binds the same key into every quote. Any refusal stops the start.

Renewal is a container restart. kubetee_attestation mounts GET
/kubetee/tls-renewal (mount_renewal_route), which answers 503 once the
serving certificate is due (renewal_due_at) or cannot be read; the ACME-mode
liveness probe points at it, so kubelet restarts the container and the next
start certifies a new key.
"""

from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

DIRECTORY_ENV: Final = "KUBETEE_ACME_DIRECTORY"
CHALLENGE_TYPE: Final = "dns-persist-01"
DEADLINE_S: Final = 180.0
RENEWAL_PATH: Final = "/kubetee/tls-renewal"
_FAILED: Final = frozenset({"invalid", "deactivated", "expired", "revoked"})

Document = dict[str, object]


class AcmeError(Exception):
    """A refusal or failure. Messages carry no key material."""


@dataclass(frozen=True, slots=True)
class Response:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def document(self) -> Document:
        try:
            parsed: Final[object] = json.loads(self.body)
        except ValueError as exc:
            raise AcmeError(f"the CA answered {self.status} with a body that is not JSON") from exc
        if not isinstance(parsed, dict):
            raise AcmeError(f"the CA answered {self.status} with JSON that is not an object")
        return cast(Document, parsed)


Transport = Callable[[str, str, bytes | None, Mapping[str, str]], Response]


@dataclass(frozen=True, slots=True)
class Config:
    directory: str
    account_uri: str
    account_key_path: str
    domain: str
    key_path: str
    cert_path: str
    ca_bundle: str | None


def _tls_paths(environ: Mapping[str, str]) -> tuple[str, str, str]:
    tls_dir: Final = environ.get("KUBETEE_TLS_DIR", "/etc/tls")
    return (
        environ.get("KUBETEE_TLS_DOMAIN", "llm.kubetee.ai"),
        environ.get("KUBETEE_TLS_KEY", os.path.join(tls_dir, "tls.key")),
        environ.get("KUBETEE_TLS_CERT", os.path.join(tls_dir, "tls.crt")),
    )


def config_from_environ(environ: Mapping[str, str]) -> Config:
    names: Final = (DIRECTORY_ENV, "KUBETEE_ACME_ACCOUNT_URI", "KUBETEE_ACME_ACCOUNT_KEY")
    missing: Final = [name for name in names if not environ.get(name)]
    if missing:
        raise AcmeError(f"missing configuration: {', '.join(missing)}")
    domain, key_path, cert_path = _tls_paths(environ)
    return Config(
        directory=environ[DIRECTORY_ENV],
        account_uri=environ["KUBETEE_ACME_ACCOUNT_URI"],
        account_key_path=environ["KUBETEE_ACME_ACCOUNT_KEY"],
        domain=domain,
        key_path=key_path,
        cert_path=cert_path,
        ca_bundle=environ.get("KUBETEE_ACME_CA_BUNDLE"),
    )


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _text(document: Document, name: str) -> str:
    value: Final = document.get(name)
    if not isinstance(value, str) or not value:
        raise AcmeError(f"the CA response has no {name}")
    return value


def _objects(value: object) -> list[Document]:
    """The JSON objects in a JSON array; anything else is dropped."""
    if not isinstance(value, list):
        return []
    return [cast(Document, item) for item in cast(list[object], value) if isinstance(item, dict)]


def _problem(response: Response) -> str:
    try:
        document: Final = response.document()
    except AcmeError:
        return f"HTTP {response.status}"
    return f"{document.get('type', f'HTTP {response.status}')}: {document.get('detail', '')}".strip()


def _spki(public_key: object) -> bytes:
    if not isinstance(public_key, ec.EllipticCurvePublicKey):
        return b""
    return public_key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def load_p256_key(path: str) -> ec.EllipticCurvePrivateKey:
    with open(path, "rb") as handle:
        key: Final = serialization.load_pem_private_key(handle.read(), password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
        raise AcmeError(f"{path} does not hold a P-256 private key")
    return key


def check_chain(
    chain_pem: bytes, key: ec.EllipticCurvePrivateKey, domain: str, now: datetime.datetime
) -> x509.Certificate:
    """The leaf must carry this key, name this domain and be valid now."""
    try:
        leaf: Final = x509.load_pem_x509_certificates(chain_pem)[0]
    except (ValueError, IndexError) as exc:
        raise AcmeError("the certificate chain is not PEM") from exc
    if _spki(leaf.public_key()) != _spki(key.public_key()):
        raise AcmeError("the certificate does not carry the guest key")
    try:
        names: Final = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound as exc:
        raise AcmeError(f"the certificate does not name {domain}") from exc
    if domain not in names.get_values_for_type(x509.DNSName):
        raise AcmeError(f"the certificate does not name {domain}")
    if not leaf.not_valid_before_utc <= now < leaf.not_valid_after_utc:
        raise AcmeError("the certificate is not valid now")
    return leaf


def tls_context(ca_bundle: str | None) -> ssl.SSLContext:
    import certifi

    context: Final = ssl.create_default_context(cafile=ca_bundle or certifi.where())
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    return context


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


def https_transport(ca_bundle: str | None) -> Transport:
    opener: Final = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=tls_context(ca_bundle)), _NoRedirect()
    )

    def send(method: str, url: str, body: bytes | None, headers: Mapping[str, str]) -> Response:
        if not url.startswith("https://"):
            raise AcmeError(f"refusing an ACME URL that is not https: {url}")
        request: Final = urllib.request.Request(
            url, data=body, method=method, headers={"User-Agent": "kubetee-acme/1", **headers}
        )
        try:
            with opener.open(request, timeout=30) as reply:
                return Response(reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.read())
        except urllib.error.HTTPError as reply:
            return Response(reply.code, {k.lower(): v for k, v in reply.headers.items()}, reply.read())
        except (urllib.error.URLError, OSError) as exc:
            raise AcmeError(f"{method} {url} failed: {exc}") from exc

    return send


class AcmeClient:
    def __init__(
        self,
        transport: Transport,
        config: Config,
        account_key: ec.EllipticCurvePrivateKey,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
    ) -> None:
        self._transport = transport
        self._kid = config.account_uri
        self._key = account_key
        self._sleep = sleep
        self._clock = clock
        self._deadline = clock() + DEADLINE_S
        self._nonce: str | None = None
        directory: Final = self._expect_ok(transport("GET", config.directory, None, {}), config.directory)
        self._new_nonce = _text(directory.document(), "newNonce")
        self.new_order = _text(directory.document(), "newOrder")

    @staticmethod
    def _expect_ok(response: Response, url: str) -> Response:
        if not 200 <= response.status < 300:
            raise AcmeError(f"{url} refused ({response.status}): {_problem(response)}")
        return response

    def _take_nonce(self) -> str:
        if self._nonce:
            nonce, self._nonce = self._nonce, None
            return nonce
        fresh: Final = self._expect_ok(self._transport("HEAD", self._new_nonce, None, {}), self._new_nonce)
        if not (value := fresh.headers.get("replay-nonce")):
            raise AcmeError("the CA returned no Replay-Nonce")
        return value

    def _signed(self, url: str, payload: Mapping[str, object] | None) -> bytes:
        header: Final = {"alg": "ES256", "kid": self._kid, "nonce": self._take_nonce(), "url": url}
        protected: Final = _b64u(json.dumps(header, separators=(",", ":")).encode())
        body: Final = "" if payload is None else _b64u(json.dumps(payload, separators=(",", ":")).encode())
        r, s = decode_dss_signature(self._key.sign(f"{protected}.{body}".encode(), ec.ECDSA(hashes.SHA256())))
        signature: Final = _b64u(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
        return json.dumps({"protected": protected, "payload": body, "signature": signature}).encode()

    def post(self, url: str, payload: Mapping[str, object] | None, accept: str | None = None) -> Response:
        """A JWS POST; payload None is a POST-as-GET. One retry on badNonce."""
        headers: Final = {"Content-Type": "application/jose+json", **({"Accept": accept} if accept else {})}
        first: Final = self._transport("POST", url, self._signed(url, payload), headers)
        self._nonce = first.headers.get("replay-nonce")
        if first.status == 400 and _problem(first).startswith("urn:ietf:params:acme:error:badNonce"):
            retried: Final = self._transport("POST", url, self._signed(url, payload), headers)
            self._nonce = retried.headers.get("replay-nonce")
            return self._expect_ok(retried, url)
        return self._expect_ok(first, url)

    def poll(self, url: str, done: frozenset[str]) -> Document:
        while True:
            response = self.post(url, None)
            document = response.document()
            status = document.get("status")
            if status in done:
                return document
            if status in _FAILED:
                raise AcmeError(f"{url} is {status}: {_challenge_errors(document) or _problem(response)}")
            if self._clock() > self._deadline:
                raise AcmeError(f"{url} did not finish within {DEADLINE_S:.0f} s (still {status})")
            retry_after = response.headers.get("retry-after", "")
            self._sleep(min(max(float(retry_after), 1.0), 10.0) if retry_after.isdigit() else 2.0)


def _challenge_errors(authorization: Document) -> str:
    errors: Final = [c.get("error") for c in _objects(authorization.get("challenges"))]
    return "; ".join(str(e.get("detail", e)) for e in _objects(errors))


def _authorize(client: AcmeClient, url: str, domain: str) -> None:
    authorization: Final = client.post(url, None).document()
    if authorization.get("status") == "valid":
        return
    persist: Final = next(
        (c for c in _objects(authorization.get("challenges")) if c.get("type") == CHALLENGE_TYPE), None
    )
    if persist is None:
        raise AcmeError(f"the CA offered no {CHALLENGE_TYPE} challenge for {domain}")
    if persist.get("status") == "pending":
        client.post(_text(persist, "url"), {})
    client.poll(url, frozenset({"valid"}))


def order_certificate(client: AcmeClient, domain: str, csr_der: bytes) -> bytes:
    created: Final = client.post(client.new_order, {"identifiers": [{"type": "dns", "value": domain}]})
    order_url: Final = created.headers.get("location")
    if not order_url:
        raise AcmeError("the CA returned no order location")
    authorizations: Final = created.document().get("authorizations")
    if not isinstance(authorizations, list) or not authorizations:
        raise AcmeError("the order lists no authorization")
    for authorization in cast(list[object], authorizations):
        _authorize(client, str(authorization), domain)
    ready: Final = client.poll(order_url, frozenset({"ready", "valid"}))
    if ready.get("status") == "ready":
        client.post(_text(ready, "finalize"), {"csr": _b64u(csr_der)})
    issued: Final = client.poll(order_url, frozenset({"valid"}))
    return client.post(_text(issued, "certificate"), None, accept="application/pem-certificate-chain").body


def _csr(key: ec.EllipticCurvePrivateKey, domain: str) -> bytes:
    request: Final = (
        x509.CertificateSigningRequestBuilder()
        .subject_name(x509.Name([]))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(domain)]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return request.public_bytes(serialization.Encoding.DER)


def _write(path: str, data: bytes, mode: int) -> str:
    staged: Final = f"{path}.new"
    with contextlib.suppress(FileNotFoundError):
        os.unlink(staged)
    descriptor: Final = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.chmod(staged, mode)
    return staged


def install(config: Config, key: ec.EllipticCurvePrivateKey, chain_pem: bytes) -> None:
    """Stage both files, then swap the key before the certificate.

    A crash between the swaps leaves a key that does not match the
    certificate; kubetee_ephemeral refuses that pair and the next start
    issues again.
    """
    key_pem: Final = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    staged_key: Final = _write(config.key_path, key_pem, 0o400)
    staged_cert: Final = _write(config.cert_path, chain_pem, 0o444)
    os.replace(staged_key, config.key_path)
    os.replace(staged_cert, config.cert_path)


def issue(
    config: Config,
    transport: Transport,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> x509.Certificate:
    """Order and install a certificate for a key generated here and now."""
    try:
        account_key: Final = load_p256_key(config.account_key_path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(config.account_key_path)
    client: Final = AcmeClient(transport, config, account_key, sleep, clock)
    key: Final = ec.generate_private_key(ec.SECP256R1())
    chain_pem: Final = order_certificate(client, config.domain, _csr(key, config.domain))
    leaf: Final = check_chain(chain_pem, key, config.domain, datetime.datetime.now(datetime.UTC))
    install(config, key, chain_pem)
    return leaf


def main(
    environ: Mapping[str, str] = os.environ,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    try:
        config: Final = config_from_environ(environ)
        leaf: Final = issue(config, transport or https_transport(config.ca_bundle), sleep, clock)
    except (AcmeError, OSError, ValueError) as exc:
        print(f"kubetee_acme: refused: {exc}", file=sys.stderr, flush=True)  # noqa: T201
        return 1
    expires: Final = leaf.not_valid_after_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"kubetee_acme: guest key certified for {config.domain} until {expires}", flush=True)  # noqa: T201
    return 0


def load_serving_material(environ: Mapping[str, str]) -> tuple[ec.EllipticCurvePrivateKey, bytes]:
    """The installed key and chain, after the same checks issuance applied."""
    domain, key_path, cert_path = _tls_paths(environ)
    key: Final = load_p256_key(key_path)
    with open(cert_path, "rb") as handle:
        chain_pem: Final = handle.read()
    check_chain(chain_pem, key, domain, datetime.datetime.now(datetime.UTC))
    return key, chain_pem


def renewal_due_at(certificate: x509.Certificate) -> datetime.datetime:
    """When the serving certificate falls due for renewal.

    Between two thirds and seven ninths of its lifetime (day 60 to 70 of a
    90-day certificate), at a point set by the SHA-256 of the certified key:
    the same in every worker of one boot, and different in each pod, so the
    replicas do not restart together.
    """
    not_before: Final = certificate.not_valid_before_utc
    lifetime: Final = certificate.not_valid_after_utc - not_before
    if lifetime <= datetime.timedelta(0):
        raise ValueError("the certificate has no validity period")
    spki: Final = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    spread: Final = int.from_bytes(hashlib.sha256(spki).digest()[:8], "big") / 2**64
    return not_before + lifetime * (2 / 3 + spread / 9)


def _serving_leaf(cert_path: str) -> x509.Certificate:
    with open(cert_path, "rb") as handle:
        certificates: Final = x509.load_pem_x509_certificates(handle.read())
    if not certificates:
        raise ValueError("no certificate in the file")
    return certificates[0]


def renewal_status(environ: Mapping[str, str], now: datetime.datetime) -> tuple[int, dict[str, str]]:
    """The answer of GET /kubetee/tls-renewal; 503 asks kubelet for a restart.

    Static mode (no KUBETEE_ACME_DIRECTORY) always answers 200: a restart
    cannot renew a pair the KBS delivers. ACME mode answers 503 once the
    serving certificate is due, or when it cannot be read.
    """
    if not environ.get(DIRECTORY_ENV):
        return 200, {"status": "ok", "mode": "static"}
    try:
        leaf: Final = _serving_leaf(_tls_paths(environ)[2])
        due: Final = renewal_due_at(leaf)
    except (OSError, ValueError) as exc:
        return 503, {"status": "error", "mode": "acme", "detail": f"the serving certificate cannot be read: {exc}"}
    times: Final = {"not_after": leaf.not_valid_after_utc.isoformat(), "renew_at": due.isoformat()}
    if now >= due:
        return 503, {"status": "renew", "mode": "acme", **times}
    return 200, {"status": "ok", "mode": "acme", **times}


def mount_renewal_route(app: Any, environ: Mapping[str, str] = os.environ) -> None:
    """Add GET RENEWAL_PATH to the proxy app, once; the liveness probe asks it.

    The route stays out of the OpenAPI spec and declares no response model.
    Kubelet is its only client, and LiteLLM's /openapi.json and the Gamma
    customer spec are built from the app's spec. With a response model
    inferred from the ``JSONResponse`` annotation (a string under
    ``from __future__ import annotations``, imported only in this function),
    building that spec failed for the whole app in 1.112.2-kubetee.7.
    """
    from fastapi.responses import JSONResponse

    if any(getattr(route, "path", None) == RENEWAL_PATH for route in getattr(app, "routes", [])):
        return

    async def tls_renewal() -> JSONResponse:
        status, body = renewal_status(environ, datetime.datetime.now(datetime.UTC))
        return JSONResponse(status_code=status, content=body)

    app.add_api_route(
        path=RENEWAL_PATH,
        endpoint=tls_renewal,
        methods=["GET"],
        name="kubetee_tls_renewal",
        tags=["kubetee"],
        response_model=None,
        include_in_schema=False,
    )


if __name__ == "__main__":
    sys.exit(main())
