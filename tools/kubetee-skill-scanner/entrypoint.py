from __future__ import annotations

import hashlib
import hmac
import os
import ssl
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final

import server
import uvicorn
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import TypeAdapter, ValidationError
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

INVALID_CONFIGURATION: Final = "Skill scanner configuration is invalid"
TLS_CHANGED: Final = "TLS certificate or key changed; exiting for restart"
BODY_LIMIT: Final = 65 * 1024 * 1024
REJECTED_SCAN: Final = "ZIP upload with use_llm=false is required"
BOOL: Final = TypeAdapter(bool)


def _read_api_key(environ: Mapping[str, str]) -> bytes:
    if "SKILL_SCANNER_API_KEY" in environ:
        raise ValueError
    key_file: Final = Path(environ.get("SKILL_SCANNER_API_KEY_FILE", "/run/secrets/skill-scanner/api-key"))
    key: Final = key_file.read_bytes().removesuffix(b"\n")
    if len(key) < 32:
        raise ValueError
    return key


def _fingerprints(cert: Path, tls_key: Path) -> tuple[bytes, bytes]:
    return hashlib.sha256(cert.read_bytes()).digest(), hashlib.sha256(tls_key.read_bytes()).digest()


def _tls_files_unchanged(cert: Path, tls_key: Path, expected: tuple[bytes, bytes]) -> bool:
    try:
        return _fingerprints(cert, tls_key) == expected
    except OSError:
        return False


def _watch_tls(cert: Path, tls_key: Path, expected: tuple[bytes, bytes], check_interval: float) -> None:
    while _tls_files_unchanged(cert, tls_key, expected):
        time.sleep(check_interval)
    sys.stderr.write(TLS_CHANGED + "\n")
    sys.stderr.flush()
    os._exit(1)


async def _send_json(send: Send, status: int, detail: str) -> None:
    body: Final = ('{"detail":"' + detail + '"}').encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": ((b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())),
        }
    )
    await send({"type": "http.response.body", "body": body})


@dataclass(frozen=True, slots=True)
class _UploadGuard:
    app: ASGIApp
    api_key: bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers: Final = Headers(scope=scope)
        authorization: Final = headers.get("authorization", "")
        scheme, separator, token = authorization.partition(" ")
        if not separator or scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), self.api_key):
            await _send_json(send, 401, "Invalid scanner credentials")
            return
        declared_length: Final = headers.get("content-length")
        if declared_length is not None:
            try:
                length: Final = int(declared_length)
            except ValueError:
                await _send_json(send, 400, "Invalid Content-Length")
                return
            if length < 0:
                await _send_json(send, 400, "Invalid Content-Length")
                return
            if length > BODY_LIMIT:
                await _send_json(send, 413, "Request body exceeds 65 MiB")
                return
        messages: list[Message] = []
        received = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            messages.append(message)
            received += len(message.get("body", b""))
            if received > BODY_LIMIT:
                await _send_json(send, 413, "Request body exceeds 65 MiB")
                return
            if not message.get("more_body", False):
                break
        replay: Final = iter(messages)
        await self.app(scope, lambda: _replay_message(replay, receive), send)


def _replay_message(messages: Iterator[Message], receive: Receive) -> Awaitable[Message]:
    async def replay() -> Message:
        message: Final = next(messages, None)
        return message if message is not None else await receive()

    return replay()


def _authentication(api_key: bytes) -> Callable[[Request, HTTPAuthorizationCredentials | None], Awaitable[None]]:
    async def authenticate(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))],
    ) -> None:
        supplied: Final = credentials.credentials.encode() if credentials is not None else b""
        if not hmac.compare_digest(supplied, api_key):
            raise HTTPException(status_code=401, detail="Invalid scanner credentials")
        form: Final = await request.form()
        try:
            use_llm: Final = BOOL.validate_python(form.get("use_llm", False))
        except ValidationError:
            raise HTTPException(status_code=400, detail=REJECTED_SCAN) from None
        if use_llm or form.get("file") is None:
            raise HTTPException(status_code=400, detail=REJECTED_SCAN)

    return authenticate


def main(*, check_interval: float = 30.0) -> None:
    try:
        api_key: Final = _read_api_key(os.environ)
        cert: Final = Path(os.environ.get("SKILL_SCANNER_TLS_CERT", "/run/tls/tls.crt"))
        tls_key: Final = Path(os.environ.get("SKILL_SCANNER_TLS_KEY", "/run/tls/tls.key"))
        expected: Final = _fingerprints(cert, tls_key)
        context: Final = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.maximum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(cert, tls_key)
        # Mutual TLS: only a caller holding a certificate from this CA (the
        # east-west CA, i.e. the gateway) completes a handshake. The bearer key
        # is still required on top.
        client_ca: Final = Path(os.environ.get("SKILL_SCANNER_TLS_CLIENT_CA", "/run/tls/ca.pem"))
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(cafile=client_ca)
        port: Final = int(os.environ.get("PORT", "8443"))
        if not 0 < port < 65536:
            raise ValueError
    except (OSError, ValueError, ssl.SSLError):
        raise SystemExit(INVALID_CONFIGURATION) from None

    server.app.dependency_overrides[server.authenticate] = _authentication(api_key)
    watcher: Final = threading.Thread(
        target=_watch_tls,
        args=(cert, tls_key, expected, check_interval),
        daemon=True,
    )
    watcher.start()
    config: Final = uvicorn.Config(
        _UploadGuard(server.app, api_key),
        host="0.0.0.0",
        port=port,
        access_log=False,
        limit_concurrency=4,
        ssl_context_factory=lambda _config, _default: context,
    )
    uvicorn.Server(config).run()


if __name__ == "__main__":
    main()
