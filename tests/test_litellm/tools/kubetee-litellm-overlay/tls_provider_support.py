# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A local HTTPS server that stands in for a model provider, or for a backend that asks for a client certificate.

Not a test file. It records every connection and every request, and it answers count paths, chat completions
and text completions.
"""

from __future__ import annotations

import json
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import backend_pin_support as support

REMOTE_COUNT = 424242  # this server's answer on a count path
TEXT = "served over TLS"
_USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def _answer(path: str) -> dict:
    if path.endswith("/chat/completions"):
        return {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "usage": _USAGE,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": TEXT}}]}
    if path.endswith("/completions"):
        return {"id": "t", "object": "text_completion", "created": 0, "model": "m", "usage": _USAGE,
                "choices": [{"index": 0, "finish_reason": "stop", "text": TEXT, "logprobs": None}]}
    if path.endswith("/tokenize-text"):
        return {"token_ids": [{"token_id": 1, "string_token": "a", "token_bytes": [97]}]}
    return {"object": "response.input_tokens", "input_tokens": REMOTE_COUNT, "inputTokens": REMOTE_COUNT,
            "totalTokens": REMOTE_COUNT}


class Provider:
    """``client_ca`` signs the client certificates it asks for: a client may leave one out unless ``require_client``."""

    def __init__(self, authority: support.Authority, host: str, *, client_ca: support.Authority | None = None,
                 require_client: bool = False, extra_hosts: tuple[str, ...] = ()) -> None:
        self.host = host
        self.connections = 0
        self.requests: list[tuple[str, bytes]] = []
        self.client_certificates = 0
        cert_file, key_file, _ = authority.issue(host.split(".")[0], hosts=(host, "localhost", *extra_hosts))
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802  # the base class's name
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path.partition("?")[0]
                provider.requests.append((path, body))
                provider.client_certificates += bool(self.connection.getpeercert())
                if json.loads(body or b"{}").get("stream"):
                    self._stream(chat=path.endswith("/chat/completions"))
                    return
                data = json.dumps(_answer(path)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self, chat: bool) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for text, finish in ((TEXT, None), ("", "stop")):
                    choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
                    choice |= {"delta": {"role": "assistant", "content": text}} if chat else {"text": text, "logprobs": None}
                    kind = "chat.completion.chunk" if chat else "text_completion"
                    chunk = {"id": "s", "object": kind, "created": 0, "model": "m", "choices": [choice]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.close_connection = True

            def log_message(self, *args: object) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def verify_request(self, request: Any, client_address: Any) -> bool:
                provider.connections += 1
                return True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # a client that gave up in the TLS handshake

        self.server = Server(("127.0.0.1", 0), Handler)
        context = support.server_context(authority, cert_file, key_file)
        if client_ca is not None:
            context.load_verify_locations(str(client_ca.ca_file))
            context.verify_mode = ssl.CERT_REQUIRED if require_client else ssl.CERT_OPTIONAL
        # The handshake runs in the connection's own thread, so a client that fails it does not end the server.
        self.server.socket = context.wrap_socket(self.server.socket, server_side=True, do_handshake_on_connect=False)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"https://localhost:{self.port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
