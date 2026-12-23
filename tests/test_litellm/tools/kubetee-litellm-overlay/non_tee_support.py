# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The real proxy app with every always-on overlay hook, in front of a local backend that records each call."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

OVERLAY = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
MASTER_KEY = "sk-unit-test-master"
HEADER = "X-KubeTEE-Allow-Non-TEE"


def load_overlay() -> None:
    """Run the overlay's sitecustomize, as the image does at interpreter start."""
    if str(OVERLAY) not in sys.path:
        sys.path.insert(0, str(OVERLAY))
    spec = importlib.util.spec_from_file_location("kubetee_sitecustomize_non_tee", OVERLAY / "sitecustomize.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


_CHAT = {
    "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "backend",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_RESPONSE = {
    "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "backend",
    "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}]}],
    "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
_IMAGE = {"created": 1, "data": [{"b64_json": "aGk="}]}
_VIDEO = {"id": "video_1", "object": "video", "status": "queued", "created_at": 1, "model": "backend",
          "progress": 0, "seconds": "4", "size": "720x1280"}


_FILE = {"id": "file-1", "object": "file", "bytes": 1, "created_at": 1, "filename": "a.jsonl", "purpose": "batch",
         "status": "processed"}
_BATCH = {"id": "batch_1", "object": "batch", "endpoint": "/v1/chat/completions", "input_file_id": "file-1",
          "completion_window": "24h", "status": "validating", "created_at": 1}


class Backend:
    """An OpenAI-shaped model backend. ``/down/...`` answers 500."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bytes]] = []
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _answer(self, body: bytes) -> None:
                backend.calls.append((self.command, self.path, body))
                path = self.path.partition("?")[0]
                if path.startswith("/down/"):
                    self._send(500, b'{"error": {"message": "backend is down"}}')
                elif path.endswith("/chat/completions") and b'"stream":true' in body.replace(b" ", b""):
                    chunk = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "backend",
                             "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"},
                                          "finish_reason": "stop"}]}
                    self._send(200, f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream")
                elif path.endswith("/chat/completions"):
                    self._send(200, json.dumps(_CHAT).encode())
                elif path.endswith("/completions"):
                    self._send(200, json.dumps({
                        "id": "cmpl-1", "object": "text_completion", "created": 1, "model": "backend",
                        "choices": [{"index": 0, "finish_reason": "stop", "text": "hello"}],
                        "usage": _CHAT["usage"]}).encode())
                elif path.endswith("/responses"):
                    self._send(200, json.dumps(_RESPONSE).encode())
                elif path.endswith("/embeddings"):
                    self._send(200, json.dumps({
                        "object": "list", "model": "backend", "usage": {"prompt_tokens": 1, "total_tokens": 1},
                        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]}).encode())
                elif "/images/" in path:
                    self._send(200, json.dumps(_IMAGE).encode())
                elif path.endswith("/audio/speech"):
                    self._send(200, b"audio", "audio/mpeg")
                elif path.endswith("/content"):
                    self._send(200, b"mp4-bytes", "video/mp4")
                elif "/files" in path:
                    self._send(200, json.dumps(_FILE).encode())
                elif "/batches" in path:
                    self._send(200, json.dumps(_BATCH).encode())
                elif "/videos" in path:
                    self._send(200, json.dumps(_VIDEO).encode())
                else:
                    self._send(404, b'{"error": {"message": "no such route"}}')

            def do_GET(self) -> None:  # noqa: N802  # the base class's name
                self._answer(b"")

            def do_DELETE(self) -> None:  # noqa: N802  # the base class's name
                self._answer(b"")

            def do_POST(self) -> None:  # noqa: N802  # the base class's name
                self._answer(self.rfile.read(int(self.headers.get("content-length") or 0)))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def row(self, group: str, row_id: str, *, tags: list[str], prefix: str = "ok", mode: str = "chat", **params) -> dict:
        return {
            "model_name": group,
            "litellm_params": {"model": "openai/backend", "api_base": f"{self.url}/{prefix}/v1", "api_key": "sk-backend",
                               "tags": tags, **params},
            "model_info": {"id": row_id, "mode": mode},
        }


async def call(method: str, path: str, *, headers: dict | None = None, **kwargs) -> httpx.Response:
    from litellm.proxy import proxy_server

    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.request(
            method, path, headers={"Authorization": f"Bearer {MASTER_KEY}", **(headers or {})}, **kwargs
        )
