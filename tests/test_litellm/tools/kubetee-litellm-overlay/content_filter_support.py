# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The real proxy app with every always-on overlay hook, in front of a local backend that records each call."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

OVERLAY = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
MASTER_KEY = "sk-unit-test-master"


def load_overlay() -> None:
    """Run the overlay's sitecustomize, as the image does at interpreter start."""
    if str(OVERLAY) not in sys.path:
        sys.path.insert(0, str(OVERLAY))
    spec = importlib.util.spec_from_file_location("kubetee_sitecustomize_content_filter", OVERLAY / "sitecustomize.py")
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
_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "backend", "stop_reason": "end_turn",
    "stop_sequence": None, "content": [{"type": "text", "text": "hello"}],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
_MESSAGE_EVENTS = [
    {"type": "message_start", "message": {**_MESSAGE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
]
_IMAGE_EVENTS = [
    {"type": "image_generation.partial_image", "b64_json": "aGk=", "partial_image_index": 0, "created_at": 1,
     "size": "1024x1024", "quality": "high", "background": "opaque", "output_format": "png"},
    {"type": "image_generation.completed", "b64_json": "aGk=", "created_at": 1, "size": "1024x1024", "quality": "high",
     "background": "opaque", "output_format": "png",
     "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
               "input_tokens_details": {"image_tokens": 0, "text_tokens": 1}}},
]


def _response_events(response: dict) -> list[dict]:
    item = response["output"][0]
    begun = {**item, "status": "in_progress", "content": []}
    return [
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": begun},
        {"type": "response.output_text.delta", "sequence_number": 2, "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "delta": "hello"},
        {"type": "response.output_item.done", "sequence_number": 3, "output_index": 0, "item": item},
        {"type": "response.completed", "sequence_number": 4, "response": response},
    ]


def _named_events(events: list[dict]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class Backend:
    """An OpenAI-shaped model backend. ``/down/...`` answers 500.

    As OpenAI's Responses API does, it keeps every answer of ``/responses``
    unless the request says ``"store": false``, and gives it back on
    ``GET /responses/{id}``. It also answers Anthropic's ``/messages`` and the
    decision models' ``/systemone``.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bytes]] = []
        self.headers: list[dict[str, str]] = []  # the request headers of each call, names in lower case
        self.stored: dict[str, dict] = {}
        self.instead: dict[str, bytes] = {}  # the end of a path -> the JSON body to answer there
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
                backend.headers.append({name.lower(): value for name, value in self.headers.items()})
                path = self.path.partition("?")[0]
                streamed = b'"stream":true' in body.replace(b" ", b"")
                instead = next((answer for end, answer in backend.instead.items() if path.endswith(end)), None)
                if path.startswith("/down/"):
                    self._send(500, b'{"error": {"message": "backend is down"}}')
                elif instead is not None:
                    self._send(200, instead)
                elif path.endswith("/messages"):
                    if streamed:
                        self._send(200, _named_events(_MESSAGE_EVENTS), "text/event-stream")
                    else:
                        self._send(200, json.dumps(_MESSAGE).encode())
                elif path.endswith("/systemone"):
                    self._send(200, json.dumps({"answers": {name: {"type": "noul", "noul": 0.5} for name in json.loads(body)["questions"]},
                                                "usage": {"input_tokens": 1, "output_tokens": 1}}).encode())
                elif path.endswith("/images/generations") and streamed:
                    self._send(200, _named_events(_IMAGE_EVENTS), "text/event-stream")
                elif path.endswith("/chat/completions") and streamed:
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
                    response = {**_RESPONSE, "id": f"resp_{hashlib.sha256(body).hexdigest()}"}
                    if json.loads(body).get("store") is not False:
                        backend.stored[response["id"]] = response
                    if streamed:
                        self._send(200, _named_events(_response_events(response)), "text/event-stream")
                    else:
                        self._send(200, json.dumps(response).encode())
                elif self.command == "GET" and path.rpartition("/")[0].endswith("/responses"):
                    kept = backend.stored.get(path.rpartition("/")[2])
                    if kept is None:
                        self._send(404, b'{"error": {"message": "no such response"}}')
                    else:
                        self._send(200, json.dumps(kept).encode())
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
                elif "/videos" in path:
                    self._send(200, json.dumps(_VIDEO).encode())
                else:
                    self._send(404, b'{"error": {"message": "no such route"}}')

            def do_GET(self) -> None:  # noqa: N802  # the base class's name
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
