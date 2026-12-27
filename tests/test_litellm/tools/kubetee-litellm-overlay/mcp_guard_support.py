# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Loopback servers for the MCP decision guard tests: a tool server and a model that calls its tool."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class LoopbackServer:
    """Answers each JSON POST with ``reply(path, body)``; None is an empty 202."""

    def __init__(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                answer = owner.reply(self.path, body)
                raw = b"" if answer is None else json.dumps(answer).encode()
                self.send_response(202 if answer is None else 200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self.send_error(405)

            do_DELETE = do_GET

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reply(self, path: str, body: dict) -> dict | None:
        raise NotImplementedError


class ToolServer(LoopbackServer):
    """An outside MCP server with one tool, ``x-search``; ``calls`` is what reached it."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        super().__init__()

    def reply(self, path: str, body: dict) -> dict | None:
        method = body.get("method")
        if "id" not in body:
            return None
        if method == "initialize":
            result: dict = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "outside", "version": "1"},
            }
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"query": {"type": "string"}, "count": {"type": "integer"}}}
            result = {"tools": [{"name": "x-search", "description": "Search X posts", "inputSchema": schema}]}
        elif method == "tools/call":
            self.calls.append(body["params"]["arguments"])
            result = {"content": [{"type": "text", "text": "found nothing"}], "isError": False}
        else:
            return {"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "unknown method"}}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}


class ToolCallingModel(LoopbackServer):
    """A Responses API model: its first answer calls the tool with ``arguments``, the next one is a text."""

    def __init__(self) -> None:
        self.arguments: dict = {}
        self.requests: list[dict] = []
        super().__init__()

    def reply(self, path: str, body: dict) -> dict | None:
        self.requests.append(body)
        answered = "function_call_output" in json.dumps(body.get("input"))
        text = {"type": "output_text", "text": "done", "annotations": []}
        message = {"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [text]}
        name = next((t["name"] for t in body.get("tools") or [] if "x-search" in t.get("name", "")), "x-search")
        call = {
            "type": "function_call", "id": "f1", "call_id": "c1", "name": name, "status": "completed",
            "arguments": json.dumps(self.arguments),
        }  # fmt: skip
        return {
            "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "m",
            "output": [message if answered else call], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }  # fmt: skip
