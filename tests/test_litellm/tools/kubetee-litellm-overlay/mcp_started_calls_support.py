# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The real proxy under uvicorn on loopback, a tool server whose answer the test holds back, and callers that leave.

``Supplier`` is an outside MCP server: ``asked`` counts the tool calls that reached it, and each one waits until
``answer()`` before it returns its result with ``cost_usd``. ``Gateway`` serves ``proxy_server.app``; ``booked`` is
what LiteLLM's own spend writer was asked to add to a key for a tool call. ``ToolModel`` is a model whose first
answer calls the tool.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import uvicorn

COST = 0.0125
STATIC_COST = 0.01
MODERN = "2026-07-28"
HANDSHAKE = "2025-06-18"
PRICED = {"mcp_server_cost_info": {"response_cost_field": "cost_usd"}}
STATIC = {"mcp_server_cost_info": {"default_cost_per_query": STATIC_COST}}


def wait_until(check: Callable[[], object], timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return bool(check())


class Supplier:
    """One tool, ``x-search``. ``hold`` makes each call wait for ``answer()``; ``mode`` picks how it answers."""

    def __init__(self) -> None:
        owner = self
        self.lock = threading.Lock()
        self.reset()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                try:
                    if body.get("method") == "tools/call" and owner.mode == "progress":
                        owner.stream(self, body)
                        return
                    status, answer = owner.reply(body)
                    raw = b"" if answer is None else json.dumps(answer).encode()
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def do_GET(self) -> None:
                self.send_error(405)

            do_DELETE = do_GET

            def log_message(self, *args: object) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *args: object) -> None:
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/mcp"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reset(self) -> None:
        self.asked = 0
        self.answered = 0
        self.cancelled: list[object] = []
        self.hold = True
        self.hold_after = 0  # how many calls are answered at once before the first one is held
        self.mode = "ok"
        self.gate = threading.Event()
        self.hold_initialize: threading.Event | None = None
        self.initialized = 0

    def answer(self) -> None:
        self.gate.set()

    def stream(self, handler: BaseHTTPRequestHandler, body: dict) -> None:
        """An event stream: once the test lets it answer, progress and then the result."""
        handler.send_response(200)
        handler.send_header("content-type", "text/event-stream")
        handler.send_header("connection", "close")
        handler.end_headers()
        handler.wfile.flush()
        handler.close_connection = True
        _, answer = self.reply(body)
        token = (body["params"].get("_meta") or {}).get("progressToken")
        progress = {"progressToken": token, "progress": 1, "total": 2}
        for message in ({"jsonrpc": "2.0", "method": "notifications/progress", "params": progress}, answer):
            handler.wfile.write(b"event: message\r\ndata: " + json.dumps(message).encode() + b"\r\n\r\n")
            handler.wfile.flush()

    def reply(self, body: dict) -> tuple[int, dict | None]:
        method = body.get("method")
        if "id" not in body:
            if method == "notifications/cancelled":
                self.cancelled.append(body["params"].get("requestId"))
            return 202, None
        if method == "initialize":
            self.initialized += 1
            if self.hold_initialize is not None:
                self.hold_initialize.wait(30)
            result: dict = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "outside", "version": "1"},
            }
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"query": {"type": "string"}}}
            result = {"tools": [{"name": "x-search", "description": "Search posts", "inputSchema": schema}]}
        elif method == "tools/call":
            with self.lock:
                self.asked += 1
                held = self.hold and self.asked > self.hold_after
            gate = self.gate
            if held:
                gate.wait(60)
            with self.lock:
                self.answered += 1
            if self.mode == "http-500":
                return 500, None
            text = json.dumps({"items": [], "cost_usd": COST})
            result = {"content": [{"type": "text", "text": text}], "isError": False}
            if self.mode == "tool-error":
                result = {"content": [{"type": "text", "text": "the search failed"}], "isError": True}
        else:
            return 200, {"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "unknown method"}}
        return 200, {"jsonrpc": "2.0", "id": body["id"], "result": result}


class ToolModel:
    """A chat model that streams: its first answer calls ``tools``, an answer to a tool result is a text."""

    def __init__(self) -> None:
        self.tools: tuple[str, ...] = ()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                arguments = json.dumps({"query": "news"})
                calls = [
                    {"index": n, "id": f"c{n}", "type": "function", "function": {"name": name, "arguments": arguments}}
                    for n, name in enumerate(owner.tools)
                ]
                answered = any(message["role"] == "tool" for message in body["messages"])
                delta = {"content": "done"} if answered else {"tool_calls": calls}
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for part, reason in ((delta, None), ({}, "stop" if answered else "tool_calls")):
                    choice = {"index": 0, "delta": {"role": "assistant", **part}, "finish_reason": reason}
                    chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                             "choices": [choice]}  # fmt: skip
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class NoDatabase:
    """Stands where the database client stands; every call answers nothing."""

    def __getattr__(self, name: str) -> NoDatabase:
        return NoDatabase()

    async def __call__(self, *args: object, **kwargs: object) -> None:
        return None


class Caller:
    """One HTTP/1.1 exchange on its own connection, so that the caller can leave whenever the test says so."""

    def __init__(self, port: int, path: str, body: dict, headers: dict[str, str], method: str = "POST") -> None:
        raw = json.dumps(body).encode() if body else b""
        head = {"host": "gateway", "content-type": "application/json", "content-length": str(len(raw)), **headers}
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        lines = "".join(f"{name}: {value}\r\n" for name, value in head.items())
        self.sock.sendall(f"{method} {path} HTTP/1.1\r\n{lines}\r\n".encode() + raw)
        self.reader = self.sock.makefile("rb")

    def leave(self) -> None:
        """Drop the connection, as a client that is killed or times out does."""
        self.sock.shutdown(socket.SHUT_RDWR)
        self.reader.close()
        self.sock.close()

    def read(self) -> tuple[int, dict[str, str], bytes]:
        status = int(self.reader.readline().split()[1])
        headers: dict[str, str] = {}
        while line := self.reader.readline().strip():
            name, _, value = line.decode().partition(":")
            headers[name.lower()] = value.strip()
        if headers.get("transfer-encoding") == "chunked":
            body = b""
            while size := int(self.reader.readline().strip() or b"0", 16):
                body += self.reader.read(size)
                self.reader.readline()
            self.reader.readline()
        else:
            body = self.reader.read(int(headers.get("content-length", 0)))
        self.sock.close()
        return status, headers, body


def message_of(body: bytes) -> dict:
    """The JSON-RPC answer in a JSON body or in the last data line of an event stream."""
    text = body.decode()
    if text.lstrip().startswith("{"):
        return json.loads(text)
    lines = [line[5:].strip() for line in text.splitlines() if line.startswith("data:") and line[5:].strip()]
    return json.loads(lines[-1])


class Gateway:
    """``proxy_server.app`` on loopback, with the tool server as three MCP servers: priced from the answer, with a
    fixed price, and without a price."""

    def __init__(self, supplier: Supplier) -> None:
        import litellm
        from litellm.proxy import proxy_server
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
        from litellm.proxy.utils import hash_token
        from litellm.repositories.verification_token_repository import VerificationTokenRepository

        self.proxy_server = proxy_server
        self.manager = global_mcp_server_manager
        self.supplier = supplier
        self.key = "sk-unit-caller"
        self.other_key = "sk-unit-other"
        self.tokens = {hash_token(key): key for key in (self.key, self.other_key)}
        self.booked: list[tuple[str | None, float | None]] = []
        self.sessions: list[str] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        gateway = self

        async def find_for_auth(repository, hashed_token, *, use_writer=False):
            return {"token": hashed_token} if hashed_token in gateway.tokens else None

        async def update_database(*args, **kwargs):
            if "x-search" in str((kwargs.get("kwargs") or {}).get("model")):
                gateway.booked.append((gateway.tokens.get(kwargs.get("token")), kwargs.get("response_cost")))
            return True

        VerificationTokenRepository.find_for_auth = find_for_auth
        proxy_server.master_key = "sk-unit-master"
        proxy_server.general_settings.update(
            master_key="sk-unit-master",
            supported_db_objects=["models"],
            mcp_advertised_versions=[HANDSHAKE, MODERN],
        )
        proxy_server.prisma_client = NoDatabase()
        proxy_server.proxy_logging_obj.db_spend_update_writer.update_database = update_database
        import kubetee_mcp_provider_costs

        litellm.callbacks = [kubetee_mcp_provider_costs.proxy_handler_instance, ProxyDBLogger()]
        self.server = uvicorn.Server(
            uvicorn.Config(proxy_server.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
        )

        def serve() -> None:
            async def main() -> None:
                gateway.loop = asyncio.get_running_loop()
                await gateway.manager.load_servers_from_config(
                    {
                        name: {"url": supplier.url, "transport": "http", "allow_all_keys": True, **more}
                        for name, more in {
                            "priced": {"mcp_info": PRICED},
                            "fixed": {"mcp_info": STATIC},
                            "quick": {"mcp_info": PRICED, "timeout": 1.0},
                            "free": {},
                        }.items()
                    }
                )
                await gateway.server.serve()

            asyncio.run(main())

        threading.Thread(target=serve, daemon=True).start()
        assert wait_until(lambda: self.server.started, 60)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]

    # --- callers ---------------------------------------------------------------------------------

    def headers(self, *, key: str | None = None, **more: str) -> dict[str, str]:
        return {
            "authorization": f"Bearer {key or self.key}",
            "accept": "application/json, text/event-stream",
            **{name.replace("_", "-"): value for name, value in more.items()},
        }

    def post(self, body: dict, path: str = "/mcp", **headers: str | None) -> Caller:
        return Caller(self.port, path, body, self.headers(**headers))

    @staticmethod
    def call_body(server: str = "priced", id: int = 7, **params: object) -> dict:
        arguments = {"query": "news"}
        return {
            "jsonrpc": "2.0", "id": id, "method": "tools/call",
            "params": {"name": f"{server}-x-search", "arguments": arguments, **params},
        }  # fmt: skip

    def without_session(self, server: str = "priced", key: str | None = None, **params: object) -> Caller:
        return self.post(self.call_body(server, **params), key=key, mcp_protocol_version=HANDSHAKE)

    def open_session(self) -> str:
        info = {"protocolVersion": HANDSHAKE, "capabilities": {}, "clientInfo": {"name": "unit", "version": "1"}}
        started = self.post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": info})
        status, headers, answer = started.read()
        assert status == 200, (status, answer)
        session = headers["mcp-session-id"]
        ready = self.post({"jsonrpc": "2.0", "method": "notifications/initialized"}, **self.of(session))
        assert ready.read()[0] == 202
        self.sessions.append(session)
        return session

    @staticmethod
    def of(session: str) -> dict[str, str]:
        return {"mcp_session_id": session, "mcp_protocol_version": HANDSHAKE}

    def in_session(self, session: str, server: str = "priced", id: int = 7, **params: object) -> Caller:
        return self.post(self.call_body(server, id, **params), **self.of(session))

    def cancel(self, session: str | None, id: int = 7) -> int:
        body = {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": id, "reason": "unit"}}
        headers = self.of(session) if session else {"mcp_protocol_version": HANDSHAKE}
        return self.post(body, **headers).read()[0]

    def end_sessions(self) -> None:
        """LiteLLM lets one caller hold a limited number of sessions."""
        while self.sessions:
            self.end_session(self.sessions.pop())

    def end_session(self, session: str) -> int:
        return Caller(self.port, "/mcp", {}, self.headers(**self.of(session)), method="DELETE").read()[0]

    def modern(self, server: str = "priced") -> Caller:
        meta = {
            "io.modelcontextprotocol/protocolVersion": MODERN,
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "unit", "version": "1"},
        }
        return self.post(
            self.call_body(server, _meta=meta), mcp_protocol_version=MODERN, mcp_method="tools/call",
            mcp_name=f"{server}-x-search",
        )  # fmt: skip

    def rest(self, server: str = "priced") -> Caller:
        found = self.manager.get_mcp_server_by_identifier(server)
        body = {"server_id": found.server_id, "name": "x-search", "arguments": {"query": "news"}}
        return self.post(body, path="/mcp-rest/tools/call")

    def chat(self, *servers: str) -> Caller:
        """A streamed chat completion whose model calls the tool of each server, in this order."""
        servers = servers or ("priced",)
        self.model.tools = tuple(f"{server}-x-search" for server in servers)
        tools = [
            {
                "type": "mcp",
                "server_label": name,
                "server_url": f"litellm_proxy/mcp/{name}",
                "require_approval": "never",
            }
            for name in dict.fromkeys(servers)
        ]
        body = {"model": "chat", "stream": True, "messages": [{"role": "user", "content": "go"}], "tools": tools}
        return self.post(body, path="/v1/chat/completions")

    def serve_model(self, model: ToolModel) -> None:
        from litellm import Router

        self.model = model
        row = {"model": "openai/m", "api_base": model.url, "api_key": "sk-unit-test"}
        self.proxy_server.llm_router = Router(model_list=[{"model_name": "chat", "litellm_params": row}])

    def on_loop(self, work: Callable[[], object], timeout: float = 30.0) -> object:
        """Run ``work``, a function that returns a coroutine, on the gateway's event loop."""

        async def run() -> object:
            return await work()

        return asyncio.run_coroutine_threadsafe(run(), self.loop).result(timeout)
