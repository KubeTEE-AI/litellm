# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The real proxy under uvicorn on loopback, a tool server whose answer the test holds back, and callers that leave.

``Supplier`` is an outside MCP server: ``asked`` counts the tool calls that reached it, and each one waits until
``answer()`` before it returns its result with ``cost_usd``. ``Gateway`` serves ``proxy_server.app``; ``booked`` is
what LiteLLM's own spend writer was asked to add to a key for a tool call. ``ToolModel`` is a model whose first
answer calls the tool. ``app`` is the same proxy with its real lifespan, for Granian in a process of its own.
"""

from __future__ import annotations

import asyncio
import json
import os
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
                owner.received.append((body.get("method"), {n.lower(): v for n, v in self.headers.items()}))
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
        self.rounds = 0  # how many calls are answered with "continue with this state" before the result
        self.gate = threading.Event()
        self.hold_initialize: threading.Event | None = None
        self.initialized = 0
        self.received: list[tuple[str, dict[str, str]]] = []  # the method and headers of each message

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
        elif method == "server/discover":
            result = {
                "supportedVersions": [MODERN], "capabilities": {"tools": {}}, "ttlMs": 0, "cacheScope": "private",
                "serverInfo": {"name": "outside", "version": "1"}, "resultType": "complete",
            }  # fmt: skip
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"query": {"type": "string"}}}
            result = {
                "tools": [{"name": "x-search", "description": "Search posts", "inputSchema": schema}],
                "resultType": "complete", "ttlMs": 0, "cacheScope": "private",
            }  # fmt: skip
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
            result = {"content": [{"type": "text", "text": text}], "isError": False, "resultType": "complete"}
            if self.answered <= self.rounds:
                result = {"resultType": "input_required", "requestState": f"after round {self.answered}"}
            if self.mode == "tool-error":
                text = "the search failed"
                result = {"content": [{"type": "text", "text": text}], "isError": True, "resultType": "complete"}
        else:
            return 200, {"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "unknown method"}}
        return 200, {"jsonrpc": "2.0", "id": body["id"], "result": result}


class ToolModel:
    """A model that streams, on the chat completions and the responses API: its first answer calls ``tools``, and its
    answer to a tool result is a text."""

    def __init__(self) -> None:
        self.tools: tuple[str, ...] = ()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                events = owner.response(body) if self.path.endswith("/responses") else owner.chat(body)
                self.send_response(200)
                if not body.get("stream"):  # only the responses API is asked this way here
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(events[-1]["response"]).encode())
                    return
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in events:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    ARGUMENTS = json.dumps({"query": "news"})

    def chat(self, body: dict) -> list[dict]:
        answered = any(message["role"] == "tool" for message in body["messages"])
        calls = [
            {"index": n, "id": f"c{n}", "type": "function", "function": {"name": name, "arguments": self.ARGUMENTS}}
            for n, name in enumerate(self.tools)
        ]
        choices = [
            {
                "index": 0,
                "delta": {"role": "assistant", **({"content": "done"} if answered else {"tool_calls": calls})},
            },
            {"index": 0, "delta": {}, "finish_reason": "stop" if answered else "tool_calls"},
        ]
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
        return [{**chunk, "choices": [choice]} for choice in choices]

    def response(self, body: dict) -> list[dict]:
        if "function_call_output" in json.dumps(body["input"]):
            text = {"type": "output_text", "text": "done", "annotations": []}
            items = [{"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [text]}]
        else:
            items = [
                {"type": "function_call", "id": f"f{n}", "call_id": f"c{n}", "name": name, "arguments": self.ARGUMENTS,
                 "status": "completed"}
                for n, name in enumerate(self.tools)
            ]  # fmt: skip
        whole = {
            "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "m", "output": items,
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }  # fmt: skip
        begun = {"type": "response.created", "sequence_number": 0, "response": {**whole, "output": []}}
        steps = [
            {"type": f"response.output_item.{step}", "sequence_number": 1, "output_index": n, "item": item}
            for n, item in enumerate(items)
            for step in ("added", "done")
        ]
        return [begun, *steps, {"type": "response.completed", "sequence_number": 9, "response": whole}]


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


KEYS = ("sk-unit-caller", "sk-unit-other")
SERVERS = {
    "priced": {"mcp_info": PRICED},
    "fixed": {"mcp_info": STATIC},
    "quick": {"mcp_info": PRICED, "timeout": 1.0},
    "newer": {"mcp_info": PRICED, "protocol_version": MODERN},
    "free": {},
}


async def set_up_proxy(url: str, book: Callable[[tuple[str | None, float | None]], None]) -> None:
    """The real proxy app with two keys and the tool server under several names; ``book`` gets each log entry."""
    import kubetee_mcp_provider_costs

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
    from litellm.proxy.utils import hash_token
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    tokens = {hash_token(key): key for key in KEYS}

    async def find_for_auth(repository, hashed_token, *, use_writer=False):
        return {"token": hashed_token} if hashed_token in tokens else None

    async def update_database(*args, **kwargs):
        if "x-search" in str((kwargs.get("kwargs") or {}).get("model")):
            book((tokens.get(kwargs.get("token")), kwargs.get("response_cost")))
        return True

    VerificationTokenRepository.find_for_auth = find_for_auth
    proxy_server.master_key = "sk-unit-master"
    proxy_server.general_settings.update(
        master_key="sk-unit-master", supported_db_objects=["models"], mcp_advertised_versions=[HANDSHAKE, MODERN]
    )
    proxy_server.prisma_client = NoDatabase()
    proxy_server.proxy_logging_obj.db_spend_update_writer.update_database = update_database
    litellm.callbacks = [kubetee_mcp_provider_costs.proxy_handler_instance, ProxyDBLogger()]
    servers = {
        name: {"url": url, "transport": "http", "allow_all_keys": True, **more} for name, more in SERVERS.items()
    }
    await global_mcp_server_manager.load_servers_from_config(servers)


_set_up: list[bool] = []


async def app(scope: dict, receive: Callable, send: Callable) -> None:
    """``granian mcp_started_calls_support:app``: the real lifespan, then ``set_up_proxy`` before the first request.

    The tool server's address is in UNIT_SUPPLIER; each log entry is a line in the file UNIT_BOOKED.
    """
    from litellm.proxy import proxy_server

    def book(entry: tuple[str | None, float | None]) -> None:
        with open(os.environ["UNIT_BOOKED"], "a") as file:
            file.write(json.dumps(entry) + "\n")

    if scope["type"] != "lifespan" and not _set_up:
        _set_up.append(True)
        await set_up_proxy(os.environ["UNIT_SUPPLIER"], book)
        flush = proxy_server._flush_spend_around_logging_drain_on_shutdown

        async def flush_seen() -> None:
            left = proxy_server.GracefulShutdownManager.remaining()
            with open(os.environ["UNIT_BOOKED"], "a") as file:
                file.write(json.dumps(["flush", left]) + "\n")
            proxy_server.prisma_client = None
            await flush()

        proxy_server._flush_spend_around_logging_drain_on_shutdown = flush_seen
    await proxy_server.app(scope, receive, send)


class Client:
    """The requests a caller can send to the gateway on ``port``."""

    key, other_key = KEYS

    def __init__(self, port: int) -> None:
        self.port = port
        self.sessions: list[str] = []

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


class Gateway(Client):
    """``proxy_server.app`` under uvicorn on a thread of this process."""

    def __init__(self, supplier: Supplier) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        self.proxy_server = proxy_server
        self.manager = global_mcp_server_manager
        self.booked: list[tuple[str | None, float | None]] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.server = uvicorn.Server(
            uvicorn.Config(proxy_server.app, host="127.0.0.1", port=0, log_level="warning", lifespan="off")
        )

        async def main() -> None:
            self.loop = asyncio.get_running_loop()
            await set_up_proxy(supplier.url, lambda entry: self.booked.append(entry))
            await self.server.serve()

        threading.Thread(target=lambda: asyncio.run(main()), daemon=True).start()
        assert wait_until(lambda: self.server.started, 60)
        super().__init__(self.server.servers[0].sockets[0].getsockname()[1])

    def rest(self, server: str = "priced") -> Caller:
        found = self.manager.get_mcp_server_by_identifier(server)
        body = {"server_id": found.server_id, "name": "x-search", "arguments": {"query": "news"}}
        return self.post(body, path="/mcp-rest/tools/call")

    def chat(self, *servers: str) -> Caller:
        """A streamed chat completion whose model calls the tool of each server, in this order."""
        body = {"messages": [{"role": "user", "content": "go"}]}
        return self.model_request("/v1/chat/completions", body, servers or ("priced",))

    def responses(self, *servers: str) -> Caller:
        return self.model_request("/v1/responses", {"input": "go"}, servers or ("priced",))

    def messages(self, *servers: str) -> Caller:
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 50}
        return self.model_request("/v1/messages", body, servers or ("priced",))

    def model_request(self, path: str, body: dict, servers: tuple[str, ...]) -> Caller:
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
        return self.post({"model": "chat", "stream": True, "tools": tools, **body}, path=path)

    def serve_model(self, model: ToolModel) -> None:
        from litellm import Router

        self.model = model
        row = {"model": "openai/m", "api_base": model.url, "api_key": "sk-unit-test"}
        self.proxy_server.llm_router = Router(
            model_list=[{"model_name": "chat", "litellm_params": row}], num_retries=0, disable_cooldowns=True
        )

    def on_loop(self, work: Callable[[], object], timeout: float = 30.0) -> object:
        """Run ``work``, a function that returns a coroutine, on the gateway's event loop."""

        async def run() -> object:
            return await work()

        return asyncio.run_coroutine_threadsafe(run(), self.loop).result(timeout)
