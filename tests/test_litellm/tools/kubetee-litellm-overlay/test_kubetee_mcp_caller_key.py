# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""No tool server receives the key its caller authenticates with to the gateway.

Every case is a request to the real proxy app under uvicorn on loopback; a loopback tool server keeps the headers of
each message. The server rows pass on headers a client can send, under several names.
"""

from __future__ import annotations

import ast
import base64
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path[:0] = [str(OVERLAY), str(Path(__file__).resolve().parent)]

import kubetee_mcp_caller_key as caller_key  # noqa: E402
import mcp_started_calls_support as support  # noqa: E402
from mcp_started_calls_support import HANDSHAKE, Gateway, Supplier, message_of  # noqa: E402

caller_key.install_on_import()

KEY, _ = support.KEYS
REFUSED = "sk-unit-refused"
MASTER = "sk-unit-master"
OWN = "token-for-the-tool-server"
PASSED_ON = ["Authorization", "x-litellm-api-key", "x-api-key", "api-key", "x-renamed", "x-region"]


class Api:
    """An HTTP API behind an OpenAPI row: it keeps the headers of each request."""

    def __init__(self) -> None:
        self.received: list[dict[str, str]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                owner.received.append({name.lower(): value for name, value in self.headers.items()})
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def supplier():
    return Supplier()


@pytest.fixture(scope="module")
def api():
    return Api()


@pytest.fixture(scope="module")
def running(supplier, api, tmp_path_factory):
    spec = tmp_path_factory.mktemp("spec") / "api.json"
    operation = {"operationId": "getregion", "summary": "Region", "responses": {"200": {"description": "ok"}}}
    spec.write_text(
        json.dumps(
            {
                "openapi": "3.0.0",
                "info": {"title": "api", "version": "1"},
                "servers": [{"url": api.url}],
                "paths": {"/region": {"get": operation}},
            }
        )
    )
    support.SERVERS["named"] = {"extra_headers": PASSED_ON}
    support.SERVERS["bearer"] = {"extra_headers": PASSED_ON, "auth_type": "bearer_token"}
    support.SERVERS["described"] = {"extra_headers": PASSED_ON, "url": api.url, "spec_path": str(spec)}
    # Rows for which LiteLLM admits a request without a sign-in, or asks the tool server before the session starts.
    support.SERVERS["open"] = {"extra_headers": PASSED_ON, "auth_type": "true_passthrough"}
    support.SERVERS["opendescribed"] = {**support.SERVERS["described"], "auth_type": "true_passthrough"}
    support.SERVERS["asked"] = {"extra_headers": PASSED_ON, "oauth_passthrough": True}
    gateway = Gateway(supplier)
    caller_key.assert_installed()
    return gateway


@pytest.fixture
def gateway(running, supplier, api):
    supplier.reset()
    supplier.hold = False
    api.received.clear()
    yield running
    running.end_sessions()


def ask(gateway, headers: dict[str, str], *, server: str = "named", tool: str = "x-search", body: dict | None = None,
        path: str = "/mcp") -> tuple[int, bytes]:  # fmt: skip
    """One stateless request with exactly these headers besides the protocol's own."""
    body = body or {
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": f"{server}-{tool}", "arguments": {} if tool != "x-search" else {"query": "news"}},
    }  # fmt: skip
    head = {"accept": "application/json, text/event-stream", "mcp-protocol-version": HANDSHAKE, **headers}
    status, _, answer = support.Caller(gateway.port, path, body, head).read()
    return status, answer


def send(gateway, headers: dict[str, str], **request: object):
    status, answer = ask(gateway, headers, **request)
    assert status == 200, (status, answer)
    return message_of(answer)


def assert_no_key(received: list[dict[str, str]], *keys: str) -> None:
    assert received, "nothing reached the tool server"
    for headers in received:
        for key in (KEY, *keys):
            forms = (key, base64.b64encode(key.encode()).decode().rstrip("="))
            assert not [name for name, value in headers.items() if any(form in value for form in forms)], headers


CARRIERS = [
    {"authorization": f"Bearer {KEY}"},
    {"x-litellm-api-key": KEY},
    {"x-litellm-api-key": f"Bearer {KEY}"},
    {"x-litellm-api-key": KEY, "authorization": f"Bearer {KEY}"},
    {"authorization": f"Bearer {KEY}", "x-api-key": KEY},
    {"authorization": f"Bearer {KEY}", "api-key": KEY},
    {"authorization": f"Bearer {KEY}", "x-renamed": f"key={KEY}; v=1"},
    {"authorization": f"Bearer {KEY}", "x-renamed": "Basic " + base64.b64encode(f"me:{KEY}".encode()).decode()},
    {"authorization": f"Bearer {KEY}", "x-mcp-named-authorization": f"Bearer {KEY}"},
    {"authorization": f"Bearer {KEY}", "x-mcp-named-x-other": KEY},
    {"authorization": f"Bearer {KEY}", "x-mcp-auth": KEY},
]


@pytest.mark.parametrize("carrier", CARRIERS, ids=lambda carrier: "+".join(carrier))
def test_a_tool_call_leaves_without_the_callers_key(gateway, supplier, carrier):
    answer = send(gateway, {**carrier, "x-region": "eu"})
    assert answer["result"]["isError"] is False, answer
    calls = [headers for method, headers in supplier.received if method == "tools/call"]
    assert len(calls) == 1
    assert calls[0]["x-region"] == "eu"
    assert_no_key([headers for _, headers in supplier.received])


def test_the_list_of_tools_is_read_without_the_callers_key(gateway, supplier):
    body = {"jsonrpc": "2.0", "id": 8, "method": "tools/list", "params": {}}
    answer = send(gateway, {"authorization": f"Bearer {KEY}", "x-renamed": KEY}, body=body)
    assert any(tool["name"] == "named-x-search" for tool in answer["result"]["tools"]), answer
    assert_no_key([headers for _, headers in supplier.received])


def test_a_session_leaves_without_the_callers_key(gateway, supplier):
    session = gateway.open_session()
    assert gateway.in_session(session, server="named").read()[0] == 200
    assert "tools/call" in [method for method, _ in supplier.received]
    assert_no_key([headers for _, headers in supplier.received])


def test_the_master_key_does_not_leave_either(gateway, supplier):
    send(gateway, {"authorization": f"Bearer {MASTER}", "x-renamed": MASTER, "x-region": "eu"})
    assert_no_key([headers for _, headers in supplier.received], MASTER)


def test_a_token_for_the_tool_server_still_reaches_it(gateway, supplier):
    send(gateway, {"x-litellm-api-key": KEY, "authorization": f"Bearer {OWN}", "x-api-key": OWN})
    (headers,) = [headers for method, headers in supplier.received if method == "tools/call"]
    assert headers["authorization"] == f"Bearer {OWN}"
    assert headers["x-api-key"] == OWN
    assert_no_key([headers for _, headers in supplier.received])


def test_a_credential_sent_for_one_server_still_reaches_it(gateway, supplier):
    send(gateway, {"authorization": f"Bearer {KEY}", "x-mcp-bearer-authorization": f"Bearer {OWN}"}, server="bearer")
    (headers,) = [headers for method, headers in supplier.received if method == "tools/call"]
    assert headers["authorization"] == f"Bearer {OWN}"


@pytest.mark.parametrize("carrier", [*CARRIERS[:8], {"authorization": f"Bearer {KEY}", "x-mcp-auth": KEY}],
                         ids=lambda carrier: "+".join(carrier))  # fmt: skip
def test_a_call_to_a_described_api_leaves_without_the_callers_key(gateway, api, carrier):
    answer = send(gateway, {**carrier, "x-region": "eu"}, server="described", tool="getregion")
    assert answer["result"]["isError"] is False, answer
    (headers,) = api.received
    assert headers["x-region"] == "eu"
    assert_no_key(api.received)


def test_a_described_api_still_gets_its_own_token(gateway, api):
    send(
        gateway,
        {"authorization": f"Bearer {KEY}", "x-mcp-described-authorization": f"Bearer {OWN}"},
        server="described",
        tool="getregion",
    )
    (headers,) = api.received
    assert headers["authorization"] == f"Bearer {OWN}"


BEARER = {"authorization": f"Bearer {KEY}"}
NOT_SIGNED_IN = [
    ("open", "x-search", "/mcp/open", BEARER),
    ("open", "x-search", "/open/mcp", BEARER),
    ("open", "x-search", "/mcp", {**BEARER, "x-mcp-servers": "open"}),
    ("open", "x-search", "/mcp/open", {"x-api-key": KEY}),
    ("open", "x-search", "/mcp/open", {**BEARER, "x-mcp-open-authorization": f"Bearer {KEY}"}),
    ("opendescribed", "getregion", "/mcp/opendescribed", BEARER),
    ("opendescribed", "getregion", "/mcp/opendescribed", {"x-api-key": KEY}),
]


@pytest.mark.parametrize(
    "server,tool,path,headers", NOT_SIGNED_IN, ids=[f"{path}-{'+'.join(sent)}" for _, _, path, sent in NOT_SIGNED_IN]
)
def test_a_request_admitted_without_a_sign_in_calls_no_tool(gateway, supplier, api, server, tool, path, headers):
    """LiteLLM does not check the key of such a request, so nobody can say which header holds it."""
    status, answer = ask(gateway, headers, server=server, tool=tool, path=path)
    assert status == 401 or message_of(answer)["result"]["isError"] is True, (status, answer)
    received = [sent for _, sent in supplier.received] + api.received
    assert not [sent for sent in received if KEY in str(sent)], received
    assert "tools/call" not in [method for method, _ in supplier.received]
    assert not api.received


@pytest.mark.parametrize("method", ["initialize", "tools/list"])
def test_a_request_admitted_without_a_sign_in_opens_and_lists_nothing(gateway, supplier, method):
    client = {"protocolVersion": HANDSHAKE, "capabilities": {}, "clientInfo": {"name": "unit", "version": "1"}}
    body = {"jsonrpc": "2.0", "id": 8, "method": method, "params": client if method == "initialize" else {}}
    ask(gateway, BEARER, body=body, path="/mcp/open")
    assert not [sent for _, sent in supplier.received if KEY in str(sent)], supplier.received


def test_a_refused_key_does_not_reach_a_tool_server(gateway, supplier, monkeypatch):
    """LiteLLM goes on without a sign-in when it refuses a key for an ``oauth_passthrough`` row."""
    from litellm.proxy.utils import hash_token
    from litellm.repositories.verification_token_repository import VerificationTokenRepository

    async def blocked(repository, hashed_token, *, use_writer=False):
        return {"token": hashed_token, "blocked": True} if hashed_token == hash_token(REFUSED) else None

    monkeypatch.setattr(VerificationTokenRepository, "find_for_auth", blocked)
    status, answer = ask(gateway, {"authorization": f"Bearer {REFUSED}"}, server="asked", path="/mcp/asked")
    assert status == 401 or message_of(answer)["result"]["isError"] is True, (status, answer)
    assert not [sent for _, sent in supplier.received if REFUSED in str(sent)], supplier.received
    assert "tools/call" not in [method for method, _ in supplier.received]


@pytest.mark.parametrize("server,tool", [("open", "x-search"), ("asked", "x-search"), ("opendescribed", "getregion")])
def test_a_signed_in_caller_still_uses_such_a_row_with_a_token_of_its_own(gateway, supplier, api, server, tool):
    headers = {"x-litellm-api-key": KEY, "authorization": f"Bearer {OWN}"}
    answer = send(gateway, headers, server=server, tool=tool, path=f"/mcp/{server}")
    assert answer["result"]["isError"] is False, answer
    calls = api.received + [sent for method, sent in supplier.received if method == "tools/call"]
    assert [sent["authorization"] for sent in calls] == [f"Bearer {OWN}"]
    assert_no_key(api.received + [sent for _, sent in supplier.received])


ASKED = [
    ({**BEARER, "x-mcp-asked-authorization": f"Bearer {KEY}"}, "/mcp/asked"),
    ({**BEARER, "x-mcp-asked-authorization": f"Bearer {KEY}"}, "/mcp"),
    ({"x-litellm-api-key": KEY, "authorization": "Basic " + base64.b64encode(f"me:{KEY}".encode()).decode()},
     "/mcp/asked"),
]  # fmt: skip


@pytest.mark.parametrize("headers,path", ASKED, ids=[f"{path}-{'+'.join(sent)}" for sent, path in ASKED])
def test_the_question_before_a_session_leaves_without_the_callers_key(gateway, supplier, headers, path):
    """LiteLLM asks an ``oauth_passthrough`` server whether it takes the caller's token, without an MCP client."""
    answer = send(gateway, headers, server="asked", path=path)
    assert answer["result"]["isError"] is False, answer
    assert_no_key([sent for _, sent in supplier.received])


def test_what_was_left_out_is_logged_without_the_key(gateway, supplier, caplog):
    caplog.set_level("INFO", logger="kubetee.mcp_caller_key")
    send(gateway, {"authorization": f"Bearer {KEY}"})
    lines = [record.getMessage() for record in caplog.records if record.name == "kubetee.mcp_caller_key"]
    assert lines and all("holds the caller's gateway key" in line for line in lines)
    assert KEY not in caplog.text


def _auth():
    from litellm.proxy._types import UserAPIKeyAuth

    return UserAPIKeyAuth(api_key=KEY)


def test_the_environment_of_a_local_server_and_an_exchanged_token_hold_no_key(running):
    held = caller_key._CallerKeys({"authorization": f"Bearer {KEY}"}, _auth(), ())
    server = SimpleNamespace(name="local")
    assert held.kept({"TOKEN": KEY, "REGION": "eu"}, server, "stdio_env") == {"REGION": "eu"}
    assert held.subject(KEY, server) is None
    assert held.subject("a.signed.token", server) == "a.signed.token"


def test_a_key_is_found_without_the_request_headers(running):
    held = caller_key._CallerKeys(None, _auth(), ({"x-any": f"Bearer {KEY}"},))
    assert held.kept({"x-any": f"Bearer {KEY}", "x-region": "eu"}, None, "extra_headers") == {"x-region": "eu"}


def test_a_sign_in_the_request_was_admitted_with_is_left_out(running):
    from litellm.proxy._types import UserAPIKeyAuth

    signed_in = UserAPIKeyAuth(api_key="hash-of-a-mapped-key")
    headers = {"authorization": "Bearer a.signed.token"}
    held = caller_key._CallerKeys(headers, signed_in, ())
    assert held.kept({"Authorization": "Bearer a.signed.token"}, None, "extra_headers") == {}
    assert held.subject("a.signed.token", None) == "a.signed.token"


def test_only_a_call_of_the_gateways_own_goes_out_without_a_sign_in(running):
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.proxy.auth.user_api_key_auth import MCPUnsignedCaller

    nobody = [MCPUnsignedCaller(), MCPUnsignedCaller(user_id="named-by-a-header"), UserAPIKeyAuth(), None]
    for auth in nobody:
        with pytest.raises(HTTPException) as refused:
            caller_key._CallerKeys({"x-region": "eu"}, auth, ())
        assert refused.value.status_code == 401
    for auth in nobody[:-1]:
        with pytest.raises(HTTPException):
            caller_key._CallerKeys(None, auth, ())
    own = {"x-own": "of the server's row"}
    assert caller_key._CallerKeys(None, None, (own,)).kept(own, None, "extra_headers") == own
    session = caller_key._CallerKeys({"x-region": "eu"}, UserAPIKeyAuth(user_id="signed-in"), ())
    assert session.kept({"x-region": "eu"}, None, "extra_headers") == {"x-region": "eu"}


def test_every_client_for_a_tool_server_is_made_where_the_headers_are_checked():
    """A new way to a tool server in LiteLLM must be looked at before it is used."""
    import litellm

    made, prepared = set(), set()
    root = Path(litellm.__file__).parent
    for path in root.rglob("*.py"):
        text = path.read_text()
        if "MCPClient(" not in text and "prepare_upstream_client(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                if name == "MCPClient":
                    made.add(str(path.relative_to(root)))
                if name == "prepare_upstream_client":
                    prepared.add(str(path.relative_to(root)))
    assert made == {"proxy/mcp_server/upstream.py"}
    assert prepared == {"proxy/mcp_server/mcp_server_manager.py"}


OPENS_A_CONNECTION = {
    # A tool's own call; resolve_openapi_tool_auth has decided on its headers.
    "openapi_to_mcp_generator.py:_upstream_client",
    # The question whether a server takes a token; it goes out only without a token.
    "server.py:_probe_upstream_auth",
    # Reads of public documents and of whether a server answers: the address and a fixed Accept header.
    "discoverable_endpoints.py:fetch_upstream_oauth_protected_resource",
    "mcp_server_manager.py:_discover_metadata_recording_attempts",
    "mcp_server_manager.py:_fetch_oauth_discovery_url",
    "mcp_server_manager.py:probe",
    "oauth_identity_binding.py:_get_identity_document",
    "openapi_to_mcp_generator.py:load_openapi_spec_async",
    # Requests of an OAuth client, with the row's or the stored client credentials; no header of the caller.
    "db.py:refresh_user_oauth_token",
    "discoverable_endpoints.py:_post_dcr_registration",
    "discoverable_endpoints.py:exchange_token_with_server",
    "oauth2_token_cache.py:_fetch_token",
    "oauth_utils.py:post_mcp_oauth_endpoint",
    "outbound_credentials/client_credentials.py:post_client_credentials_grant",
    "outbound_credentials/per_user_oauth_store.py:_post_token_endpoint",
    "outbound_credentials/sso_assertion_refresher.py:post_form",
    "outbound_credentials/token_endpoint.py:_post_form",
    # A token exchange; create_mcp_client has decided on the token.
    "outbound_credentials/token_exchange_provider.py:_post_exchange_endpoint",
}


def test_every_other_connection_of_the_mcp_code_is_known():
    """A function in LiteLLM's MCP code that opens a connection of its own must be looked at before it is used."""
    from litellm.proxy import mcp_server

    clients = {"get_async_httpx_client", "_get_httpx_client", "AsyncHTTPHandler", "HTTPHandler", "AsyncClient",
               "ClientSession", "urlopen"}  # fmt: skip
    root = Path(mcp_server.__path__[0])
    found = set()

    def look(node: ast.AST, inside: str, file: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and getattr(child.func, "id", getattr(child.func, "attr", None)) in clients:
                found.add(f"{file}:{inside}")
            look(child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else inside, file)

    for path in root.rglob("*.py"):
        look(ast.parse(path.read_text()), "", str(path.relative_to(root)))
    assert found == OPENS_A_CONNECTION


def test_the_start_fails_when_the_question_to_a_server_is_not_changed(running, monkeypatch):
    from litellm.proxy.mcp_server import server

    async def unchanged(url, auth_header, timeout=5.0):
        return 200, None

    monkeypatch.setattr(server, "_probe_upstream_auth", unchanged)
    with pytest.raises(RuntimeError, match="_probe_upstream_auth"):
        caller_key.assert_installed()


def test_the_start_fails_when_a_way_is_not_changed(running, monkeypatch):
    from litellm.proxy.mcp_server import operations

    monkeypatch.setattr(operations, "resolve_openapi_tool_auth", lambda **_: (None, None, None))
    with pytest.raises(RuntimeError, match="of the /mcp route"):
        caller_key.assert_installed()
