# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Skills Hub downloads need a LiteLLM key or btauth/1; the Hub list stays public."""

import importlib
import json
import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace

import bittensor as bt
import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware import Middleware

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_gamma_hotkey_bindings as hotkey_bindings
import kubetee_skill_download_gate as gate
from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

from litellm.proxy._types import ProxyException

ARCHIVE = "/claude-code/plugins/kubetee-model-discovery/archive/" + "a" * 64 + ".zip"
DOWNLOADS = (
    ARCHIVE,
    "/skill-hub/skills/kubetee-model-discovery/archive",
    "/skill-hub/skills/kubetee-model-discovery/content",
    "/v1/skills/litellm_skill_123/archive",
)
LISTS = ("/public/skill_hub", "/claude-code/marketplace.json")
HOTKEY = "verified-hotkey"
RECEIVER = "configured-receiver"
SECRET = "sk-synthetic-derived-btauth-key"


@pytest.fixture(autouse=True)
def _no_stale_import_hooks():
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before


def _routes_app() -> tuple[FastAPI, list[str]]:
    """Stand-ins for the native list and download routes; they record what reached them."""
    app = FastAPI()
    reached: list[str] = []

    async def record(request: Request):
        reached.append(request.url.path)
        return JSONResponse({"reached": request.url.path, "authorization": request.headers.get("authorization")})

    for path in (
        "/claude-code/plugins/{name}/archive/{digest}.zip",
        "/skill-hub/skills/{name}/archive",
        "/skill-hub/skills/{name}/content",
        "/skill-hub/skills/{name}/versions",
        "/v1/skills/{skill_id}/archive",
        "/v1/models",
        *LISTS,
    ):
        app.add_api_route(path, record, methods=["GET"])
    return app, reached


def _native_presence(request) -> bool:
    return "authorization" in request.headers or "x-litellm-api-key" in request.headers


async def _accept(request) -> object:
    return SimpleNamespace(user_id="caller")


def _gated(verify=_accept, has_credential=_native_presence) -> tuple[FastAPI, list[str]]:
    app, reached = _routes_app()
    app.user_middleware.append(
        Middleware(gate.SkillDownloadGate, has_credential=has_credential, verify_credential=verify)
    )
    return app, reached


async def _get(app, path, headers=None, method="GET"):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://llm.kubetee.ai") as client:
        return await client.request(method, path, headers=headers or {})


@pytest.mark.parametrize("path", DOWNLOADS)
async def test_anonymous_download_is_refused_before_the_route(path):
    app, reached = _gated()

    response = await _get(app, path)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.headers["cache-control"] == "no-store"
    error = response.json()["error"]
    assert error["type"] == "auth_error"
    assert error["code"] == "401"
    assert error["message"].startswith("Authentication Error, ")
    assert "btauth/1" in error["message"] and "/public/skill_hub" in error["message"]
    assert reached == []


async def test_anonymous_head_download_is_refused_too():
    app, reached = _gated()

    response = await _get(app, ARCHIVE, method="HEAD")

    assert response.status_code == 401
    assert reached == []


@pytest.mark.parametrize("path", LISTS + ("/skill-hub/skills/x/versions", "/v1/models"))
async def test_list_and_other_routes_stay_untouched(path):
    calls = []

    async def verify(request):
        calls.append(request)

    app, reached = _gated(verify=verify)

    response = await _get(app, path)

    assert response.status_code == 200
    assert reached == [path]
    assert calls == []


@pytest.mark.parametrize("path", DOWNLOADS)
async def test_a_verified_credential_reaches_the_route_unchanged(path):
    seen = []

    async def verify(request):
        seen.append(request.headers.get("authorization"))
        return SimpleNamespace(user_id="caller")

    app, _ = _gated(verify=verify)

    response = await _get(app, path, {"authorization": "Bearer sk-good"})

    assert response.status_code == 200
    assert response.json() == {"reached": path, "authorization": "Bearer sk-good"}
    assert seen == ["Bearer sk-good"]


async def test_native_key_refusal_is_sent_as_litellm_renders_it():
    async def verify(request):
        raise ProxyException(
            message="Authentication Error, Invalid API key provided.",
            type="token_not_found_in_db",
            param="key",
            code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )

    app, reached = _gated(verify=verify)

    response = await _get(app, "/v1/skills/litellm_skill_123/archive", {"authorization": "Bearer sk-junk"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "error": {
            "message": "Authentication Error, Invalid API key provided.",
            "type": "token_not_found_in_db",
            "param": "key",
            "code": "401",
        }
    }
    assert reached == []


async def test_native_http_refusal_keeps_its_status():
    async def verify(request):
        raise HTTPException(403, "Virtual key is not allowed to call this route.")

    app, reached = _gated(verify=verify)

    response = await _get(app, ARCHIVE, {"x-litellm-api-key": "sk-routes"})

    assert response.status_code == 403
    assert response.json() == {"detail": "Virtual key is not allowed to call this route."}
    assert reached == []


@pytest.mark.parametrize("stage", ["presence", "verify"])
async def test_an_unexpected_failure_refuses_with_503(stage):
    def broken_presence(request):
        raise RuntimeError("settings unreadable")

    async def broken_verify(request):
        raise RuntimeError("db gone")

    app, reached = _gated(has_credential=broken_presence) if stage == "presence" else _gated(verify=broken_verify)

    response = await _get(app, ARCHIVE, {"authorization": "Bearer sk-x"})

    assert response.status_code == 503
    assert response.json()["error"]["type"] == "auth_unavailable"
    assert reached == []


async def test_verification_does_not_consume_the_request_body():
    bodies = []

    async def verify(request):
        bodies.append(await request.body())

    app = FastAPI()

    @app.post("/skill-hub/skills/{name}/archive")
    async def echo(request: Request):
        return JSONResponse({"body": (await request.body()).decode()})

    app.user_middleware.append(
        Middleware(gate.SkillDownloadGate, has_credential=_native_presence, verify_credential=verify)
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://llm.kubetee.ai") as client:
        response = await client.post(
            "/skill-hub/skills/x/archive", content=b"payload", headers={"authorization": "Bearer k"}
        )

    assert response.json() == {"body": "payload"}
    assert bodies == [b""]


async def test_preflight_and_root_path_mounts():
    app, reached = _gated()

    preflight = await _get(app, ARCHIVE, method="OPTIONS")
    assert preflight.status_code == 405  # the route's own answer, not the gate's

    transport = httpx.ASGITransport(app=app, root_path="/gateway")
    async with httpx.AsyncClient(transport=transport, base_url="https://llm.kubetee.ai") as client:
        response = await client.get("/gateway" + ARCHIVE)
    assert response.status_code == 401
    assert reached == []


@pytest.mark.parametrize(
    ("path", "gated"),
    [
        (ARCHIVE, True),
        ("/claude-code/plugins/x/archive/anything", True),
        ("/skill-hub/skills/x/archive", True),
        ("/skill-hub/skills/x/content", True),
        ("/v1/skills/x/archive", True),
        ("/claude-code/plugins/x/archive", False),
        ("/claude-code/plugins/x/downloads", False),
        ("/skill-hub/skills/x", False),
        ("/skill-hub/skills/x/versions/v/archive", False),
        ("/skill-hub/skills", False),
        ("/v1/skills/x", False),
        ("/public/skill_hub", False),
        ("/claude-code/marketplace.json", False),
        ("/.well-known/agent-skills/index.json", False),
    ],
)
def test_download_route_table(path, gated):
    assert gate.is_download_route(path) is gated


def _general_settings(monkeypatch, settings):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings_view", lambda: settings, raising=False)


@pytest.mark.parametrize(
    ("headers", "settings", "present"),
    [
        ({}, {}, False),
        ({"authorization": "Bearer sk"}, {}, True),
        ({"x-litellm-api-key": "sk"}, {}, True),
        # Not read by the download handlers: must not count as a credential, or the handler serves it anonymously.
        ({"x-goog-api-key": "sk"}, {}, False),
        ({"api-key": "sk"}, {}, False),
        ({"x-bittensor-signature": "00"}, {}, False),
        ({"x-kubetee-key": "sk"}, {"litellm_key_header_name": "x-kubetee-key"}, True),
    ],
)
def test_native_presence_reads_exactly_the_handlers_headers(monkeypatch, headers, settings, present):
    from starlette.requests import Request as StarletteRequest

    _general_settings(monkeypatch, settings)
    scope = {
        "type": "http",
        "method": "GET",
        "path": ARCHIVE,
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }

    assert gate.native_has_credential(StarletteRequest(scope)) is present


# btauth/1: the Gamma middleware verifies the signature and injects the derived key, outside the gate.


async def _verify_identity(method, target, headers, body):
    return HOTKEY


def _signed_headers():
    return {
        "x-bittensor-version": str(bt.http_auth.VERSION),
        "x-bittensor-hotkey": HOTKEY,
        "x-bittensor-nonce": "1",
        "x-bittensor-signature": "00",
        "x-bittensor-receiver": RECEIVER,
    }


def _gamma_then_gate(verify) -> tuple[FastAPI, list[str]]:
    app, reached = _routes_app()
    app.add_middleware(
        GammaHotkeyMiddleware,
        verify_identity=_verify_identity,
        key_for_hotkey=lambda hotkey: SECRET,
        receiver_hotkey=RECEIVER,
        netuid=90,
        reconciler_url="https://gamma-reconciler.gamma.svc:8443",
        reconciler_client=lambda: httpx.AsyncClient(),
        public_base_url="https://llm.kubetee.ai",
        native_credential_headers=lambda: frozenset({"x-litellm-api-key"}),
        openapi_source=dict,
    )
    gate.install(app, has_credential=_native_presence, verify_credential=verify)
    return app, reached


async def test_btauth_download_reaches_the_route_with_the_derived_key():
    seen = []

    async def verify(request):
        seen.append(request.headers.get("authorization"))

    app, reached = _gamma_then_gate(verify)

    response = await _get(app, ARCHIVE, _signed_headers())

    assert response.status_code == 200
    assert response.json()["authorization"] == f"Bearer {SECRET}"
    assert seen == [f"Bearer {SECRET}"]
    assert reached == [ARCHIVE]


async def test_btauth_for_a_hotkey_that_never_paid_is_402_insufficient_balance():
    async def verify(request):
        raise ProxyException(
            message="Authentication Error, Invalid API key provided.",
            type="token_not_found_in_db",
            param="key",
            code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )

    app, reached = _gamma_then_gate(verify)

    response = await _get(app, "/skill-hub/skills/x/content", _signed_headers())

    assert response.status_code == 402
    assert response.json() == {"error": "insufficient_balance"}
    assert "www-authenticate" not in response.headers
    assert reached == []


async def test_btauth_headers_alone_do_not_open_a_download_without_the_gamma_middleware():
    app, reached = _gated()

    response = await _get(app, ARCHIVE, _signed_headers())

    assert response.status_code == 401
    assert reached == []


# Installation


def _gamma_like(app: FastAPI) -> None:
    app.add_middleware(GammaHotkeyMiddleware)  # recorded only; never built in these tests


def test_install_puts_the_gate_innermost_whatever_the_order(monkeypatch):
    early = FastAPI()
    gate.install(early)
    _gamma_like(early)
    late = FastAPI()
    _gamma_like(late)
    gate.install(late)

    for app in (early, late):
        classes = [middleware.cls for middleware in app.user_middleware]
        assert classes == [GammaHotkeyMiddleware, gate.SkillDownloadGate]
        gate.assert_installed(app)


def test_install_is_idempotent_and_binds_the_native_checks():
    app = FastAPI()

    gate.install(app)
    gate.install(app)

    gates = [m for m in app.user_middleware if m.cls is gate.SkillDownloadGate]
    assert len(gates) == 1
    assert gates[0].kwargs == {
        "has_credential": gate.native_has_credential,
        "verify_credential": gate.native_verify_credential,
    }


def test_assert_installed_refuses_a_missing_or_outer_gate():
    with pytest.raises(RuntimeError, match="not installed"):
        gate.assert_installed(FastAPI())

    app = FastAPI()
    gate.install(app)
    app.user_middleware.append(Middleware(GammaHotkeyMiddleware))
    with pytest.raises(RuntimeError, match="inside"):
        gate.assert_installed(app)


def test_install_after_start_fails():
    app = FastAPI()
    app.middleware_stack = app.build_middleware_stack()

    with pytest.raises(RuntimeError, match="started"):
        gate.install(app)


def _write_fake_proxy_module(tmp_path, monkeypatch) -> str:
    name = f"gate_fake_proxy_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def test_install_on_import_attaches_right_after_the_proxy_module_is_imported(monkeypatch, tmp_path):
    name = _write_fake_proxy_module(tmp_path, monkeypatch)

    gate.install_on_import(name)
    gate.install_on_import(name)

    assert sum(isinstance(finder, gate._InstallAfterImport) for finder in sys.meta_path) == 1
    module = importlib.import_module(name)
    gate.assert_installed(module.app)
    assert not any(isinstance(finder, gate._InstallAfterImport) for finder in sys.meta_path)


def test_install_on_import_composes_with_the_gamma_import_hook(monkeypatch, tmp_path):
    """Both overlays hook the same module: neither may shadow the other, and the gate ends up inside."""
    name = _write_fake_proxy_module(tmp_path, monkeypatch)
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", "unused:build")
    gamma_installs = []

    def fake_gamma_install(app):
        gamma_installs.append(app)
        _gamma_like(app)
        return True

    monkeypatch.setattr(hotkey_bindings, "install", fake_gamma_install)

    # sitecustomize's order: btauth/1 first, then the gate.
    hotkey_bindings.install_on_import(name)
    gate.install_on_import(name)
    module = importlib.import_module(name)

    assert gamma_installs == [module.app]
    assert [m.cls for m in module.app.user_middleware] == [GammaHotkeyMiddleware, gate.SkillDownloadGate]
    gate.assert_installed(module.app)
    assert not any(
        isinstance(f, (gate._InstallAfterImport, hotkey_bindings._InstallAfterImport)) for f in sys.meta_path
    )


def test_install_on_import_on_an_already_imported_proxy_installs_now(monkeypatch):
    name = f"gate_loaded_proxy_{uuid.uuid4().hex}"
    module = ModuleType(name)
    module.app = FastAPI()
    monkeypatch.setitem(sys.modules, name, module)

    gate.install_on_import(name)

    gate.assert_installed(module.app)
    assert not any(isinstance(finder, gate._InstallAfterImport) for finder in sys.meta_path)


def test_install_failure_makes_the_proxy_import_fail(monkeypatch, tmp_path):
    name = f"gate_started_proxy_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\napp.middleware_stack = app.build_middleware_stack()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    gate.install_on_import(name)

    with pytest.raises(RuntimeError, match="started"):
        importlib.import_module(name)
    assert name not in sys.modules


def test_sitecustomize_installs_the_gate_after_btauth(monkeypatch):
    calls = []
    for module_name in ("kubetee_code_guard", "kubetee_metrics_auth"):
        stub = ModuleType(module_name)
        stub.install_on_import = lambda: None
        monkeypatch.setitem(sys.modules, module_name, stub)
    monkeypatch.setitem(sys.modules, "kubetee_firecrawl_self_hosted", ModuleType("kubetee_firecrawl_self_hosted"))
    gamma_stub = ModuleType("kubetee_gamma_hotkey_bindings")
    gamma_stub.install_on_import = lambda: calls.append("btauth")
    gate_stub = ModuleType("kubetee_skill_download_gate")
    gate_stub.install_on_import = lambda: calls.append("gate")
    monkeypatch.setitem(sys.modules, "kubetee_gamma_hotkey_bindings", gamma_stub)
    monkeypatch.setitem(sys.modules, "kubetee_skill_download_gate", gate_stub)
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", "unused:build")
    import runpy

    runpy.run_path(str(OVERLAY / "sitecustomize.py"))
    assert calls == ["btauth", "gate"]

    calls.clear()
    monkeypatch.delenv("KUBETEE_GAMMA_AUTH_FACTORY")
    runpy.run_path(str(OVERLAY / "sitecustomize.py"))
    assert calls == ["gate"]


_REAL_PROXY_PROBE = textwrap.dedent("""
    import asyncio, json
    import httpx
    import litellm.proxy.proxy_server as proxy_server
    from kubetee_gamma_hotkey_bindings import assert_installed as assert_hotkey_auth
    from kubetee_skill_download_gate import SkillDownloadGate, assert_installed as assert_download_gate

    assert_hotkey_auth(proxy_server.app)
    assert_download_gate(proxy_server.app)
    classes = [m.cls.__name__ for m in proxy_server.app.user_middleware]

    async def fetch():
        # The proxy never started (no lifespan, no master key, no database): a credential passes the
        # gate and the route then fails on the missing database, which the probe records as a 500.
        transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="https://llm.kubetee.ai") as client:
            out = {}
            for path in (
                "/claude-code/plugins/x/archive/" + "0" * 64 + ".zip",
                "/skill-hub/skills/x/archive",
                "/skill-hub/skills/x/content",
                "/v1/skills/x/archive",
            ):
                response = await client.get(path)
                out[path] = [response.status_code, response.headers.get("www-authenticate"), response.json()]
            response = await client.get("/claude-code/plugins/x/archive/" + "0" * 64 + ".zip", headers={"authorization": "Bearer sk-junk"})
            out["junk"] = [response.status_code, response.text]
        return out

    print("GATE " + json.dumps({"classes": classes, "responses": asyncio.run(fetch())}))
    """)
_FACTORY_MODULE = textwrap.dedent("""
    import httpx

    async def _verify(method, target, headers, body):
        raise RuntimeError("not used")

    def build():
        return {
            "verify_identity": _verify,
            "key_for_hotkey": lambda hotkey: "sk-unused",
            "receiver_hotkey": "5EKtGWqskt8qBqdAZ78pSWRCYRuYmDc5XbwJPDqH1EpiSTEE",
            "netuid": 90,
            "reconciler_url": "https://reconciler.gamma.svc:8443",
            "reconciler_client": lambda: httpx.AsyncClient(),
            "public_base_url": "https://llm.kubetee.ai",
        }
    """)


def test_real_litellm_proxy_import_gates_downloads_inside_btauth(tmp_path):
    """sitecustomize + the real proxy_server, in a fresh interpreter, with btauth/1 configured."""
    (tmp_path / "gate_real_proxy_factory.py").write_text(_FACTORY_MODULE)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(OVERLAY), env.get("PYTHONPATH", "")])
    env["KUBETEE_GAMMA_AUTH_FACTORY"] = "gate_real_proxy_factory:build"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    result = subprocess.run(
        [sys.executable, "-c", _REAL_PROXY_PROBE],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )

    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("GATE "))
    report = json.loads(line.removeprefix("GATE "))
    classes = report["classes"]
    assert classes.index("GammaHotkeyMiddleware") < classes.index("SkillDownloadGate") == len(classes) - 1
    responses = report["responses"]
    junk = responses.pop("junk")
    for path, (status, challenge, body) in responses.items():
        assert status == 401, (path, body)
        assert challenge == "Bearer"
        assert body["error"]["type"] == "auth_error" and "btauth/1" in body["error"]["message"], body
    # A credential is not refused by the gate: the request reaches native code (here it fails there).
    assert junk[0] != 401 and "btauth/1" not in junk[1], junk
