# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
import asyncio
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace

import bittensor as bt
import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_gamma_hotkey_bindings as hotkey_bindings
from kubetee_gamma_hotkey_auth import GammaHotkeyMiddleware

HOTKEY = "verified-hotkey"
RECEIVER = "configured-receiver"
SECRET = "sk-synthetic-native-virtual-key"


@pytest.fixture(autouse=True)
def _no_stale_import_hooks():
    before = list(sys.meta_path)
    yield
    sys.meta_path[:] = before


def test_missing_factory_leaves_the_app_untouched(monkeypatch):
    monkeypatch.delenv("KUBETEE_GAMMA_AUTH_FACTORY", raising=False)
    app = FastAPI()
    middleware_before = list(app.user_middleware)
    state_before = app.state.__dict__.copy()

    def unexpected_import(name, package=None):
        raise AssertionError("disabled installation must not import a provider")

    monkeypatch.setattr(hotkey_bindings.importlib, "import_module", unexpected_import)

    assert hotkey_bindings.install(app) is False
    assert app.user_middleware == middleware_before
    assert app.state.__dict__ == state_before


def _signed_headers():
    return {
        "x-bittensor-version": str(bt.http_auth.VERSION),
        "x-bittensor-hotkey": HOTKEY,
        "x-bittensor-nonce": "1",
        "x-bittensor-signature": "00",
        "x-bittensor-receiver": RECEIVER,
    }


def _fake_native_header_modules(monkeypatch, settings=None, credential_headers=None):
    packages = tuple(
        ModuleType(name)
        for name in (
            "litellm",
            "litellm.proxy",
            "litellm.types",
            "litellm.types.proxy",
            "litellm.types.proxy.auth",
        )
    )
    for package in packages:
        package.__path__ = []
        monkeypatch.setitem(sys.modules, package.__name__, package)
    special_headers = ModuleType("litellm.types.proxy.auth.special_headers")

    class SpecialHeaders:
        @classmethod
        def litellm_credential_header_names(cls):
            return frozenset(credential_headers or {"x-litellm-api-key"})

    special_headers.SpecialHeaders = SpecialHeaders
    proxy_server = ModuleType("litellm.proxy.proxy_server")
    proxy_server.general_settings = {} if settings is None else settings
    packages[1].proxy_server = proxy_server
    monkeypatch.setitem(sys.modules, special_headers.__name__, special_headers)
    monkeypatch.setitem(sys.modules, proxy_server.__name__, proxy_server)
    return proxy_server


def _configure_factory(monkeypatch, result, calls):
    provider = ModuleType("gamma_binding_test_provider")

    def build_bindings(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    provider.build_bindings = build_bindings
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", f"{provider.__name__}:build_bindings")


def _valid_provider_bindings(verify_identity=None, forwarded=None):
    async def unexpected_verify(*args):
        raise AssertionError("unexpected Gamma verification")

    def reconciler_client():
        def handler(request):
            if forwarded is not None:
                forwarded.append(request)
            return httpx.Response(200, json={"keys": []})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return {
        "verify_identity": verify_identity or unexpected_verify,
        "key_for_hotkey": lambda hotkey: SECRET,
        "receiver_hotkey": RECEIVER,
        "netuid": 90,
        "reconciler_url": "https://reconciler.gamma.svc:8443/",
        "reconciler_client": reconciler_client,
        "public_base_url": "https://llm.kubetee.ai/",
    }


def _request(app, method, target, headers, content=b""):
    async def send_request():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="https://gateway.test") as client:
            return await client.request(method, target, content=content, headers=headers)

    return asyncio.run(send_request())


def _chat_app():
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def native_chat(request: Request):
        return JSONResponse(
            {
                "authorization": request.headers.get("authorization"),
                "custom_key": request.headers.get("x-custom-native-key"),
                "litellm_user_api_key": request.headers.get("litellm_user_api_key"),
                "registry_key": request.headers.get("x-registry-native"),
                "x_mcp_servers": request.headers.get("x-mcp-servers"),
                "body": (await request.body()).decode(),
                "bt_hotkey": request.headers.get("x-bittensor-hotkey"),
            }
        )

    return app


def test_configured_factory_installs_exact_bindings_for_a_real_signed_request(monkeypatch):
    app = _chat_app()
    verifications = []
    factory_calls = []
    forwarded = []

    async def verify_identity(method, target, headers, body):
        verifications.append((method, target, headers["x-bittensor-hotkey"], body))
        return HOTKEY

    _configure_factory(monkeypatch, _valid_provider_bindings(verify_identity, forwarded), factory_calls)
    _fake_native_header_modules(monkeypatch)

    assert hotkey_bindings.install(app) is True
    assert app.state.kubetee_gamma_hotkey_auth_installed is True
    response = _request(
        app,
        "POST",
        "/v1/chat/completions?trace=1",
        {**_signed_headers(), "x-mcp-servers": "configured-mcp-server", "authorization": "Bearer sk-caller"},
        b'{"model":"native-model"}',
    )
    listed = _request(app, "GET", "/key/list", _signed_headers())
    services = _request(app, "GET", "/gamma/services.json", {})

    assert response.status_code == 200, response.text
    assert response.json() == {
        "authorization": f"Bearer {SECRET}",
        "custom_key": None,
        "litellm_user_api_key": None,
        "registry_key": None,
        "x_mcp_servers": "configured-mcp-server",
        "body": '{"model":"native-model"}',
        "bt_hotkey": None,
    }
    assert factory_calls == [((), {})]
    assert verifications == [
        ("POST", "/v1/chat/completions?trace=1", HOTKEY, b'{"model":"native-model"}'),
        ("GET", "/key/list", HOTKEY, b""),
    ]
    assert listed.json() == {"keys": []}
    assert [str(request.url) for request in forwarded] == ["https://reconciler.gamma.svc:8443/v1/key-admin/list"]
    assert services.json()["payments"][0]["balance"] == "https://llm.kubetee.ai/gamma/balance"
    assert services.json()["publishers"] == [{"netuid": 90, "hotkey": RECEIVER}]
    hotkey_bindings.assert_installed(app)


def test_factory_may_return_an_object_with_the_binding_attributes(monkeypatch):
    app = _chat_app()
    _configure_factory(monkeypatch, SimpleNamespace(**_valid_provider_bindings()), [])
    _fake_native_header_modules(monkeypatch)

    assert hotkey_bindings.install(app) is True
    hotkey_bindings.assert_installed(app)


def test_signed_requests_strip_custom_and_registry_native_credentials(monkeypatch):
    async def verify_identity(method, target, headers, body):
        return HOTKEY

    app = _chat_app()
    _configure_factory(monkeypatch, _valid_provider_bindings(verify_identity), [])
    proxy_server = _fake_native_header_modules(
        monkeypatch,
        settings={"litellm_key_header_name": "X-CuStOm-NaTiVe-KeY"},
        credential_headers={"authorization", "x-registry-native"},
    )
    assert hotkey_bindings.install(app) is True

    custom = _request(
        app,
        "POST",
        "/v1/chat/completions",
        {
            **_signed_headers(),
            "X-CUSTOM-NATIVE-KEY": "custom-native",
            "litellm_user_api_key": "internal-native",
            "X-Registry-Native": "registry-native",
        },
        b"{}",
    )
    proxy_server.general_settings = {"litellm_key_header_name": "X-Next-Native"}
    changed = _request(app, "POST", "/v1/chat/completions", {**_signed_headers(), "X-Next-Native": "changed"}, b"{}")

    assert custom.status_code == 200, custom.text
    assert custom.json()["authorization"] == f"Bearer {SECRET}"
    assert custom.json()["custom_key"] is None
    assert custom.json()["litellm_user_api_key"] is None
    assert custom.json()["registry_key"] is None
    assert changed.status_code == 200, changed.text


def test_unsigned_native_credentials_bypass_gamma_without_callbacks(monkeypatch):
    app = _chat_app()
    _configure_factory(monkeypatch, _valid_provider_bindings(), [])
    _fake_native_header_modules(monkeypatch)
    assert hotkey_bindings.install(app) is True

    response = _request(app, "POST", "/v1/chat/completions", {"Authorization": "Bearer sk-agent"}, b"{}")

    assert response.status_code == 200, response.text
    assert response.json()["authorization"] == "Bearer sk-agent"


@pytest.mark.parametrize("configured_name", ["", "bad header", "bad:header", 42])
def test_malformed_custom_native_header_fails_clearly(monkeypatch, configured_name):
    _fake_native_header_modules(monkeypatch, {"litellm_key_header_name": configured_name})

    with pytest.raises(ValueError, match="valid HTTP header name"):
        hotkey_bindings._native_credential_headers()


def test_repeated_install_is_idempotent(monkeypatch):
    app = FastAPI()
    factory_calls = []
    _configure_factory(monkeypatch, _valid_provider_bindings(), factory_calls)
    _fake_native_header_modules(monkeypatch)

    assert hotkey_bindings.install(app) is True
    middleware_count = len(app.user_middleware)
    assert hotkey_bindings.install(app) is True

    assert len(factory_calls) == 1
    assert len(app.user_middleware) == middleware_count


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reconciler_url", "http://127.0.0.1:8080"),
        ("reconciler_url", "http://localhost:8080/"),
        ("public_base_url", "http://[::1]:4000"),
    ],
)
def test_plain_http_is_accepted_only_for_loopback_test_stacks(monkeypatch, field, value):
    app = FastAPI()
    _configure_factory(monkeypatch, {**_valid_provider_bindings(), field: value}, [])
    _fake_native_header_modules(monkeypatch)

    assert hotkey_bindings.install(app) is True


@pytest.mark.parametrize(
    "invalid_case",
    [
        "not_mapping",
        "missing",
        "extra",
        "legacy_lookup_account",
        "legacy_account_scope",
        "legacy_max_body_bytes",
        "provider_native_headers",
        "not_callable",
        "empty_receiver",
        "boolean_netuid",
        "negative_netuid",
        "plain_http_reconciler",
        "reconciler_with_credentials",
        "public_url_with_query",
        "public_url_not_string",
    ],
)
def test_invalid_provider_bindings_fail_before_app_mutation(monkeypatch, invalid_case):
    app = FastAPI()
    middleware_before = list(app.user_middleware)
    bindings = _valid_provider_bindings()
    if invalid_case == "not_mapping":
        bindings = []
    elif invalid_case == "missing":
        del bindings["reconciler_client"]
    elif invalid_case == "extra":
        bindings["allowed_route"] = "/v1/chat/completions"
    elif invalid_case == "legacy_lookup_account":
        bindings["lookup_account"] = lambda hotkey: None
    elif invalid_case == "legacy_account_scope":
        bindings["account_scope"] = object()
    elif invalid_case == "legacy_max_body_bytes":
        bindings["max_body_bytes"] = 4096
    elif invalid_case == "provider_native_headers":
        bindings["native_credential_headers"] = lambda: frozenset()
    elif invalid_case == "not_callable":
        bindings["verify_identity"] = None
    elif invalid_case == "empty_receiver":
        bindings["receiver_hotkey"] = ""
    elif invalid_case == "boolean_netuid":
        bindings["netuid"] = True
    elif invalid_case == "negative_netuid":
        bindings["netuid"] = -1
    elif invalid_case == "plain_http_reconciler":
        bindings["reconciler_url"] = "http://reconciler.gamma.svc:8080"
    elif invalid_case == "reconciler_with_credentials":
        bindings["reconciler_url"] = "https://user:pass@reconciler.gamma.svc"
    elif invalid_case == "public_url_with_query":
        bindings["public_base_url"] = "https://llm.kubetee.ai/?x=1"
    else:
        bindings["public_base_url"] = None
    _configure_factory(monkeypatch, bindings, [])

    with pytest.raises((TypeError, ValueError)):
        hotkey_bindings.install(app)

    assert app.user_middleware == middleware_before
    assert getattr(app.state, "kubetee_gamma_hotkey_auth_installed", False) is False


def test_factory_import_and_construction_failures_propagate(monkeypatch):
    app = FastAPI()
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", "missing_gamma_operator_module:build")
    with pytest.raises(ModuleNotFoundError):
        hotkey_bindings.install(app)

    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", "no-separator")
    with pytest.raises(ValueError, match="module:function"):
        hotkey_bindings.install(app)

    provider = ModuleType("gamma_failing_provider")

    def fail_construction():
        raise RuntimeError("operator verifier construction failed")

    provider.build = fail_construction
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", f"{provider.__name__}:build")
    with pytest.raises(RuntimeError, match="operator verifier construction failed"):
        hotkey_bindings.install(app)

    assert app.user_middleware == []
    assert getattr(app.state, "kubetee_gamma_hotkey_auth_installed", False) is False


def test_assert_installed_is_a_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("KUBETEE_GAMMA_AUTH_FACTORY", raising=False)
    app = FastAPI()
    before = list(app.user_middleware)

    hotkey_bindings.assert_installed(app)

    assert app.user_middleware == before


def test_assert_installed_rejects_enabled_but_unregistered_auth(monkeypatch):
    app = FastAPI()
    monkeypatch.setenv("KUBETEE_GAMMA_AUTH_FACTORY", "operator.provider:build")

    with pytest.raises(RuntimeError, match="btauth/1 is not installed"):
        hotkey_bindings.assert_installed(app)

    app.state.kubetee_gamma_hotkey_auth_installed = True
    with pytest.raises(RuntimeError, match="btauth/1 is not installed"):
        hotkey_bindings.assert_installed(app)


def _write_fake_proxy_module(tmp_path, monkeypatch):
    name = f"gamma_fake_proxy_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def test_assert_installed_rejects_auth_that_cannot_make_an_accounts_key(monkeypatch):
    app = FastAPI()
    _configure_factory(monkeypatch, _valid_provider_bindings(), [])
    _fake_native_header_modules(monkeypatch)
    hotkey_bindings.install(app)
    hotkey_bindings.assert_installed(app)
    (installed,) = [item for item in app.user_middleware if item.cls is GammaHotkeyMiddleware]
    installed.kwargs["make_key"] = None
    with pytest.raises(RuntimeError, match="cannot make an account's key"):
        hotkey_bindings.assert_installed(app)


def test_install_on_import_attaches_right_after_the_proxy_module_is_imported(monkeypatch, tmp_path):
    name = _write_fake_proxy_module(tmp_path, monkeypatch)
    factory_calls = []
    _configure_factory(monkeypatch, _valid_provider_bindings(), factory_calls)
    _fake_native_header_modules(monkeypatch)

    hotkey_bindings.install_on_import(name)
    hotkey_bindings.install_on_import(name)

    assert factory_calls == []
    assert sum(isinstance(finder, hotkey_bindings._InstallAfterImport) for finder in sys.meta_path) == 1
    module = importlib.import_module(name)
    assert len(factory_calls) == 1
    (installed,) = [item for item in module.app.user_middleware if item.cls is GammaHotkeyMiddleware]
    from kubetee_gamma_account_key import make_key

    assert installed.kwargs["make_key"] is make_key
    assert not any(isinstance(finder, hotkey_bindings._InstallAfterImport) for finder in sys.meta_path)
    hotkey_bindings.assert_installed(module.app)


def test_install_on_import_failure_makes_the_proxy_import_fail(monkeypatch, tmp_path):
    name = _write_fake_proxy_module(tmp_path, monkeypatch)
    _configure_factory(monkeypatch, {"verify_identity": None}, [])

    hotkey_bindings.install_on_import(name)

    with pytest.raises(ValueError, match="exactly the supported bindings"):
        importlib.import_module(name)
    assert name not in sys.modules


def test_install_on_import_is_a_noop_without_the_factory(monkeypatch, tmp_path):
    monkeypatch.delenv("KUBETEE_GAMMA_AUTH_FACTORY", raising=False)
    name = _write_fake_proxy_module(tmp_path, monkeypatch)

    hotkey_bindings.install_on_import(name)

    assert not any(isinstance(finder, hotkey_bindings._InstallAfterImport) for finder in sys.meta_path)
    module = importlib.import_module(name)
    assert module.app.user_middleware == []


def test_sitecustomize_attaches_opt_in_auth_to_an_already_imported_proxy(monkeypatch):
    app = FastAPI()
    proxy_server = _fake_native_header_modules(monkeypatch)
    proxy_server.app = app
    monkeypatch.setitem(sys.modules, "kubetee_firecrawl_self_hosted", ModuleType("kubetee_firecrawl_self_hosted"))
    # The fake ``litellm`` above is not LiteLLM: the Chutes image provider registers on the real one only, and
    # the token count module and the one for sent tool calls patch the real proxy only.
    for name in ("kubetee_chutes_image", "kubetee_token_count", "kubetee_mcp_started_calls", "kubetee_redaction"):
        stub = ModuleType(name)
        stub.install_on_import = lambda: None
        monkeypatch.setitem(sys.modules, name, stub)
    factory_calls = []
    _configure_factory(monkeypatch, _valid_provider_bindings(), factory_calls)

    runpy.run_path(str(OVERLAY / "sitecustomize.py"))

    assert len(factory_calls) == 1
    assert app.state.kubetee_gamma_hotkey_auth_installed is True
    hotkey_bindings.assert_installed(app)


def test_sitecustomize_without_the_factory_registers_nothing(monkeypatch):
    monkeypatch.delenv("KUBETEE_GAMMA_AUTH_FACTORY", raising=False)
    monkeypatch.setitem(sys.modules, "kubetee_firecrawl_self_hosted", ModuleType("kubetee_firecrawl_self_hosted"))
    # The custom-code refusal, the metrics identity, the MCP call check, the connection-setting refusal, the video fixes, the privacy
    # invariants, the local token counts, the request size limit, the limit on entries and the client error text install themselves on every start; record that sitecustomize asks,
    # without hooking this process (their own tests cover what they install).
    installs = []
    for name in (
        "kubetee_code_guard",
        "kubetee_metrics_auth",
        "kubetee_mcp_decision_guard",
        "kubetee_mcp_started_calls",
        "kubetee_mcp_caller_key",
        "kubetee_client_tls",
        "kubetee_videos",
        "kubetee_chutes_image",
        "kubetee_privacy",
        "kubetee_token_count",
        "kubetee_request_size",
        "kubetee_request_entries",
        "kubetee_redaction",
        "kubetee_error_text",
        "kubetee_skill_download_gate",
    ):
        stub = ModuleType(name)
        stub.install_on_import = lambda name=name: installs.append(name)
        monkeypatch.setitem(sys.modules, name, stub)
    # The relays on a caller's own subscription and the public price list are the patches sitecustomize registers itself.
    hooked = []
    hooks = ModuleType("kubetee_import_hooks")
    hooks.after_import = lambda module_name, callback: hooked.append(module_name)
    monkeypatch.setitem(sys.modules, "kubetee_import_hooks", hooks)
    before = list(sys.meta_path)

    runpy.run_path(str(OVERLAY / "sitecustomize.py"))

    assert sys.meta_path == before
    assert hooked == [
        "litellm.proxy.pass_through_endpoints.antigravity_subscription",
        "litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints",
        "litellm.proxy.pass_through_endpoints.cursor_cli_passthrough_endpoints",
        "litellm.proxy._lazy_features",
        "litellm.proxy.public_endpoints.public_endpoints",
    ]
    assert installs == [
        "kubetee_code_guard",
        "kubetee_metrics_auth",
        "kubetee_mcp_decision_guard",
        "kubetee_mcp_started_calls",
        "kubetee_mcp_caller_key",
        "kubetee_client_tls",
        "kubetee_videos",
        "kubetee_chutes_image",
        "kubetee_privacy",
        "kubetee_token_count",
        "kubetee_request_size",
        "kubetee_request_entries",
        "kubetee_redaction",
        "kubetee_error_text",
        "kubetee_skill_download_gate",
    ]


_REAL_PROXY_PROBE = textwrap.dedent("""
    import asyncio, json
    import httpx
    import litellm.proxy.proxy_server as proxy_server
    from kubetee_gamma_hotkey_bindings import assert_installed

    assert_installed(proxy_server.app)
    # LiteLLM loads this callback at startup, which mounts /v1/attestation and
    # /kubetee/tls-renewal on the app; the specs must still build afterwards.
    import kubetee_attestation

    async def fetch():
        transport = httpx.ASGITransport(app=proxy_server.app)
        async with httpx.AsyncClient(transport=transport, base_url="https://llm.kubetee.ai") as client:
            services = await client.get("/gamma/services.json")
            spec = await client.get("/gamma/openapi.json")
            native = await client.get("/openapi.json")
            unsigned_balance = await client.get("/gamma/balance?hotkey=x")
        return services, spec, native, unsigned_balance

    paths = {getattr(route, "path", None) for route in proxy_server.app.routes}
    assert {"/v1/attestation", "/kubetee/tls-renewal"} <= paths, sorted(p for p in paths if p and "kubetee" in p)
    from kubetee_gamma_hotkey_auth import PUBLIC_HUBS
    hub_routes = {route.path for route in proxy_server.app.routes if "GET" in (getattr(route, "methods", None) or ())}
    assert set(PUBLIC_HUBS.values()) <= hub_routes, sorted(p for p in hub_routes if p.startswith("/public"))
    services, spec, native, unsigned_balance = asyncio.run(fetch())
    assert services.status_code == 200 and spec.status_code == 200, (services.text, spec.text[:300])
    assert native.status_code == 200, native.text[:300]
    assert "/kubetee/tls-renewal" not in native.json()["paths"]
    assert unsigned_balance.status_code == 401
    print("GAMMA-DOCS " + json.dumps({"services": services.json(), "openapi": spec.json()}))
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


def test_real_litellm_proxy_import_attaches_btauth_and_serves_the_customer_spec(tmp_path):
    """sitecustomize hook + real proxy_server + real app.openapi(), in a fresh interpreter."""
    (tmp_path / "gamma_real_proxy_factory.py").write_text(_FACTORY_MODULE)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(OVERLAY), env.get("PYTHONPATH", "")])
    env["KUBETEE_GAMMA_AUTH_FACTORY"] = "gamma_real_proxy_factory:build"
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
    line = next(line for line in result.stdout.splitlines() if line.startswith("GAMMA-DOCS "))
    documents = json.loads(line.removeprefix("GAMMA-DOCS "))
    spec_helpers = importlib.util.spec_from_file_location(
        "gamma_auth_spec_helpers", Path(__file__).with_name("test_kubetee_gamma_hotkey_auth.py")
    )
    helpers = importlib.util.module_from_spec(spec_helpers)
    spec_helpers.loader.exec_module(helpers)
    helpers.assert_customer_spec(documents["openapi"], "https://llm.kubetee.ai")
    chat = documents["openapi"]["paths"]["/v1/chat/completions"]["post"]["requestBody"]["content"]["application/json"]
    assert {"reasoning_effort", "max_completion_tokens", "model", "messages"} <= set(chat["schema"]["properties"])
    # The decision routes are documented from LiteLLM's own body and answer models.
    systemone = documents["openapi"]["paths"]["/v1/systemone"]["post"]
    systemone_body = systemone["requestBody"]["content"]["application/json"]["schema"]
    assert {"state", "questions", "model"} <= set(systemone_body["required"])
    assert systemone["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/DecisionsResponse")
    decisions_body = documents["openapi"]["paths"]["/v1/decisions"]["post"]["requestBody"]["content"]["application/json"]
    assert {"input", "questions", "model"} <= set(decisions_body["schema"]["required"])
    assert documents["services"]["services"][0] == {
        "type": "openapi",
        "endpoint": "https://llm.kubetee.ai/gamma/openapi.json",
    }
    chat = documents["openapi"]["paths"]["/v1/chat/completions"]["post"]["requestBody"]
    assert chat["content"]["application/json"]["schema"]
