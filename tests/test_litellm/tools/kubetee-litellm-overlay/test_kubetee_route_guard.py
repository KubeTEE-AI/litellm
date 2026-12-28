# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Retired-video backend protection against the current upstream callback contracts."""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, FastAPI, HTTPException

module_path = Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/kubetee_route_guard.py"
spec = importlib.util.spec_from_file_location("kubetee_route_guard", module_path)
assert spec and spec.loader
route_guard = importlib.util.module_from_spec(spec)
sys.modules["kubetee_route_guard"] = route_guard
spec.loader.exec_module(route_guard)


def hook(data: dict | None = None, call_type: str = "avideo_generation") -> None:
    asyncio.run(route_guard.kubetee_route_guard_logger.async_pre_call_hook(None, None, data or {}, call_type))


@pytest.mark.parametrize("call_type", ["avideo_status", "avideo_content"])
def test_unresolvable_video_id_fails_closed_without_backend(call_type: str) -> None:
    with pytest.raises(HTTPException) as error:
        hook({"video_id": "unresolvable-test-id"}, call_type)
    assert error.value.status_code == 404


def test_video_enumeration_is_blocked():
    with pytest.raises(HTTPException) as error:
        hook(call_type="avideo_list")
    assert error.value.status_code == 404


def test_well_formed_video_id_lacks_any_backend_contact():
    from litellm.types.videos.utils import encode_video_id_with_provider

    video_id = encode_video_id_with_provider(
        video_id="test", provider="hosted_vllm",
        model_id="00000000-0000-0000-0000-000000000000",
    )
    assert route_guard._video_id_is_resolvable(video_id)
    hook({"video_id": video_id}, "avideo_status")


def test_non_video_callbacks_are_not_intercepted():
    hook({"model": "test"}, "acompletion")



# --- the relays on a caller's own subscription (Antigravity, Codex, Cursor CLI) ---

_FRESH = """
import json, sys
sys.path.insert(0, sys.argv[1])
{before}
from fastapi.testclient import TestClient
from litellm.proxy import _lazy_features, proxy_server
app = proxy_server.app
RELAYS = ("/antigravity", "/backend-api/codex", "/cursor-cli")
report = {{}}
# Before any request: what the API description says of the features that are not loaded yet.
report["described"] = sorted(p for p in proxy_server.get_openapi_schema()["paths"] if p.startswith(RELAYS))
client = TestClient(app, raise_server_exceptions=False)
# The config is not loaded here, and without a master key LiteLLM asks nobody for one.
key = proxy_server.master_key = "sk-relay-test"
callers = {{
    "no key": {{}},
    "bearer key": {{"Authorization": "Bearer " + key}},
    "own sign-in and key": {{"Authorization": "Bearer own-subscription", "x-litellm-api-key": "Bearer " + key}},
}}
calls = [
    ("GET", "/antigravity/code-assist/status"),
    ("POST", "/antigravity/code-assist/v1internal:streamGenerateContent"),
    ("GET", "/antigravity/code-assist/v1internal/operations/op-1"),
    ("GET", "/backend-api/codex/models"),
    ("POST", "/backend-api/codex/responses"),
    ("POST", "/cursor-cli/agent.v1.AgentService/Run"),
]
def status(method, path, headers):
    body = {{"model": "m", "input": "x", "messages": []}} if method == "POST" else None
    return client.request(method, path, json=body, headers=headers).status_code
report["relays"] = {{
    caller: {{path: status(method, path, headers) for method, path in calls}} for caller, headers in callers.items()
}}
# The admin route that loads a feature by name does not bring a relay back.
for name in ("antigravity_subscription", "codex_passthrough", "cursor_cli_passthrough"):
    client.post("/lazy/warm/" + name, headers=callers["bearer key"])
report["after warm"] = {{path: status(method, path, callers["own sign-in and key"]) for method, path in calls}}
standard = ("/v1/responses", "/responses", "/v1/chat/completions", "/chat/completions")
report["standard"] = {{
    caller: {{path: status("POST", path, callers[caller]) for path in standard}} for caller in ("no key", "bearer key")
}}
report["standard mounted"] = sorted(
    {{
        route.path
        for route in app.routes
        if getattr(route, "path", None) in standard and "POST" in (getattr(route, "methods", None) or ())
    }}
)
# user_api_key_auth imports these from the relay's module: only its routes go.
from litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints import (
    native_chatgpt_model, native_turn_serves_through_litellm, routes_to_litellm,
)
import kubetee_route_guard
try:
    kubetee_route_guard.assert_installed(app)
except RuntimeError as error:
    report["check"] = str(error)
else:
    report["check"] = "asserted"
print("REPORT " + json.dumps(report))
"""


@functools.cache
def _fresh_proxy(before: str, script: str = _FRESH) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", script.format(before=before), str(module_path.parent)],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("REPORT "))
    return json.loads(line.removeprefix("REPORT "))


def test_the_relays_answer_404_with_and_without_a_key():
    """In the image's import order each lazily mounted relay answers 404 on each of its paths, and the check passes."""
    report = _fresh_proxy("import sitecustomize")
    assert set(report["relays"]) == {"no key", "bearer key", "own sign-in and key"}
    for caller, statuses in report["relays"].items():
        assert set(statuses.values()) == {404}, (caller, statuses)
    assert set(report["after warm"].values()) == {404}, report["after warm"]
    assert report["check"] == "asserted"


def test_the_api_description_does_not_list_the_relays():
    assert _fresh_proxy("import sitecustomize")["described"] == []


def test_the_standard_routes_are_untouched():
    """The same paths are mounted, ask for a key and answer the same with and without the overlay."""
    with_removal, without = _fresh_proxy("import sitecustomize"), _fresh_proxy("")
    standard = ["/chat/completions", "/responses", "/v1/chat/completions", "/v1/responses"]
    assert with_removal["standard mounted"] == without["standard mounted"] == standard
    assert with_removal["standard"] == without["standard"]
    assert with_removal["standard"]["no key"] == dict.fromkeys(standard, 401)
    # Past the key check: no row is named "m".
    assert with_removal["standard"]["bearer key"] == dict.fromkeys(standard, 400)


def test_without_the_removal_the_relays_are_served_and_the_check_refuses():
    report = _fresh_proxy("")
    for caller, statuses in report["relays"].items():
        assert 404 not in statuses.values(), (caller, statuses)
    assert {path.split("/")[1] for path in report["described"]} == {"antigravity", "backend-api", "cursor-cli"}
    assert report["check"].startswith("kubetee_route_guard: the app serves ['/antigravity/code-assist/status'")
    assert "/backend-api/codex/{endpoint}" in report["check"]
    assert "/cursor-cli/{endpoint:path}" in report["check"]


@pytest.mark.parametrize("moved", route_guard.RELAY_MODULES)
def test_the_check_refuses_a_base_that_moved_a_relay(monkeypatch, moved):
    from litellm.proxy import _lazy_features

    kept = tuple(f for f in _lazy_features.LAZY_FEATURES if f.module_path != moved)
    monkeypatch.setattr(_lazy_features, "LAZY_FEATURES", kept)
    with pytest.raises(RuntimeError, match=f"no longer mounts .*{moved}"):
        route_guard.assert_installed(None)


def test_the_check_refuses_a_description_that_lists_a_relay():
    """The routes are gone but LiteLLM's description of unloaded features was not patched."""
    before = """
import kubetee_import_hooks, kubetee_route_guard
for name in kubetee_route_guard.RELAY_MODULES:
    kubetee_import_hooks.after_import(name, kubetee_route_guard.remove_relay_routes)
"""
    report = _fresh_proxy(before)
    assert set(report["relays"]["no key"].values()) == {404}
    listed = "kubetee_route_guard: the API description lists ['/antigravity/code-assist/status'"
    assert report["check"].startswith(listed)


def test_a_module_without_a_router_is_refused():
    with pytest.raises(RuntimeError, match="some.relay.router is not an APIRouter"):
        route_guard.remove_relay_routes(SimpleNamespace(__name__="some.relay", router=None))


# --- the public price list (GET /public/litellm_model_cost_map) ---

_FRESH_COST_MAP = """
import json, sys
sys.path.insert(0, sys.argv[1])
{before}
import litellm
from fastapi.testclient import TestClient
from litellm.proxy import proxy_server
from litellm.proxy.public_endpoints import public_endpoints
import kubetee_route_guard
litellm.Router(model_list=[{{
    "model_name": "kt-own-group",
    "litellm_params": {{"model": "openai/kt-own-upstream", "api_key": "sk-kt-own", "input_cost_per_token": 0.5}},
    "model_info": {{"id": "kt-own-row", "db_model": True}},
}}])
app, path = proxy_server.app, "/public/litellm_model_cost_map"
report = {{"registered": sorted(name for name in litellm.model_cost if "kt-own" in name)}}
key = proxy_server.master_key = "sk-cost-map-test"
client = TestClient(app, raise_server_exceptions=False)
bodies = {{
    "default": client.get(path),
    "catalog_only=false": client.get(path + "?catalog_only=false"),
    "catalog_only=true": client.get(path + "?catalog_only=true"),
    "admin key": client.get(path, headers={{"Authorization": "Bearer " + key}}),
}}
report["status"] = {{name: answer.status_code for name, answer in bodies.items()}}
report["shown"] = {{name: "kt-own" in answer.text for name, answer in bodies.items()}}
report["models"] = {{name: len(answer.json()) for name, answer in bodies.items()}}
report["same"] = {{name: answer.json() == bodies["catalog_only=true"].json() for name, answer in bodies.items()}}
report["gpt-4o"] = bodies["default"].json().get("gpt-4o", {{}}).get("litellm_provider")
report["described"] = proxy_server.get_openapi_schema()["paths"].get(path)
try:
    kubetee_route_guard.assert_installed(app)
except RuntimeError as error:
    report["check"] = str(error)
else:
    report["check"] = "asserted"
report["left behind"] = sorted(name for name in litellm.model_cost if "kubetee" in name)
print("REPORT " + json.dumps(report))
"""
_ONLY_THE_RELAYS = """
import kubetee_import_hooks, kubetee_route_guard
for name in kubetee_route_guard.RELAY_MODULES:
    kubetee_import_hooks.after_import(name, kubetee_route_guard.remove_relay_routes)
kubetee_import_hooks.after_import(
    kubetee_route_guard.LAZY_FEATURES_MODULE, kubetee_route_guard.hide_relay_descriptions
)
"""


def test_the_public_price_list_holds_no_row_of_the_gateway():
    """A row the router registers never shows, however the list is asked for; LiteLLM's own catalog still does."""
    report = _fresh_proxy("import sitecustomize", _FRESH_COST_MAP)
    assert "kt-own-row" in report["registered"]
    assert set(report["status"].values()) == {200}, report["status"]
    assert not any(report["shown"].values()), report["shown"]
    assert all(report["same"].values()), report["same"]
    assert report["models"]["default"] > 1000
    assert report["gpt-4o"] == "openai"
    assert report["check"] == "asserted"
    assert report["left behind"] == []


def test_the_api_description_of_the_price_list_is_unchanged():
    described = _fresh_proxy("import sitecustomize", _FRESH_COST_MAP)["described"]
    assert described is not None
    assert described == _fresh_proxy(_ONLY_THE_RELAYS, _FRESH_COST_MAP)["described"]


def test_without_the_change_the_price_list_shows_a_row_and_the_check_refuses():
    report = _fresh_proxy(_ONLY_THE_RELAYS, _FRESH_COST_MAP)
    assert report["shown"] == {
        "default": True,
        "catalog_only=false": True,
        "catalog_only=true": False,
        "admin key": True,
    }
    assert report["check"] == "kubetee_route_guard: /public/litellm_model_cost_map shows the gateway's own rows"
    assert report["left behind"] == []


@pytest.mark.parametrize("paths", [[], ["/public/other"], ["/public/litellm_model_cost_map"] * 2])
def test_a_base_without_exactly_one_price_list_route_is_refused(paths):
    router = APIRouter()
    for path in paths:
        router.add_api_route(path, lambda catalog_only=False: {}, methods=["GET"])
    with pytest.raises(RuntimeError, match="does not mount /public/litellm_model_cost_map once"):
        route_guard.serve_only_the_catalog(SimpleNamespace(__name__="public", router=router))


def test_a_price_list_route_without_the_catalog_choice_is_refused():
    """Asked for the catalog, the new base would answer with something else: read its new place first."""
    router = APIRouter()
    router.add_api_route("/public/litellm_model_cost_map", lambda: {}, methods=["GET"])
    with pytest.raises(RuntimeError, match="no longer takes catalog_only"):
        route_guard.serve_only_the_catalog(SimpleNamespace(__name__="public", router=router))


_PRICE_LIST = "/public/litellm_model_cost_map"


def _catalog():
    return {"gpt-4o": {"litellm_provider": "openai"}}


def _live():
    import litellm

    return dict(litellm.model_cost)


def _app(*routes) -> FastAPI:
    app = FastAPI()
    for path, answer in routes:
        app.add_api_route(path, answer, methods=["GET"])
    return app


def _refreshing(monkeypatch, answer, times):
    """LiteLLM's refresh at start puts a new map in place while the first ``times`` answers are being made."""
    import litellm

    monkeypatch.setattr(litellm, "model_cost", _catalog())
    left = [times]

    def endpoint(catalog_only: bool = False):
        if left[0]:
            left[0] -= 1
            litellm.model_cost = _catalog()
        return answer()

    return endpoint


def test_a_map_replaced_during_the_check_does_not_stop_a_healthy_gateway(monkeypatch):
    import litellm

    route_guard._assert_only_the_catalog(_app((_PRICE_LIST, _refreshing(monkeypatch, _catalog, times=1))))
    assert litellm.model_cost == _catalog()


def test_a_map_replaced_during_the_check_does_not_hide_a_row(monkeypatch):
    """The new map does not hold the check's row, so the check asks again."""
    with pytest.raises(RuntimeError, match="shows the gateway's own rows"):
        route_guard._assert_only_the_catalog(_app((_PRICE_LIST, _refreshing(monkeypatch, _live, times=2))))


def test_a_map_replaced_every_time_is_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="was replaced during every check"):
        route_guard._assert_only_the_catalog(_app((_PRICE_LIST, _refreshing(monkeypatch, _catalog, times=1000))))


def _served_function_differs() -> FastAPI:
    app = _app((_PRICE_LIST, _live))
    app.routes[-1].endpoint = _catalog
    return app


@pytest.mark.parametrize(
    "app",
    [
        pytest.param(lambda: _app((_PRICE_LIST, _catalog), ("/v1" + _PRICE_LIST, _live)), id="second mount"),
        pytest.param(lambda: _app(("/public/{name}", _live), (_PRICE_LIST, _catalog)), id="a route in front"),
        pytest.param(_served_function_differs, id="another function is served"),
        pytest.param(
            lambda: _app((_PRICE_LIST, lambda: {name: entry for name, entry in _live().items() if entry})),
            id="empty entries left out",
        ),
        pytest.param(
            lambda: _app((_PRICE_LIST, lambda catalog_only=False: _live() if catalog_only else _catalog())),
            id="only when asked for the catalog",
        ),
    ],
)
def test_the_check_refuses_every_way_a_row_could_show(app):
    import litellm

    with pytest.raises(RuntimeError, match="shows the gateway's own rows"):
        route_guard._assert_only_the_catalog(app())
    assert not [name for name in litellm.model_cost if "kubetee" in name]


def test_the_check_refuses_an_app_without_the_price_list():
    with pytest.raises(RuntimeError, match="does not serve /public/litellm_model_cost_map"):
        route_guard._assert_only_the_catalog(_app(("/public/other", _catalog)))


def test_the_check_refuses_a_price_list_that_does_not_answer():
    def broken():
        raise HTTPException(status_code=500, detail="no map")

    with pytest.raises(RuntimeError, match="answers 500"):
        route_guard._assert_only_the_catalog(_app((_PRICE_LIST, broken)))
