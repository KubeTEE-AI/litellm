# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Billing of the ``kubetee_chutes_image`` rows: an edit is charged like a generation.

The staging gate on 2026-12-20 found generations charged the row's ``output_cost_per_image`` and
edits charged $0, with no ``x-litellm-response-cost`` header and a spend-log row without a model
group. The proxy makes the call's logging object from the request alone; base 1.115.0 then fills in
the deployment (its pricing, ``model_info`` and the router's metadata) in each image function's own
pre-call logging, which ``image_edit`` skips for a custom provider. ``kubetee_chutes_image`` fills
it in for its own edits.

The requests go through the real proxy app, router and image dispatch, with the two rows loaded
the way database rows are (``ProxyConfig._add_deployment``) and shaped as the staging rows: the
price on ``litellm_params``. Only Chutes is fake (an ``httpx.MockTransport`` given to the handler).
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_chutes_image as chutes_image  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

# The async tests share one event loop, as LiteLLM's logging worker does across calls.
on_module_loop = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
KEY = "test-chutes-key"
GENERATE = "https://vonkaiser-qwen-image-tee.chutes.ai/generate"
EDIT = "https://vonkaiser-qwen-image-edit-2511.chutes.ai/generate"
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-bytes" * 8 + b"\xff\xd9"
PNG = b"\x89PNG\r\n\x1a\n" + b"edit-input-marker"
PROMPT = "a lighthouse on a cliff at dusk, secret-prompt-marker"

# The staging rows (2026-12-20), at Chutes' price for each chute (about $0.000625 a compute second).
GENERATION_GROUP = "qwen/qwen-image-tee"
EDIT_GROUP = "qwen/qwen-image-edit-2511-tee"
GENERATION_ROW = "17ab1556-83db-4e1d-8335-07143b3f3d43"
EDIT_ROW = "e70f9b6c-0027-4040-8d12-521265943720"
GENERATION_PRICE = 0.0119375
EDIT_PRICE = 0.008875


class Upstream:
    """Records what the handler sent and answers with a JPEG."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, content=JPEG, headers={"content-type": "image/jpeg"})


class Spend(CustomLogger):
    """The success event the proxy writes the spend-log row from."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.records.append(kwargs.get("standard_logging_object") or {})


# One instance for the module: LiteLLM keeps the first logger of a class it is given.
SPEND = Spend()


def _row_params(model: str, api_base: str, price: float) -> dict:
    return {"model": model, "api_base": api_base, "api_key": "os.environ/CHUTES_API_KEY", "num_retries": 0,
            "output_cost_per_image": price}


def _row_info(row_id: str | None = None) -> dict:
    info = {"tags": ["origin=chutes", "tee"], "upstream_tracking": "receipt-forwarded-unverified",
            "allow_fail_open": False, "mode": "image_generation"}
    return {"id": row_id, **info} if row_id else info


ROWS = (
    (GENERATION_ROW, GENERATION_GROUP, _row_params("kubetee_chutes_image/qwen-image-tee", GENERATE, GENERATION_PRICE)),
    (EDIT_ROW, EDIT_GROUP, _row_params("kubetee_chutes_image/qwen-image-edit-2511-tee", EDIT, EDIT_PRICE)),
)


@pytest.fixture
def chutes(monkeypatch):
    chutes_image.register()
    monkeypatch.setenv("CHUTES_API_KEY", KEY)
    redpill_tee.apply_registry_row_guard()
    fake = Upstream()
    monkeypatch.setattr(chutes_image.chutes_image_handler, "transport", httpx.MockTransport(fake))
    SPEND.records.clear()
    monkeypatch.setattr(litellm, "callbacks", [SPEND])
    return SimpleNamespace(upstream=fake, spend=SPEND)


@pytest.fixture
def gateway(chutes, monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[]))
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    rows = [SimpleNamespace(model_id=row_id, model_name=group, litellm_params=dict(params), model_info=_row_info())
            for row_id, group, params in ROWS]
    assert proxy_server.proxy_config._add_deployment(rows) == 2
    return chutes


async def _post(path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post(path, headers={"Authorization": f"Bearer {MASTER_KEY}"}, **kwargs)


async def _edit_on_the_proxy(**form: str) -> httpx.Response:
    return await _post("/v1/images/edits", data={"model": EDIT_GROUP, "prompt": PROMPT, **form},
                       files=[("image", ("in.png", PNG, "image/png"))])


async def _logged(spend: Spend, call_id: str) -> dict:
    for _ in range(500):
        mine = [record for record in spend.records if record.get("id") == call_id]
        if mine:
            assert len(mine) == 1, mine
            return mine[0]
        await asyncio.sleep(0.01)
    seen = [(record.get("id"), record.get("call_type"), record.get("model_group")) for record in spend.records]
    raise AssertionError(f"no success event was logged for call {call_id}; logged: {seen}")


def _leaks(record: dict) -> list[str]:
    text = json.dumps(record, default=str)
    markers = (KEY, base64.b64encode(PNG).decode(), "edit-input-marker")
    return [marker for marker in markers if marker in text]


# ---------------------------------------------------------------------------- through the proxy


@on_module_loop
async def test_an_edit_on_the_proxy_is_charged_its_row_price_under_its_model_group(gateway):
    response = await _edit_on_the_proxy()
    assert response.status_code == 200, response.text
    assert [str(request.url) for request in gateway.upstream.requests] == [EDIT]
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(EDIT_PRICE)
    assert response.headers["x-litellm-model-id"] == EDIT_ROW
    record = await _logged(gateway.spend, response.headers["x-litellm-call-id"])
    assert record["response_cost"] == pytest.approx(EDIT_PRICE)
    assert record["model_group"] == EDIT_GROUP
    assert record["model_id"] == EDIT_ROW
    assert record["call_type"] == "aimage_edit"
    assert record["custom_llm_provider"] == chutes_image.PROVIDER
    assert "secret-prompt-marker" not in json.dumps(record["model_parameters"], default=str)
    assert _leaks(record) == []


@on_module_loop
async def test_a_generation_on_the_proxy_is_still_charged_its_row_price(gateway):
    response = await _post("/v1/images/generations", json={"model": GENERATION_GROUP, "prompt": PROMPT})
    assert response.status_code == 200, response.text
    assert [str(request.url) for request in gateway.upstream.requests] == [GENERATE]
    assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(GENERATION_PRICE)
    record = await _logged(gateway.spend, response.headers["x-litellm-call-id"])
    assert record["response_cost"] == pytest.approx(GENERATION_PRICE)
    assert record["model_group"] == GENERATION_GROUP
    assert record["model_id"] == GENERATION_ROW


@on_module_loop
@pytest.mark.parametrize("price", ["0", "0.0000001"])
async def test_a_client_cannot_set_the_price_of_an_edit(gateway, price):
    # Pricing fields are refused in a request body (is_request_body_safe, at key auth), so the
    # price an edit logs is the row's.
    response = await _edit_on_the_proxy(output_cost_per_image=price)
    assert response.status_code == 401, response.text
    assert "output_cost_per_image is not allowed in request body" in response.json()["error"]["message"]
    assert gateway.upstream.requests == []


# ---------------------------------------------------------------------------- through the router


def _router() -> Router:
    return Router(model_list=[{"model_name": group, "litellm_params": dict(params), "model_info": _row_info(row_id)}
                              for row_id, group, params in ROWS])


@on_module_loop
async def test_a_routed_edit_is_charged_its_row_price_under_its_model_group(chutes):
    response = await _router().aimage_edit(model=EDIT_GROUP, prompt=PROMPT, image=[PNG])
    assert [str(request.url) for request in chutes.upstream.requests] == [EDIT]
    assert response._hidden_params["response_cost"] == pytest.approx(EDIT_PRICE)
    record = await _logged(chutes.spend, response._hidden_params["litellm_call_id"])
    assert (record["response_cost"], record["model_group"], record["model_id"]) == (
        pytest.approx(EDIT_PRICE), EDIT_GROUP, EDIT_ROW)
    assert _leaks(record) == []


@on_module_loop
async def test_a_routed_generation_is_charged_its_row_price_under_its_model_group(chutes):
    response = await _router().aimage_generation(model=GENERATION_GROUP, prompt=PROMPT)
    assert response._hidden_params["response_cost"] == pytest.approx(GENERATION_PRICE)
    record = await _logged(chutes.spend, response._hidden_params["litellm_call_id"])
    assert (record["response_cost"], record["model_group"], record["model_id"]) == (
        pytest.approx(GENERATION_PRICE), GENERATION_GROUP, GENERATION_ROW)


# ---------------------------------------------------------------------------- what an edit logs


class LoggingStub:
    """Records the one ``update_from_kwargs`` call ``log_edit_call`` makes."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def update_from_kwargs(self, **kwargs) -> None:
        self.calls.append(kwargs)


def test_an_edit_logs_its_deployment_and_none_of_the_clients_content():
    metadata = {"user_api_key_hash": "hashed"}
    router_metadata = {"model_group": EDIT_GROUP, "model_info": {"id": EDIT_ROW}}
    optional_params = {
        "api_key": KEY, "api_base": EDIT, "metadata": metadata, "litellm_metadata": router_metadata,
        "model_info": {"id": EDIT_ROW, "mode": "image_generation"}, "litellm_call_id": "call-1",
        "output_cost_per_image": EDIT_PRICE, "input_cost_per_token": None, "user": "end-user-1",
        "negative_prompt": "secret-negative-marker", "seed": 7, "size": "1024x768",
    }
    body = chutes_image.edit_body(PROMPT, [PNG], optional_params)
    stub = LoggingStub()
    chutes_image.log_edit_call(stub, "qwen-image-edit-2511-tee", optional_params, body)
    assert stub.calls == [{
        "kwargs": {"metadata": metadata, "litellm_metadata": router_metadata},
        "model": "qwen-image-edit-2511-tee",
        "user": "end-user-1",
        "optional_params": {"width": 1024, "height": 768, "seed": 7, "true_cfg_scale": 1},
        "litellm_params": {"output_cost_per_image": EDIT_PRICE, "litellm_call_id": "call-1",
                           "model_info": {"id": EDIT_ROW, "mode": "image_generation"}},
        "custom_llm_provider": chutes_image.PROVIDER,
    }]
    logged = json.dumps(stub.calls, default=str)
    assert all(marker not in logged for marker in (KEY, "secret-prompt-marker", "secret-negative-marker",
                                                   base64.b64encode(PNG).decode()))


def test_log_edit_call_skips_an_object_that_is_not_a_logging_object():
    chutes_image.log_edit_call(None, "qwen-image-edit-2511-tee", {"output_cost_per_image": EDIT_PRICE}, {})
