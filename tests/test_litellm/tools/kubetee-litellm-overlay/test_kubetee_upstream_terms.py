# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""What an outside provider says about its account with the gateway never reaches a client.

Two places carried it: the text of a provider's refusal (its prices, the gateway's balance, a
header or a key setting only the gateway can change), and extra ``cost*`` members of ``usage``
in an answer. The client gets a neutral message and only ``usage.cost``, what the gateway
charged; the gateway's logs keep the provider's own values.

The requests go through the real proxy app, its error middleware and the router to a local
backend. Every provider text here is made up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text as et  # noqa: E402
import redpill_tee  # noqa: E402

import httpx  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.integrations.custom_logger import CustomLogger  # noqa: E402
from litellm.proxy import proxy_server  # noqa: E402

# LiteLLM's logging worker belongs to one event loop.
pytestmark = pytest.mark.asyncio(loop_scope="module")

et.install(proxy_server.app)

MASTER_KEY = "sk-unit-test-master"
MODEL = "outside/unit-model"
NOT_AVAILABLE = "This model is not available right now. Try again later or use another model."

SETTING = (
    "The account's price rule is not met. Change it with the X-Example-Terms header "
    "or, without one, in this API key's settings."
)
BALANCE = "Your balance is too low for this request. Add credits to continue."
PRICE = "The price of this model is above the limit of your plan."
QUOTA = "You exceeded your current quota, please check your plan and billing details."
WORDS = ("discount", "price rule", "x-example", "api key", "balance", "credits", "price", "plan", "billing", "terms_not_met",
         "best_offer", "OpenAIException")

USAGE = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "prompt_tokens_details": {"cached_tokens": 4}}
UPSTREAM_COST = {"cost": 0.5, "cost_units": 123456, "cost_details": {"upstream_part": 0.25}}
CHARGE = 10 * 1e-6 + 2 * 2e-6

ROUTES = {
    "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "u"}], "max_tokens": 8}),
    "messages": ("/v1/messages", {"messages": [{"role": "user", "content": "u"}], "max_tokens": 8}),
    "responses": ("/v1/responses", {"input": "u"}),
    "completions": ("/v1/completions", {"prompt": "u", "max_tokens": 8}),
}


def _refusal(text: str) -> dict:
    return {"error": {"message": text, "type": "service_unavailable", "code": "terms_not_met", "param": None,
                      "best_offer": 7}}


class Backend:
    """Answers with ``refuse`` (status, text) when set; ``mid`` puts that error into a started stream."""

    def __init__(self) -> None:
        self.refuse: tuple[int, str] | None = None
        self.mid = False
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
                status, kind, payload = backend.answer(bool(body.get("stream")))
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("X-Example-Terms", "12")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, stream: bool) -> tuple[int, str, bytes]:
        if self.refuse is not None and not self.mid:
            return self.refuse[0], "application/json", json.dumps(_refusal(self.refuse[1])).encode()
        usage = {**USAGE, **UPSTREAM_COST}
        if not stream:
            answer = {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "usage": usage,
                      "choices": [{"index": 0, "finish_reason": "stop",
                                   "message": {"role": "assistant", "content": "ok"}}], "cost_units": 123456}
            return 200, "application/json", json.dumps(answer).encode()
        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        frames = [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}]}]
        if self.mid and self.refuse is not None:
            frames.append(_refusal(self.refuse[1]))
        else:
            # Usage with the finish reason, as some upstreams send it, and again in a chunk of its own.
            frames.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage})
            frames.append({**base, "choices": [], "usage": usage})
        text = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return 200, "text/event-stream", text.encode()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"


class Recorder(CustomLogger):
    """What LiteLLM's own logging gets: the source of the spend rows."""

    def __init__(self) -> None:
        super().__init__()
        self.clear()

    def clear(self) -> None:
        self.failures: list[str] = []
        self.usages: list[dict] = []
        self.charges: list[float] = []

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failures.append(str(kwargs.get("exception")))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.usages.append(response_obj.usage.model_dump())
        self.charges.append(kwargs.get("response_cost"))


# One for the module: LiteLLM keeps the first logger of a class and ignores a second one.
RECORDER = Recorder()
litellm.logging_callback_manager.add_litellm_async_success_callback(RECORDER)
litellm.logging_callback_manager.add_litellm_async_failure_callback(RECORDER)


@pytest.fixture
def gateway(monkeypatch):
    backend = Backend()
    router = Router(
        model_list=[{
            "model_name": MODEL,
            "litellm_params": {"model": "openai/unit-model", "custom_llm_provider": "openai", "num_retries": 0,
                               "api_base": backend.api_base, "api_key": "sk-unit-test-backend",
                               "use_chat_completions_api": True,
                               "input_cost_per_token": 1e-6, "cache_read_input_token_cost": 1e-6,
                               "output_cost_per_token": 2e-6},
            "model_info": {"id": "unit-row"},
        }],
        num_retries=0,
    )
    RECORDER.clear()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "callbacks", [redpill_tee.redpill_tee_logger])
    yield backend
    backend.server.shutdown()
    backend.server.server_close()


async def _logged(kind: str, text: str | None = None) -> object:
    """The last record LiteLLM's logging made (with ``text`` in it); it logs after the answer."""
    for _ in range(100):
        found = [record for record in getattr(RECORDER, kind) if text is None or text in record]
        if found:
            return found[-1]
        await asyncio.sleep(0.1)
    raise AssertionError(f"nothing logged: {kind}")


async def _post(route: str, stream: bool = False) -> httpx.Response:
    path, body = ROUTES[route]
    body = {"model": MODEL, **body}
    if stream:
        body["stream"] = True
        if route in ("chat", "completions"):
            body["stream_options"] = {"include_usage": True}
    transport = httpx.ASGITransport(app=proxy_server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        return await client.post(path, json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})


def _frames(text: str) -> list[dict]:
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:") and "[DONE]" not in line]


def _error_of(answer: httpx.Response) -> dict:
    if "event-stream" not in answer.headers["content-type"]:
        return answer.json()["error"]
    found = [frame.get("error") or (frame.get("response") or {}).get("error") for frame in _frames(answer.text)]
    (error,) = [error for error in found if error]
    return error


def _assert_nothing_of_the_provider(answer: httpx.Response) -> None:
    sent = answer.text + "\n".join(f"{name}: {value}" for name, value in answer.headers.items()
                                   if not name.startswith("x-litellm-response-cost"))
    assert [word for word in WORDS if word.lower() in sent.lower()] == []


# ------------------------------------------------------------------------------ refusals


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("route", ROUTES)
async def test_a_refusal_about_the_providers_terms_is_neutral(gateway, route, stream):
    gateway.refuse = (503, SETTING)

    answer = await _post(route, stream)

    assert answer.status_code == 503, answer.text
    error = _error_of(answer)
    assert error["message"] == NOT_AVAILABLE
    assert error["request_id"] == answer.headers["x-litellm-call-id"]
    assert error.get("code") in (None, "503")
    assert "provider_specific_fields" not in error
    _assert_nothing_of_the_provider(answer)


@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_the_same_refusal_inside_a_started_stream_is_neutral(gateway, route):
    gateway.refuse, gateway.mid = (503, SETTING), True

    answer = await _post(route, stream=True)

    assert answer.status_code == 200
    assert _error_of(answer)["message"] == NOT_AVAILABLE
    _assert_nothing_of_the_provider(answer)


@pytest.mark.parametrize("status, text", [(402, BALANCE), (403, PRICE), (429, QUOTA), (500, BALANCE)])
async def test_texts_about_the_gateways_own_account_are_neutral(gateway, status, text):
    gateway.refuse = (status, text)

    answer = await _post("chat")

    assert answer.status_code >= 400
    assert _error_of(answer)["message"] == NOT_AVAILABLE
    _assert_nothing_of_the_provider(answer)


@pytest.mark.parametrize("text", [
    "Pictures are not allowed together with the X-Example-Terms header.",
    "Pictures are not allowed with the 'X-Example-Terms' header.",
    "Pictures are not allowed with this header: X-Example-Terms.",
])
async def test_a_setting_of_the_gateway_the_provider_refuses_reads_as_a_gateway_fault(gateway, text):
    # A 400 the client cannot repair by waiting: the same text as for the gateway's other configuration errors.
    gateway.refuse = (400, text)

    answer = await _post("chat")

    assert answer.status_code == 400
    assert _error_of(answer)["message"] == et.CONFIG_ERROR_MESSAGE
    _assert_nothing_of_the_provider(answer)


@pytest.mark.parametrize("status, text, kept", [
    (400, "Invalid schema for function 'apply_discount': 'price' is not of type 'number'.", "apply_discount"),
    (400, "tools[0].function.parameters: the property discount needs a type", "the property discount needs a type"),
    (400, "Unexpected value for the `anthropic-beta` header", "anthropic-beta"),
    (400, "Could not read the image: the PNG header is damaged", "PNG header is damaged"),
    (503, "Upstream attempts for the model failed. Retry shortly or try a different model.", "Retry shortly"),
    (429, "Rate limit reached: 60 requests per minute. Try again in 2s.", "Try again in 2s"),
])
async def test_the_reason_a_client_needs_stays(gateway, status, text, kept):
    gateway.refuse = (status, text)

    assert kept in _error_of(await _post("chat"))["message"]


@pytest.mark.parametrize("message", [
    "Budget has been exceeded! Current cost: 5.0, Max budget: 5.0",
    "Your prepaid balance is used up. Add credits at https://kubetee.ai.",
    "The X-KubeTEE-Example header needs a value.",
])
async def test_the_gateways_own_words_to_a_client_stay(message):
    ctx = et._Context("/v1/chat/completions", 429, "rid", None, MODEL)
    payload = {"error": {"message": message, "type": "budget_exceeded", "param": None, "code": "429"}}

    et.clean_payload(payload, ctx)

    assert payload["error"]["message"] == message


@pytest.mark.parametrize("payload", [
    {"error": f"litellm.APIError: OpenAIException - {SETTING}"},
    {"detail": f"litellm.APIError: OpenAIException - {SETTING}"},
    {"detail": {"error": f"litellm.APIError: OpenAIException - {SETTING}"}},
    {"error": {"message": f"Error code: 503 - {_refusal(SETTING)}", "type": None, "param": "X-Example-Terms",
               "code": "503", "balance": 1}},
], ids=["string", "detail", "detail error", "envelope"])
async def test_every_error_shape_is_neutral(payload):
    ctx = et._Context("/v1/chat/completions", 503, "rid", None, MODEL)

    assert et.clean_payload(payload, ctx) is True

    text = json.dumps(payload)
    assert NOT_AVAILABLE in text
    assert [word for word in WORDS if word.lower() in text.lower()] == []


async def test_the_gateways_logs_keep_the_reason(gateway, caplog):
    gateway.refuse = (503, SETTING)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        answer = await _post("chat")

    assert SETTING in await _logged("failures", SETTING)  # LiteLLM's own failure record is not touched
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("kubetee_error_text request_id=")]
    assert answer.headers["x-litellm-call-id"] in line
    assert "provider_terms" in line and "upstream_code=terms_not_met" in line
    assert "price" not in line  # codes only: stdout is readable by the host


# --------------------------------------------------------------------------------- usage


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("route", ROUTES)
async def test_usage_shows_the_gateways_charge_and_no_other_cost(gateway, route, stream):
    answer = await _post(route, stream)

    assert answer.status_code == 200, answer.text
    objects = _frames(answer.text) if stream else [answer.json()]
    usages = [u for o in objects for u in (o.get("usage"), (o.get("response") or {}).get("usage")) if u]
    assert usages
    for usage in usages:
        assert [key for key in usage if key.startswith("cost") and key != "cost"] == []
        assert usage.get("cost", pytest.approx(CHARGE)) == pytest.approx(CHARGE)
    assert "cost_units" not in answer.text and "upstream_part" not in answer.text


async def test_the_rest_of_the_usage_and_the_charge_header_are_unchanged(gateway):
    answer = await _post("chat")

    usage = answer.json()["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (10, 2, 12)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4
    assert float(answer.headers["x-litellm-response-cost"]) == pytest.approx(CHARGE)
    assert answer.headers["x-litellm-model-id"] == "unit-row"


async def test_the_logs_keep_the_providers_figures_and_the_same_charge(gateway):
    await _post("chat")

    usage, charge = await _logged("usages"), await _logged("charges")
    assert usage["cost_units"] == UPSTREAM_COST["cost_units"]
    assert usage["cost_details"] == UPSTREAM_COST["cost_details"]
    assert charge == pytest.approx(CHARGE)


async def test_the_logged_object_is_not_edited():
    from litellm.types.utils import ModelResponse, Usage

    response = ModelResponse(model="m", choices=[{"message": {"role": "assistant", "content": "ok"}}])
    response.usage = Usage(**{**USAGE, **UPSTREAM_COST})
    response.cost_units = 123456
    response._hidden_params["response_cost"] = CHARGE

    sent = await redpill_tee.redpill_tee_logger.async_post_call_success_hook({}, None, response)

    assert sent is not response
    assert response.usage.cost_units == response.cost_units == 123456
    assert not hasattr(sent, "cost_units")
    assert not hasattr(sent.usage, "cost_units") and not hasattr(sent.usage, "cost_details")
    assert sent.usage.cost == pytest.approx(CHARGE)
    assert sent._hidden_params is response._hidden_params
    assert sent.choices is response.choices
