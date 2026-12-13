"""A fallback into a public-upstream group runs on an outage only, through the real router.

Every request goes through upstream's ``Router`` (the Rust router core and its Python host). The
KubeTEE-hosted group is served by a local HTTP backend that answers with a chosen status, so the
error the router sees is the one upstream's own OpenAI exception mapping makes from a real answer.
The fallback group is a RedPill row (the shape ``redpill_tee`` accepts) answered by
``mock_response``, so no request leaves the test. Each case asserts which backends were reached.
"""

from __future__ import annotations

import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_fallback_scope as scope  # noqa: E402

import litellm  # noqa: E402
from litellm import Router  # noqa: E402

pytestmark = pytest.mark.asyncio(loop_scope="module")

KT = "moonshotai/kimi-k3.1-pro-tee"
KT_OTHER = "moonshotai/kimi-k3.1-pro-tee-sibling"
RP = "native-openai/kimi-k3.1-pro-redpill-tee"
MARKER = "kt-fallback-scope-marker"
RP_REPLY = "served-by-redpill"
OK_BODY = {
    "id": "chatcmpl-local",
    "object": "chat.completion",
    "created": 0,
    "model": "kimi",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "served-by-kubetee"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class Backend:
    """A local OpenAI-compatible backend that answers every request with one configured status."""

    def __init__(self) -> None:
        self.status = 200
        self.hits = 0
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802  # http.server's name
                length = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(length)
                backend.hits += 1
                status = backend.status
                if status == 200:
                    body = OK_BODY
                else:
                    body = {"error": {"message": f"backend answered {status}", "type": "error", "code": status}}
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module", autouse=True)
def _installed():
    scope.install_on_import()
    scope.assert_installed()
    yield


@pytest.fixture
def backends(monkeypatch):
    monkeypatch.setenv("REDPILL_API_KEY", "sk-unit-test-redpill")
    monkeypatch.setattr(litellm, "num_retries", 0)
    primary, sibling = Backend(), Backend()
    yield primary, sibling
    primary.close()
    sibling.close()


def kubetee_row(name: str, backend: Backend, row_id: str, **info: object) -> dict:
    return {
        "model_name": name,
        "litellm_params": {
            "model": "openai/moonshotai/Kimi-K3.1-Pro",
            "api_base": backend.api_base,
            "api_key": "sk-unit-test-backend",
            "tags": ["origin=kubetee", "tee"],
            "num_retries": 0,
        },
        "model_info": {"id": row_id, "tags": ["origin=kubetee", "tee"], **info},
    }


def redpill_row() -> dict:
    tags = ["origin=redpill", "tee"]
    return {
        "model_name": RP,
        "litellm_params": {
            "model": "openai/moonshotai/kimi-k3.1-pro",
            "api_base": "https://tee.redpill.ai/v1",
            "api_key": "os.environ/REDPILL_API_KEY",
            "tags": tags,
            "num_retries": 0,
            "mock_response": RP_REPLY,
        },
        "model_info": {
            "id": "redpill-row",
            "tags": tags,
            "access_groups": ["origin-redpill-models"],
            "upstream_tracking": "receipt-forwarded-unverified",
            "allow_fail_open": False,
        },
    }


def make_router(primary: Backend, sibling: Backend, fallbacks: list, **settings: object) -> Router:
    return Router(
        model_list=[
            kubetee_row(KT, primary, "kubetee-row", max_input_tokens=64),
            kubetee_row(KT_OTHER, sibling, "kubetee-sibling-row"),
            redpill_row(),
        ],
        fallbacks=fallbacks,
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
        **settings,
    )


async def ask(router: Router, content: str = MARKER, **kwargs: object):
    return await router.acompletion(model=KT, messages=[{"role": "user", "content": content}], max_tokens=8, **kwargs)


def content_of(response: object) -> str:
    return response.choices[0].message.content  # type: ignore[attr-defined]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
async def test_a_request_error_never_reaches_the_public_upstream(backends, status):
    primary, sibling = backends
    primary.status = status
    router = make_router(primary, sibling, [{KT: [RP]}])
    with pytest.raises(Exception) as raised:
        await ask(router)
    assert getattr(raised.value, "status_code", None) == status
    # The RedPill row answers every request it gets, so an error here means no hop ran.
    assert "Fallback to" not in str(raised.value)
    assert primary.hits == 1


async def test_without_the_gate_a_request_error_is_resent_to_the_public_upstream(backends, monkeypatch):
    """The control: upstream's router hops to the RedPill row on the backend's own 400."""
    core = importlib.import_module(scope.MODULE)
    monkeypatch.setattr(core._Driver, "allow_fallback", core._Driver.allow_fallback.__wrapped__)
    primary, sibling = backends
    primary.status = 400
    router = make_router(primary, sibling, [{KT: [RP]}])
    response = await ask(router)
    assert content_of(response) == RP_REPLY
    assert primary.hits == 1


async def test_a_refused_hop_is_explained_as_no_fallback(backends):
    primary, sibling = backends
    primary.status = 400
    router = make_router(primary, sibling, [{KT: [RP]}])
    with pytest.raises(litellm.BadRequestError) as raised:
        await ask(router)
    message = str(raised.value)
    assert "LiteLLM: model group" in message  # expose_router_debug_in_errors, upstream's default
    assert "No fallback was attempted." in message
    assert RP not in message


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_an_outage_still_falls_back_to_the_public_upstream(backends, status):
    primary, sibling = backends
    primary.status = status
    router = make_router(primary, sibling, [{KT: [RP]}])
    response = await ask(router)
    assert content_of(response) == RP_REPLY
    assert primary.hits >= 1


async def test_a_context_window_refusal_stays_on_kubetee(backends):
    primary, sibling = backends
    router = make_router(primary, sibling, [{KT: [RP]}], enable_pre_call_checks=True)
    with pytest.raises(litellm.ContextWindowExceededError):
        await ask(router, content=MARKER + " word" * 400)
    assert primary.hits == 0


async def test_a_context_window_fallback_list_to_the_public_upstream_is_gated_too(backends):
    primary, sibling = backends
    router = make_router(
        primary, sibling, [{KT: [RP]}], enable_pre_call_checks=True, context_window_fallbacks=[{KT: [RP]}]
    )
    with pytest.raises(litellm.ContextWindowExceededError):
        await ask(router, content=MARKER + " word" * 400)


async def test_a_hop_between_kubetee_groups_is_unchanged(backends):
    primary, sibling = backends
    primary.status = 400
    router = make_router(primary, sibling, [{KT: [KT_OTHER, RP]}])
    response = await ask(router)
    assert content_of(response) == "served-by-kubetee"
    assert primary.hits == 1 and sibling.hits == 1


async def test_a_rate_limited_group_falls_back(backends):
    """The router's rate-limit mock: the hop to RedPill runs (and is rate-limited by the same mock)."""
    primary, sibling = backends
    router = make_router(primary, sibling, [{KT: [RP]}])
    with pytest.raises(litellm.RateLimitError) as raised:
        await ask(router, mock_testing_rate_limit_error=True)
    assert f"mock exception for model={RP}" in str(raised.value)


@pytest.mark.parametrize(
    ("error", "outage"),
    [
        (litellm.BadRequestError("x", "m", "openai"), False),
        (litellm.ContextWindowExceededError("x", "m", "openai"), False),
        (litellm.ContentPolicyViolationError("x", "m", "openai"), False),
        (litellm.AuthenticationError("x", "openai", "m"), False),
        (litellm.NotFoundError("x", "m", "openai"), False),
        (litellm.Timeout("x", "m", "openai"), True),
        (litellm.APIConnectionError("x", "openai", "m"), True),
        (litellm.RateLimitError("x", "openai", "m"), True),
        (litellm.ServiceUnavailableError("x", "openai", "m"), True),
        (litellm.InternalServerError("x", "openai", "m"), True),
        (ValueError("not a provider error"), False),
        (None, False),
    ],
)
async def test_outage_classification(error, outage):
    assert scope.is_outage(error) is outage


async def test_unlisted_target_is_treated_as_third_party():
    class Broken:
        def registry(self):
            raise RuntimeError("no registry")

    assert scope.serves_public_upstream(Broken(), RP) is True


async def test_assert_installed_detects_a_missing_gate(monkeypatch):
    core = importlib.import_module(scope.MODULE)
    original = core._Driver.allow_fallback
    monkeypatch.setattr(core._Driver, "allow_fallback", getattr(original, "__wrapped__", original))
    with pytest.raises(RuntimeError):
        scope.assert_installed()
