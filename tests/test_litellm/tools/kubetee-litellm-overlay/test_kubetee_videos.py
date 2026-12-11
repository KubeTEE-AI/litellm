"""Video create on the proxy: deployment pricing is billed, repeated input_references are sent as files.

Every request goes through the real proxy app, router, video handler and hosted_vllm
config; only the backend is fake (an httpx MockTransport behind LiteLLM's own
AsyncHTTPHandler). The deployment is loaded the way a database row is
(``ProxyConfig._add_deployment``), with the price on ``litellm_params`` only: the
admin API strips pricing from ``model_info`` on every write since 1.112.
"""

import asyncio
import copy
import json
import sys
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_videos as videos

import litellm
import litellm.llms.custom_httpx.llm_http_handler as handler_module
import litellm.llms.hosted_vllm.videos.transformation as hosted_vllm_module
import litellm.proxy.video_endpoints.endpoints as endpoints_module
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.hosted_vllm.videos.transformation import HostedVLLMVideoConfig
from litellm.proxy import proxy_server
from litellm.types.router import GenericLiteLLMParams

# One event loop for the module: LiteLLM's logging worker binds to the loop it first runs on.
pytestmark = pytest.mark.asyncio(loop_scope="module")

MASTER_KEY = "sk-unit-test-master"
MODEL = "minimaxai/minimax-h3-tee"
ROW_ID = "0b4ad3f2-unit-test-row"
RATE = 0.092
SECONDS = 5
PRICE = {"output_cost_per_second": RATE, "output_cost_per_video_per_second": RATE}
PNG = b"\x89PNG\r\n\x1a\n" + b"first-frame"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"subject-video"
MOV = b"\x00\x00\x00\x14ftypqt  " + b"background-video"


class CostCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: list[object] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.costs.append(kwargs.get("response_cost"))


CAPTURE = CostCapture()


class FakeBackend:
    """vLLM-Omni's create answer; records every request the gateway sends."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "video_backend_1",
                "object": "video",
                "status": "queued",
                "model": MODEL,
                "seconds": str(SECONDS),
                "created_at": 1,
                "usage": {"duration_seconds": float(SECONDS)},
            },
        )


def _parts(request: httpx.Request) -> list[tuple[str, str | None, str | None, bytes]]:
    """(field name, filename, content type, body) for each multipart part, in order."""
    head = f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
    message = BytesParser(policy=HTTP).parsebytes(head + request.content)
    return [
        (
            part.get_param("name", header="content-disposition"),
            part.get_filename(),
            part.get("content-type"),
            part.get_payload(decode=True),
        )
        for part in message.iter_parts()
    ]


@pytest.fixture
def installed():
    videos.install_handler(handler_module)
    videos.install_hosted_vllm(hosted_vllm_module)
    videos.install_endpoints(endpoints_module)
    yield


@pytest.fixture
def upstream(monkeypatch):
    """The unpatched upstream functions, for the tests that pin the bug."""
    handler_cls = handler_module.BaseLLMHTTPHandler
    for owner, name in (
        (handler_cls, "video_generation_handler"),
        (HostedVLLMVideoConfig, "transform_video_create_request"),
        (endpoints_module, "read_request_body"),
    ):
        current = getattr(owner, name)
        monkeypatch.setattr(owner, name, getattr(current, "__wrapped__", current))


@pytest.fixture
def gateway(monkeypatch):
    backend = FakeBackend()
    capture = CAPTURE
    capture.costs.clear()
    client = AsyncHTTPHandler(transport=httpx.MockTransport(backend))
    monkeypatch.setattr(handler_module, "get_async_httpx_client", lambda *args, **kwargs: client)
    router = Router(model_list=[])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "callbacks", [capture])
    row = SimpleNamespace(
        model_id=ROW_ID,
        model_name=MODEL,
        litellm_params={
            "model": f"hosted_vllm/{MODEL}",
            "custom_llm_provider": "hosted_vllm",
            "api_base": "https://video-backend.invalid/v1",
            "api_key": "dummy",
            **PRICE,
        },
        model_info={"mode": "video_generation"},
    )
    assert proxy_server.proxy_config._add_deployment([row]) == 1
    return SimpleNamespace(backend=backend, capture=capture)


async def _create(data: dict, files: list | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post(
            "/v1/videos",
            data=data,
            files=files or [("unused_file", ("unused.txt", b"", "text/plain"))],
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
        )


async def _logged_cost(capture: CostCapture) -> object:
    for _ in range(500):
        if capture.costs:
            return capture.costs[-1]
        await asyncio.sleep(0.01)
    raise AssertionError("no success log for the create call")


FORM = {"model": MODEL, "prompt": "a cat on a couch", "seconds": str(SECONDS), "aspect_ratio": "16:9"}


# --- billing -----------------------------------------------------------------


async def test_upstream_bills_zero_for_a_litellm_params_price(upstream, gateway):
    response = await _create(FORM)

    assert response.status_code == 200, response.text
    assert await _logged_cost(gateway.capture) == 0.0


async def test_create_is_billed_from_the_deployment_price(installed, gateway):
    response = await _create(FORM)

    assert response.status_code == 200, response.text
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * SECONDS)


async def test_a_caller_cannot_send_its_own_price(installed, gateway):
    response = await _create({**FORM, "output_cost_per_video_per_second": "0"})

    assert response.status_code == 401
    assert "output_cost_per_video_per_second is not allowed in request body" in response.text
    assert gateway.backend.requests == []


def test_a_call_without_a_router_deployment_is_untouched():
    logging_obj = SimpleNamespace(
        litellm_params={"metadata": {}}, get_router_model_id=lambda: None, custom_pricing=False
    )

    assert videos.carry_deployment_pricing(logging_obj) is False
    assert logging_obj.litellm_params == {"metadata": {}}
    assert logging_obj.custom_pricing is False


def test_an_unpriced_deployment_is_untouched(monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "unpriced-row", {"mode": "video_generation", "litellm_provider": "x"})
    logging_obj = SimpleNamespace(litellm_params={}, get_router_model_id=lambda: "unpriced-row", custom_pricing=False)

    assert videos.carry_deployment_pricing(logging_obj) is False
    assert logging_obj.custom_pricing is False


# --- input_references --------------------------------------------------------

REFERENCES = [
    ("input_references", ("subject.mp4", MP4, "video/mp4")),
    ("input_references", ("background.mov", MOV, "video/quicktime")),
    ("input_references", ("frame.png", PNG, "image/png")),
]
EXTRA = {"extra_params": json.dumps({"task": "ref2va", "duration": 5.0}), "width": "1344", "height": "768"}


async def test_upstream_sends_the_repr_of_one_upload(upstream, gateway):
    response = await _create({**FORM, **EXTRA}, REFERENCES)

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    references = [part for part in _parts(sent) if part[0] == "input_references"]
    assert len(references) == 1
    assert references[0][1] is None
    assert references[0][3].startswith(b"UploadFile(filename='frame.png'")
    assert await _logged_cost(gateway.capture) == 0.0


async def test_repeated_input_references_are_sent_as_files_in_order(installed, gateway):
    response = await _create({**FORM, **EXTRA}, REFERENCES)

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    parts = _parts(sent)
    assert [part for part in parts if part[0] == "input_references"] == [
        ("input_references", "subject.mp4", "video/mp4", MP4),
        ("input_references", "background.mov", "video/quicktime", MOV),
        ("input_references", "frame.png", "image/png", PNG),
    ]
    fields = {name: body.decode() for name, filename, _, body in parts if filename is None}
    assert fields["model"] == MODEL
    assert fields["seconds"] == str(SECONDS)
    assert json.loads(fields["extra_params"]) == {"task": "ref2va", "duration": 5.0}
    assert fields["width"] == "1344" and fields["height"] == "768"
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * SECONDS)


async def test_a_single_input_reference_is_unchanged(installed, gateway):
    response = await _create(FORM, [("input_reference", ("frame.png", PNG, "image/png"))])

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    files = [part for part in _parts(sent) if part[1] is not None]
    assert [(name, body) for name, _, _, body in files] == [("input_reference", PNG)]
    assert not [part for part in _parts(sent) if part[0] == "input_references"]
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * SECONDS)


# --- creates the backend would accept and then fail ----------------------------


async def test_text_to_video_without_aspect_ratio_is_refused_unbilled(installed, gateway):
    response = await _create({key: value for key, value in FORM.items() if key != "aspect_ratio"})

    assert response.status_code == 400, response.text
    assert "aspect_ratio is required" in response.text
    assert gateway.backend.requests == []
    await asyncio.sleep(0.2)
    assert gateway.capture.costs == []


async def test_seconds_below_the_minimum_are_refused_unbilled(installed, gateway):
    response = await _create({**FORM, "seconds": "3"})

    assert response.status_code == 400, response.text
    assert "seconds must be at least 4" in response.text
    assert gateway.backend.requests == []
    await asyncio.sleep(0.2)
    assert gateway.capture.costs == []


async def test_a_reference_needs_no_aspect_ratio(installed, gateway):
    form = {key: value for key, value in FORM.items() if key != "aspect_ratio"}
    response = await _create(form, [("input_reference", ("frame.png", PNG, "image/png"))])

    assert response.status_code == 200, response.text
    assert len(gateway.backend.requests) == 1


def test_refusal_rules():
    assert videos.refusal({"seconds": "4", "aspect_ratio": "1:1"}) is None
    assert videos.refusal({"aspect_ratio": "1:1"}) is None
    assert videos.refusal({"seconds": 3.9, "aspect_ratio": "1:1"}) == "seconds must be at least 4"
    assert videos.refusal({"seconds": "abc", "aspect_ratio": "1:1"}) is None
    assert "aspect_ratio is required" in (videos.refusal({"seconds": "5"}) or "")
    assert "aspect_ratio is required" in (videos.refusal({"seconds": "5", "aspect_ratio": "", "input_references": []}) or "")
    assert videos.refusal({"seconds": "5", "image_reference": "{}"}) is None


def _transform(params: dict):
    return HostedVLLMVideoConfig().transform_video_create_request(
        model=MODEL,
        prompt="p",
        api_base="https://video-backend.invalid/v1/videos",
        video_create_optional_request_params=params,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )


def test_transform_without_file_references_matches_upstream(installed):
    params = {"seconds": "5", "input_references": json.dumps([{"image_url": "https://example.com/a.png"}])}
    original = HostedVLLMVideoConfig.transform_video_create_request.__wrapped__

    assert _transform(dict(params)) == original(
        HostedVLLMVideoConfig(),
        MODEL,
        "p",
        "https://video-backend.invalid/v1/videos",
        dict(params),
        GenericLiteLLMParams(),
        {},
    )


def test_transform_keeps_order_names_and_types_of_mixed_references(installed):
    params = {
        "seconds": "5",
        "input_references": [
            videos.ReferenceUpload(MP4, "subject.mp4", "video/mp4"),
            ("frame.png", PNG, "image/png"),
            b"raw-bytes",
            "kept-as-a-field",
        ],
    }

    data, files, _ = _transform(params)

    assert files == (
        ("input_references", ("subject.mp4", MP4, "video/mp4")),
        ("input_references", ("frame.png", PNG, "image/png")),
        ("input_references", ("input_references_2", b"raw-bytes", "application/octet-stream")),
    )
    assert data["input_references"] == ["kept-as-a-field"]
    assert data["seconds"] == "5"
    assert "input_references" in params, "the caller's params must not be mutated"


def test_reference_upload_survives_a_deep_copy_and_never_prints_its_bytes():
    upload = videos.ReferenceUpload(MP4, "subject.mp4", "video/mp4")

    clone = copy.deepcopy(upload)
    assert (clone.getvalue(), clone.name, clone.content_type) == (MP4, "subject.mp4", "video/mp4")
    assert repr(upload) == f"ReferenceUpload(filename='subject.mp4', content_type='video/mp4', size={len(MP4)})"
    assert str(upload) == repr(upload)


# --- wiring ------------------------------------------------------------------


def test_install_is_idempotent_and_asserted(installed):
    handler = handler_module.BaseLLMHTTPHandler.video_generation_handler
    videos.install_on_import()

    assert handler_module.BaseLLMHTTPHandler.video_generation_handler is handler
    videos.assert_installed()


def test_assert_installed_refuses_a_missing_patch(installed, monkeypatch):
    current = endpoints_module.read_request_body
    monkeypatch.setattr(endpoints_module, "read_request_body", current.__wrapped__)

    with pytest.raises(RuntimeError, match="video endpoint input_references"):
        videos.assert_installed()
