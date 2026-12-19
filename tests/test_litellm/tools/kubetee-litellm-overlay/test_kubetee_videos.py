# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Video create on the proxy: deployment pricing is billed, repeated input_references are sent as files;
the download keeps the headers the gateway set.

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

# As sitecustomize does in the image: the download routes are wrapped on the
# module router before proxy_server copies them into the app (include_router).
videos.install_content_headers(endpoints_module)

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


class HeaderHook(CustomLogger):
    """A response-header callback, as kubetee_attestation's evidence and proof headers are."""

    async def async_post_call_response_headers_hook(
        self, data, user_api_key_dict, response, request_headers=None, litellm_call_info=None
    ):
        return {"X-KubeTEE-Unit-Evidence": f"for {data.get('video_id', 'create')}"}


HEADER_HOOK = HeaderHook()


class FakeBackend:
    """vLLM-Omni's create answer; records every request the gateway sends.

    Like ``video_response_from_request`` at the deployed vLLM-Omni commit, the
    answer echoes the request's ``seconds``, or "4" when it has none, whatever
    length ``extra_params`` or ``num_frames`` asked the pipeline for.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if request.method == "GET" and request.url.path.endswith("/content"):
            return httpx.Response(200, content=MP4, headers={"content-type": "video/mp4"})
        fields = {name: body.decode() for name, filename, _, body in _parts(request) if filename is None}
        return httpx.Response(
            200,
            json={
                "id": "video_backend_1",
                "object": "video",
                "status": "queued",
                "model": MODEL,
                "seconds": fields.get("seconds") or "4",
                "created_at": 1,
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
EXTRA = {"extra_params": json.dumps({"task": "ref2va", "duration": 5.0}), "size": "1344x768"}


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
    assert fields["size"] == "1344x768"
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
    # Wait for this call's own success log, so it cannot land in the next test's capture.
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * SECONDS)


def test_refusal_rules():
    assert videos.refusal({"seconds": "4", "aspect_ratio": "1:1"}) is None
    assert videos.refusal({"seconds": 8, "aspect_ratio": "1:1"}) is None
    assert videos.refusal({"seconds": 3.9, "aspect_ratio": "1:1"}) == "seconds must be at least 4"
    assert "aspect_ratio is required" in (videos.refusal({"seconds": "5"}) or "")
    assert "aspect_ratio is required" in (videos.refusal({"seconds": "5", "aspect_ratio": "", "input_references": []}) or "")
    assert videos.refusal({"seconds": "5", "image_reference": "{}"}) is None


# --- the billed length is the generated length --------------------------------
#
# vLLM-Omni bills nothing itself: the gateway charges at create for the echoed
# ``seconds`` ("4" when absent). MiniMax H3 takes its length from
# extra_params.target.duration_seconds, extra_params.duration_seconds,
# extra_params.duration (which replaces the one ``seconds`` sets), num_frames,
# then its own default (209 frames, 8.7 s; 124 for Ref2VA), and makes
# num_outputs_per_prompt clips.

T2V = {"seconds": "8", "aspect_ratio": "16:9"}


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({"aspect_ratio": "16:9"}, "seconds is required"),
        ({"aspect_ratio": "16:9", "extra_params": {"duration": 15}}, "seconds is required"),
        ({**T2V, "seconds": "abc"}, "seconds must be a whole number"),
        ({**T2V, "seconds": "4.5"}, "seconds must be a whole number"),
        ({**T2V, "seconds": 8.0}, "seconds must be a whole number"),
        ({**T2V, "seconds": True}, "seconds must be a whole number"),
        ({**T2V, "seconds": " 8"}, "seconds must be a whole number"),
        ({**T2V, "extra_params": {"duration": 15}}, "extra_params.duration (15) must equal seconds (8)"),
        ({**T2V, "extra_params": json.dumps({"duration": 15.0})}, "extra_params.duration (15.0) must equal seconds"),
        ({**T2V, "extra_params": {"duration": None}}, "extra_params.duration (None) must equal seconds"),
        ({**T2V, "extra_params": {"duration": True}}, "extra_params.duration (True) must equal seconds"),
        ({**T2V, "extra_params": {"duration": "15"}}, "extra_params.duration ('15') must equal seconds"),
        ({**T2V, "extra_params": {"duration_seconds": 15}}, "extra_params.duration_seconds (15) must equal"),
        ({**T2V, "extra_params": {"seconds": 15}}, "extra_params.seconds (15) must equal"),
        (
            {**T2V, "extra_params": {"duration": 8, "target": {"duration_seconds": 15}}},
            "extra_params.target.duration_seconds (15) must equal",
        ),
        ({**T2V, "extra_params": {"target": "15s"}}, "extra_params.target must be an object"),
        ({**T2V, "extra_params": {"num_frames": 360}}, "extra_params.num_frames is not accepted"),
        ({**T2V, "extra_params": "not json"}, "extra_params must be a JSON object"),
        ({**T2V, "extra_params": "[8]"}, "extra_params must be a JSON object"),
        ({**T2V, "num_frames": 360}, "num_frames is not accepted"),
        ({**T2V, "num_frames": "360"}, "num_frames is not accepted"),
        ({**T2V, "num_outputs_per_prompt": 10}, "num_outputs_per_prompt must be 1"),
        ({**T2V, "num_outputs_per_prompt": "2"}, "num_outputs_per_prompt must be 1"),
        ({**T2V, "num_outputs_per_prompt": 0}, "num_outputs_per_prompt must be 1"),
        ({**T2V, "num_outputs_per_prompt": True}, "num_outputs_per_prompt must be 1"),
    ],
)
def test_a_length_the_bill_does_not_match_is_refused(params, reason):
    assert reason in (videos.refusal(params) or "")


@pytest.mark.parametrize(
    "params",
    [
        T2V,
        {**T2V, "seconds": 8},
        {**T2V, "seconds": "15"},
        {**T2V, "extra_params": {"duration": 8}},
        {**T2V, "extra_params": {"duration": 8.0, "duration_seconds": "8"}},
        {**T2V, "extra_params": json.dumps({"task": "t2va", "duration": 8.0, "seed": 7})},
        {**T2V, "extra_params": {"target": {"duration_seconds": 8}}},
        {**T2V, "extra_params": {"target": {"frame_indices": [0, -1]}}},
        {**T2V, "extra_params": ""},
        {**T2V, "num_outputs_per_prompt": 1},
        {**T2V, "num_outputs_per_prompt": "1"},
    ],
)
def test_a_length_the_bill_matches_is_sent(params):
    assert videos.refusal(params) is None


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        ({**T2V, "seconds": "16"}, "seconds must be at most 15; longer clips need extra_params.long_video=true"),
        ({**T2V, "seconds": "30"}, "seconds must be at most 15"),
        ({**T2V, "seconds": "31", "extra_params": {"long_video": True}}, "at most 30 for this long-video"),
        (
            {**T2V, "seconds": "31", "extra_params": {"long_video": True, "long_video_mode": "full"}},
            "at most 30 for this long-video",
        ),
        (
            {"seconds": "31", "image_reference": "{}", "extra_params": {"long_video": True, "task": "fl2va"}},
            "at most 30 for this long-video",
        ),
        (
            {"seconds": "301", "video_reference": "{}", "extra_params": {"long_video": True}},
            "at most 300 for this long-video",
        ),
        (
            {"seconds": "301", "video_reference": "{}", "extra_params": {"long_video": True, "long_video_mode": "continuation"}},
            "at most 300 for this long-video",
        ),
        ({**T2V, "extra_params": {"long_video": "true"}}, "extra_params.long_video must be true or false"),
        ({**T2V, "extra_params": {"long_video": True, "long_video_mode": "windowed"}}, "long_video_mode must be full or"),
        (
            {"seconds": "30", "video_reference": "{}", "extra_params": {"long_video": True, "duration": 300}},
            "extra_params.duration (300) must equal seconds (30)",
        ),
    ],
)
def test_a_long_video_beyond_the_backend_limit_is_refused(params, reason):
    assert reason in (videos.refusal(params) or "")


@pytest.mark.parametrize(
    "params",
    [
        {**T2V, "seconds": "30", "extra_params": {"long_video": True}},
        {**T2V, "seconds": "30", "extra_params": {"long_video": True, "long_video_mode": "full", "duration": 30}},
        {"seconds": "300", "video_reference": "{}", "extra_params": {"long_video": True}},
        {"seconds": "300", "input_references": [b"clip"], "extra_params": {"long_video": True, "task": "ref2va"}},
        {"seconds": "120", "audio_reference": "{}", "extra_params": {"long_video": True, "long_video_mode": "continuation"}},
        {**T2V, "extra_params": {"long_video": False}},
    ],
)
def test_a_long_video_within_the_backend_limit_is_sent(params):
    assert videos.refusal(params) is None


@pytest.mark.parametrize(
    "params",
    [
        {**T2V, "size": "2560x1440"},
        {**T2V, "size": "1440x2560"},
        {**T2V, "size": "2591x1471"},  # the backend floors it to 2560x1440
        {**T2V, "size": "1280x720"},
        {**T2V, "size": "32x32"},
        {**T2V, "extra_params": {"target": {"duration_seconds": 8, "frame_index": 0}}},
        {**T2V, "extra_params": {"continue_from": "video_abc"}},
        {"seconds": "8", "size": "1280x720", "video_reference": "{}", "extra_params": {"continue_from": "video_abc"}},
    ],
)
def test_an_output_within_2k_is_sent(params):
    assert videos.refusal(params) is None


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        # the cap, on the one size the backend uses, after its 32-pixel flooring
        ({**T2V, "size": "2592x1440"}, "size 2592x1440 is above the 2K output limit"),
        ({**T2V, "size": "2560x1472"}, "size 2560x1472 is above the 2K output limit"),
        ({**T2V, "size": "1472x2560"}, "size 1472x2560 is above the 2K output limit"),
        ({**T2V, "size": "2048x2048"}, "size 2048x2048 is above the 2K output limit"),
        ({**T2V, "size": "4096x4096"}, "is above the 2K output limit"),
        ({**T2V, "size": "1280*720"}, "size must be WIDTHxHEIGHT"),
        ({**T2V, "size": 1280}, "size must be WIDTHxHEIGHT"),
        # a lone edge, a pair, and conflicting places at the top level
        ({**T2V, "width": 4096}, "width is not accepted"),
        ({**T2V, "height": 4096}, "height is not accepted"),
        ({**T2V, "width": 1280, "height": 720}, "width is not accepted"),
        ({**T2V, "size": "1280x720", "width": 4096, "height": 4096}, "width is not accepted"),
        ({**T2V, "short_edge": 768}, "short_edge is not accepted"),
        ({**T2V, "resolution": "2k"}, "resolution is not accepted"),
        ({**T2V, "video_params": {"width": 4096, "height": 4096}}, "video_params is not accepted"),
        ({**T2V, "canvas": "4096x4096"}, "canvas is not accepted"),
        # every dimension key in extra_params, which override the top level
        ({**T2V, "size": "1280x720", "extra_params": {"size": "1280x720"}}, "extra_params.size is not accepted"),
        ({**T2V, "extra_params": {"width": 4096}}, "extra_params.width is not accepted"),
        ({**T2V, "extra_params": {"height": 4096}}, "extra_params.height is not accepted"),
        ({**T2V, "extra_params": {"short_edge": 1440}}, "extra_params.short_edge is not accepted"),
        ({**T2V, "extra_params": {"aspect_ratio": "21:9"}}, "extra_params.aspect_ratio is not accepted"),
        ({**T2V, "extra_params": {"resolution": "2k"}}, "extra_params.resolution is not accepted"),
        ({**T2V, "extra_params": {"canvas": [4096, 4096]}}, "extra_params.canvas is not accepted"),
        ({**T2V, "extra_params": {"latent_upscale": 2}}, "extra_params.latent_upscale is not accepted"),
        (
            {**T2V, "extra_params": {"latent_upscale": {"width": 4096, "height": 4096}}},
            "extra_params.latent_upscale is not accepted",
        ),
        ({**T2V, "extra_params": {"latent_upscale": False}}, "extra_params.latent_upscale is not accepted"),
        ({**T2V, "extra_params": {"regenerate": True}}, "extra_params.regenerate is not accepted"),
        # and nested under target
        ({**T2V, "extra_params": {"target": {"short_edge": 1440}}}, "extra_params.target.short_edge is not accepted"),
        ({**T2V, "extra_params": {"target": {"aspect_ratio": "21:9"}}}, "extra_params.target.aspect_ratio is not"),
        ({**T2V, "extra_params": {"target": {"width": 4096}}}, "extra_params.target.width is not accepted"),
        ({**T2V, "extra_params": {"target": {"height": 4096}}}, "extra_params.target.height is not accepted"),
        ({**T2V, "extra_params": {"target": {"size": "4096x4096"}}}, "extra_params.target.size is not accepted"),
        ({**T2V, "extra_params": {"target": {"resolution": "4k"}}}, "extra_params.target.resolution is not"),
        ({**T2V, "extra_params": {"target": {"canvas": "4096x4096"}}}, "extra_params.target.canvas is not"),
        ({**T2V, "extra_params": json.dumps({"target": {"short_edge": 1440}})}, "extra_params.target.short_edge"),
        # a continuation that would keep an unseen source canvas
        (
            {"seconds": "8", "video_reference": "{}", "extra_params": {"continue_from": "video_abc"}},
            "a continue_from request must name its size or aspect_ratio",
        ),
    ],
)
def test_an_output_above_2k_or_sized_elsewhere_is_refused(params, reason):
    assert reason in (videos.refusal(params) or "")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"width": "4096"}, "width is not accepted"),
        ({"height": "4096"}, "height is not accepted"),
        ({"extra_params": json.dumps({"target": {"short_edge": 1440}})}, "extra_params.target.short_edge is not"),
        ({"extra_params": json.dumps({"latent_upscale": {"megapixels": 16}})}, "extra_params.latent_upscale is not"),
    ],
)
async def test_a_size_given_elsewhere_is_refused_unbilled(installed, gateway, change, reason):
    await _refused_unbilled(gateway, await _create({**FORM, **change}), reason)


async def test_a_size_above_2k_is_refused_unbilled(installed, gateway):
    await _refused_unbilled(gateway, await _create({**FORM, "size": "4096x4096"}), "is above the 2K output limit")


async def test_a_2k_size_is_sent_and_billed_for_seconds(installed, gateway):
    response = await _create({**FORM, "size": "1440x2560"})

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    fields = {name: body.decode() for name, filename, _, body in _parts(sent) if filename is None}
    assert fields["size"] == "1440x2560"
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * SECONDS)


async def test_without_the_refusal_a_15_second_clip_is_billed_4_seconds(upstream, gateway):
    videos.install_handler(handler_module)  # price the call; the create transform stays upstream's
    form = {key: value for key, value in FORM.items() if key != "seconds"}
    response = await _create({**form, "extra_params": json.dumps({"duration": 15})})

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    fields = {name: body.decode() for name, filename, _, body in _parts(sent) if filename is None}
    assert "seconds" not in fields
    assert json.loads(fields["extra_params"]) == {"duration": 15}
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * 4)


async def _refused_unbilled(gateway, response: httpx.Response, reason: str) -> None:
    assert response.status_code == 400, response.text
    assert reason in response.text
    assert gateway.backend.requests == []
    await asyncio.sleep(0.2)
    assert gateway.capture.costs == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"seconds": None}, "seconds is required"),
        ({"seconds": None, "extra_params": json.dumps({"duration": 15})}, "seconds is required"),
        ({"seconds": "4", "extra_params": json.dumps({"duration": 15})}, "extra_params.duration (15) must equal seconds (4)"),
        (
            {"extra_params": json.dumps({"target": {"duration_seconds": 15}})},
            "extra_params.target.duration_seconds (15) must equal seconds (5)",
        ),
        ({"num_frames": "360"}, "num_frames is not accepted"),
        ({"num_outputs_per_prompt": "10"}, "num_outputs_per_prompt must be 1"),
        ({"seconds": "30"}, "seconds must be at most 15"),
        ({"seconds": "31", "extra_params": json.dumps({"long_video": True})}, "at most 30 for this long-video"),
    ],
)
async def test_a_mismatched_length_is_refused_unbilled(installed, gateway, change, reason):
    form = {key: value for key, value in {**FORM, **change}.items() if value is not None}

    await _refused_unbilled(gateway, await _create(form), reason)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"seconds": None}, "seconds is required"),
        ({"seconds": None, "extra_params": {"duration": 15}}, "seconds is required"),
        ({"seconds": "4", "extra_params": {"duration": 15}}, "extra_params.duration (15) must equal seconds (4)"),
        ({"seconds": "4", "extra_body": {"extra_params": {"duration": 15}}}, "extra_params.duration (15) must equal"),
        ({"seconds": "4", "extra_body": {"num_frames": 360}}, "num_frames is not accepted"),
        ({"seconds": "4", "num_outputs_per_prompt": 10}, "num_outputs_per_prompt must be 1"),
        ({"seconds": 30}, "seconds must be at most 15"),
    ],
)
async def test_a_json_body_is_checked_the_same_way(installed, gateway, change, reason):
    body = {key: value for key, value in {**FORM, **change}.items() if value is not None}
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        response = await client.post("/v1/videos", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})

    await _refused_unbilled(gateway, response, reason)


# --- one output per create, whatever key or place asks for more ----------------

OUTPUT_KEYS = ("num_outputs_per_prompt", "num_outputs", "n", "num_videos", "video_count", "batch_size")


async def _post_json(body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.post("/v1/videos", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"})


async def test_the_production_probe_with_a_string_extra_params_count_is_refused_unbilled(installed, gateway):
    # kubetee.23 answered this exact body with 200 and charged one clip.
    response = await _post_json(
        {
            "model": "minimaxai/minimax-h3-tee",
            "prompt": "a cat on a couch",
            "aspect_ratio": "16:9",
            "seconds": "4",
            "extra_params": '{"num_outputs_per_prompt": 3}',
        }
    )

    await _refused_unbilled(gateway, response, "extra_params.num_outputs_per_prompt must be 1")


@pytest.mark.parametrize("key", OUTPUT_KEYS)
@pytest.mark.parametrize(
    ("place", "wrap"),
    [
        ("", lambda key, value: {key: value}),
        ("extra_params.", lambda key, value: {"extra_params": {key: value}}),
        ("extra_params.", lambda key, value: {"extra_params": json.dumps({key: value})}),
        ("extra_params.target.", lambda key, value: {"extra_params": {"target": {key: value}}}),
        ("extra_params.target.", lambda key, value: {"extra_params": json.dumps({"target": {key: value}})}),
    ],
)
@pytest.mark.parametrize("value", [3, "3", 10, 0, 2.0, True, None, "two"])
def test_an_output_count_other_than_1_is_refused_everywhere(key, place, wrap, value):
    params = {**T2V, **wrap(key, value)}
    if place == "" and value is None:
        # LiteLLM drops a None top-level parameter before it reaches the request.
        assert videos.refusal(params) is None
        return
    assert f"{place}{key} must be 1: each create makes and bills one video" in (videos.refusal(params) or "")


@pytest.mark.parametrize("key", OUTPUT_KEYS)
@pytest.mark.parametrize("value", [1, "1", 1.0])
def test_an_output_count_of_1_is_sent(key, value):
    assert videos.refusal({**T2V, key: value}) is None
    assert videos.refusal({**T2V, "extra_params": {key: value}}) is None
    assert videos.refusal({**T2V, "extra_params": json.dumps({"target": {key: value}})}) is None


@pytest.mark.parametrize(
    "change",
    [
        {"num_outputs_per_prompt": "3"},
        {"extra_params": json.dumps({"num_outputs_per_prompt": 3})},
        {"extra_params": json.dumps({"n": 2})},
        {"extra_params": json.dumps({"target": {"num_videos": 4}})},
    ],
)
async def test_a_multipart_output_count_is_refused_unbilled(installed, gateway, change):
    await _refused_unbilled(gateway, await _create({**FORM, **change}), "must be 1: each create makes and bills one video")


@pytest.mark.parametrize(
    "body",
    [
        {"n": 3},
        {"extra_body": {"num_videos": 3}},
        {"extra_body": {"extra_params": {"batch_size": 3}}},
    ],
)
async def test_a_json_body_output_count_is_refused_unbilled(installed, gateway, body):
    await _refused_unbilled(gateway, await _post_json({**FORM, **body}), "must be 1: each create makes and bills one video")


async def test_an_agreeing_duration_is_sent_and_billed_for_seconds(installed, gateway):
    response = await _create({**FORM, "seconds": "6", "extra_params": json.dumps({"task": "t2va", "duration": 6.0})})

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    fields = {name: body.decode() for name, filename, _, body in _parts(sent) if filename is None}
    assert fields["seconds"] == "6"
    assert json.loads(fields["extra_params"]) == {"task": "t2va", "duration": 6.0}
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * 6)


async def test_a_long_text_to_video_is_billed_for_its_30_seconds(installed, gateway):
    response = await _create({**FORM, "seconds": "30", "extra_params": json.dumps({"long_video": True})})

    assert response.status_code == 200, response.text
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * 30)


async def test_a_long_reference_continuation_is_billed_for_its_300_seconds(installed, gateway):
    form = {key: value for key, value in FORM.items() if key != "aspect_ratio"}
    response = await _create(
        {**form, "seconds": "300", "extra_params": json.dumps({"task": "ref2va", "long_video": True})},
        [("input_references", ("subject.mp4", MP4, "video/mp4"))],
    )

    assert response.status_code == 200, response.text
    (sent,) = gateway.backend.requests
    assert [part[1] for part in _parts(sent) if part[0] == "input_references"] == ["subject.mp4"]
    assert await _logged_cost(gateway.capture) == pytest.approx(RATE * 300)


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


# --- download headers --------------------------------------------------------


async def _download(path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
        return await client.get(path, headers={"Authorization": f"Bearer {MASTER_KEY}"})


def _app_content_route(path: str):
    return next(route for route in proxy_server.app.routes if getattr(route, "path", None) == path)


async def _created_video_id(gateway) -> str:
    created = await _create(FORM)
    assert created.status_code == 200, created.text
    assert created.headers["x-kubetee-unit-evidence"] == "for create"
    return created.json()["id"]


@pytest.mark.parametrize("prefix", ["/v1", ""])
async def test_the_download_carries_the_gateway_headers(installed, gateway, monkeypatch, prefix):
    monkeypatch.setattr(litellm, "callbacks", [gateway.capture, HEADER_HOOK])
    video_id = await _created_video_id(gateway)

    response = await _download(f"{prefix}/videos/{video_id}/content")

    assert response.status_code == 200, response.text
    assert response.content == MP4
    # The download's own headers are kept ...
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["content-length"] == str(len(MP4))
    assert response.headers["content-disposition"] == f"attachment; filename=video_{video_id}.mp4"
    # ... and every header the gateway set on the injected response is added, once.
    assert response.headers.get_list("x-kubetee-unit-evidence") == [f"for {video_id}"]
    assert response.headers.get_list("x-litellm-call-id") != []
    assert len(response.headers.get_list("content-type")) == 1


async def test_upstream_download_drops_the_gateway_headers(installed, gateway, monkeypatch):
    """Upstream's video_content returns its own Response, so FastAPI drops the injected headers.

    When this fails after a base bump, upstream keeps the headers itself (it no
    longer returns its own Response, or merges them): drop patch 4 of kubetee_videos.
    """
    monkeypatch.setattr(litellm, "callbacks", [gateway.capture, HEADER_HOOK])
    video_id = await _created_video_id(gateway)
    route = _app_content_route("/v1/videos/{video_id}/content")
    monkeypatch.setattr(route.dependant, "call", route.endpoint.__wrapped__)

    response = await _download(f"/v1/videos/{video_id}/content")

    assert response.status_code == 200, response.text
    assert response.content == MP4
    assert response.headers["content-type"] == "video/mp4"
    assert "x-kubetee-unit-evidence" not in response.headers
    assert "x-litellm-call-id" not in response.headers


def test_injected_headers_never_replace_the_downloads_own():
    from starlette.responses import Response

    returned = Response(content=MP4, media_type="video/mp4", headers={"Content-Disposition": "attachment"})
    injected = Response()
    injected.headers.update({"content-type": "application/json", "content-disposition": "inline", "x-a": "1"})
    injected.headers.append("content-length", "0")
    injected.headers.append("x-b", "1")
    injected.headers.append("x-b", "2")

    assert videos.with_injected_headers(returned, injected) is returned
    assert returned.headers["content-type"] == "video/mp4"
    assert returned.headers.getlist("content-length") == [str(len(MP4))]
    assert returned.headers.getlist("content-disposition") == ["attachment"]
    assert returned.headers["x-a"] == "1"
    assert returned.headers.getlist("x-b") == ["1", "2"]
    # Anything other than a returned Response is left to FastAPI.
    assert videos.with_injected_headers(MP4, injected) == MP4
    assert videos.with_injected_headers(returned, None) is returned


# --- wiring ------------------------------------------------------------------


def test_install_is_idempotent_and_asserted(installed):
    handler = handler_module.BaseLLMHTTPHandler.video_generation_handler
    videos.install_on_import()

    assert handler_module.BaseLLMHTTPHandler.video_generation_handler is handler
    videos.assert_installed()


def test_the_download_routes_share_one_wrapper_with_upstreams_signature(installed):
    import inspect

    module_routes = [route for route in endpoints_module.router.routes if route.path in videos.CONTENT_PATHS]
    app_routes = [_app_content_route(path) for path in videos.CONTENT_PATHS]
    assert len(module_routes) == 2
    wrapper = module_routes[0].endpoint
    videos.install_endpoints(endpoints_module)
    videos.install_content_headers(endpoints_module)

    assert {id(route.endpoint) for route in module_routes + app_routes} == {id(wrapper)}
    assert all(route.dependant.call is wrapper for route in app_routes)
    assert inspect.signature(wrapper) == inspect.signature(wrapper.__wrapped__)
    assert wrapper.__wrapped__ is endpoints_module.video_content


async def test_a_proxy_loaded_before_the_hook_is_patched_in_place(installed, gateway, monkeypatch):
    """A process that imported the proxy first (kubetee_attestation does) holds the app's route copies."""
    for path in videos.CONTENT_PATHS:
        route = _app_content_route(path)
        monkeypatch.setattr(route, "endpoint", route.endpoint.__wrapped__)
        monkeypatch.setattr(route.dependant, "call", route.endpoint)
    with pytest.raises(RuntimeError, match="video download response headers"):
        videos.assert_installed()

    videos.install_content_headers(endpoints_module)

    videos.assert_installed()
    monkeypatch.setattr(litellm, "callbacks", [gateway.capture, HEADER_HOOK])
    video_id = await _created_video_id(gateway)
    response = await _download(f"/videos/{video_id}/content")
    assert response.status_code == 200, response.text
    assert response.content == MP4
    assert response.headers.get_list("x-kubetee-unit-evidence") == [f"for {video_id}"]


def test_the_ci_smoke_order_is_asserted_in_a_fresh_interpreter():
    """build-litellm-overlay.yaml's smoke step imports kubetee_attestation (and so the proxy) before sitecustomize."""
    import os
    import subprocess

    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import kubetee_attestation, sitecustomize, kubetee_videos; "
        "kubetee_videos.assert_installed(); print('download headers asserted')"
    )
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    done = subprocess.run(
        [sys.executable, "-c", code, str(OVERLAY)], capture_output=True, text=True, env=env, timeout=300
    )
    assert done.returncode == 0, done.stderr[-4000:]
    assert "download headers asserted" in done.stdout


def test_assert_installed_refuses_a_missing_download_patch(installed, monkeypatch):
    route = _app_content_route("/videos/{video_id}/content")
    monkeypatch.setattr(route, "endpoint", route.endpoint.__wrapped__)

    with pytest.raises(RuntimeError, match="video download response headers"):
        videos.assert_installed()


def test_assert_installed_refuses_a_moved_download_route(installed, monkeypatch):
    route = _app_content_route("/videos/{video_id}/content")
    monkeypatch.setattr(route, "path", "/videos/{video_id}/download")

    with pytest.raises(RuntimeError, match="video download routes are"):
        videos.assert_installed()


def test_assert_installed_refuses_a_missing_patch(installed, monkeypatch):
    current = endpoints_module.read_request_body
    monkeypatch.setattr(endpoints_module, "read_request_body", current.__wrapped__)

    with pytest.raises(RuntimeError, match="video endpoint input_references"):
        videos.assert_installed()
