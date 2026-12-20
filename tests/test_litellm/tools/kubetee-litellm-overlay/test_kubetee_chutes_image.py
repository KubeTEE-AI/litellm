# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The ``kubetee_chutes_image`` provider: Chutes image chutes behind the OpenAI image routes.

Every upstream answer comes from an ``httpx.MockTransport`` given to the handler: nothing here
reaches Chutes. The calls go through LiteLLM's own ``aimage_generation`` / ``aimage_edit``
dispatch (and the Router for a row), so the provider registration, the optional parameters LiteLLM
hands a custom provider and the per-image price are those of the pinned base.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

OVERLAY = Path(__file__).resolve().parents[4] / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_chutes_image as chutes_image  # noqa: E402
import redpill_tee  # noqa: E402

import litellm  # noqa: E402

GENERATE = "https://vonkaiser-qwen-image-tee.chutes.ai/generate"
EDIT = "https://vonkaiser-qwen-image-edit-2511.chutes.ai/generate"
KEY = "test-chutes-key"
JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-bytes" * 8 + b"\xff\xd9"
PROMPT = "a lighthouse on a cliff at dusk, secret-prompt-marker"


class Upstream:
    """Records what the handler sent and answers with the configured response."""

    def __init__(self, status: int = 200, content: bytes = JPEG, content_type: str = "image/jpeg",
                 error: Exception | None = None) -> None:
        self.status, self.content, self.content_type, self.error = status, content, content_type, error
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status, content=self.content, headers={"content-type": self.content_type})

    @property
    def body(self) -> dict:
        assert len(self.requests) == 1, self.requests
        return json.loads(self.requests[0].content)


@pytest.fixture(autouse=True)
def registered():
    chutes_image.register()
    yield


@pytest.fixture
def upstream(monkeypatch):
    def install(**kwargs) -> Upstream:
        fake = Upstream(**kwargs)
        monkeypatch.setattr(chutes_image.chutes_image_handler, "transport", httpx.MockTransport(fake))
        return fake
    return install


async def generate(**kwargs):
    params = {"model": "kubetee_chutes_image/qwen-image-tee", "prompt": PROMPT, "api_base": GENERATE, "api_key": KEY}
    params.update(kwargs)
    return await litellm.aimage_generation(**params)


async def edit(images, **kwargs):
    params = {"model": "kubetee_chutes_image/qwen-image-edit-2511-tee", "prompt": PROMPT, "api_base": EDIT,
              "api_key": KEY, "image": images}
    params.update(kwargs)
    return await litellm.aimage_edit(**params)


def upload(data: bytes, name: str = "in.png") -> io.BytesIO:
    buffer = io.BytesIO(data)
    buffer.name = name
    return buffer


# ---------------------------------------------------------------------------- registration


def test_provider_is_registered_with_this_handler():
    chutes_image.assert_installed()
    entries = [item for item in litellm.custom_provider_map if item["provider"] == chutes_image.PROVIDER]
    assert len(entries) == 1 and entries[0]["custom_handler"] is chutes_image.chutes_image_handler
    chutes_image.register()  # idempotent
    assert [item["provider"] for item in litellm.custom_provider_map].count(chutes_image.PROVIDER) == 1


def test_assert_installed_fails_when_the_map_was_replaced(monkeypatch):
    monkeypatch.setattr(litellm, "custom_provider_map", [])
    with pytest.raises(RuntimeError, match="not registered"):
        chutes_image.assert_installed()


def test_sitecustomize_registers_from_an_after_import_hook():
    # Importing the module must not import LiteLLM: sitecustomize runs it at interpreter start.
    assert "\nimport litellm" not in (OVERLAY / "kubetee_chutes_image.py").read_text()
    source = (OVERLAY / "sitecustomize.py").read_text()
    assert "\nkubetee_chutes_image.install_on_import()\n" in source
    assert "kubetee_chutes_image.assert_installed()" in (OVERLAY / "kubetee-entrypoint.sh").read_text()
    assert "kubetee_chutes_image.py" in (OVERLAY / "Dockerfile").read_text()


# ---------------------------------------------------------------------------- generation


@pytest.mark.asyncio
async def test_generation_maps_the_request_and_returns_b64_json(upstream):
    fake = upstream()
    response = await generate(size="1024x768", seed=42, negative_prompt="blurry", num_inference_steps=30,
                              true_cfg_scale=4)
    request = fake.requests[0]
    assert str(request.url) == GENERATE and request.method == "POST"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["content-type"] == "application/json"
    assert fake.body == {"prompt": PROMPT, "width": 1024, "height": 768, "seed": 42, "negative_prompt": "blurry",
                         "num_inference_steps": 30, "true_cfg_scale": 4.0}
    assert len(response.data) == 1
    assert base64.b64decode(response.data[0].b64_json) == JPEG
    assert response.data[0].url is None


@pytest.mark.asyncio
async def test_generation_sends_only_the_prompt_when_nothing_else_is_asked(upstream):
    fake = upstream()
    await generate()
    assert fake.body == {"prompt": PROMPT}


@pytest.mark.asyncio
async def test_generation_reads_extra_body(upstream):
    fake = upstream()
    await generate(extra_body={"seed": 7, "negative_prompt": "text"})
    assert fake.body["seed"] == 7 and fake.body["negative_prompt"] == "text"


@pytest.mark.parametrize(("size", "expected"), [
    ("128x2048", {"width": 128, "height": 2048}),
    ("2048x128", {"width": 2048, "height": 128}),
    ("auto", {}),
])
@pytest.mark.asyncio
async def test_size_maps_to_width_and_height_within_bounds(upstream, size, expected):
    fake = upstream()
    await generate(size=size)
    assert {key: fake.body[key] for key in ("width", "height") if key in fake.body} == expected


@pytest.mark.parametrize("size", ["127x1024", "1024x2049", "4096x4096", "1024", "1024X1024", "big", "1024x768x2"])
@pytest.mark.asyncio
async def test_size_outside_bounds_or_shape_is_a_400_and_nothing_is_sent(upstream, size):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError) as refused:
        await generate(size=size)
    assert refused.value.status_code == 400 and "size" in str(refused.value)
    assert fake.requests == []


@pytest.mark.parametrize(("field", "value"), [
    ("num_inference_steps", 4), ("num_inference_steps", 76), ("true_cfg_scale", 10.5), ("true_cfg_scale", -1),
    ("seed", -1), ("seed", "x"), ("negative_prompt", 5),
])
@pytest.mark.asyncio
async def test_generation_parameters_outside_the_chute_range_are_a_400(upstream, field, value):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match=field):
        await generate(**{field: value})
    assert fake.requests == []


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.asyncio
async def test_n_above_one_is_a_400_and_nothing_is_sent(upstream, n):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="n must be 1") as refused:
        await generate(n=n)
    assert refused.value.status_code == 400
    assert fake.requests == []


@pytest.mark.asyncio
async def test_n_one_is_served(upstream):
    upstream()
    response = await generate(n=1)
    assert len(response.data) == 1


@pytest.mark.asyncio
async def test_url_response_format_is_a_400(upstream):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="response_format"):
        await generate(response_format="url")
    assert fake.requests == []


# ---------------------------------------------------------------------------- edit


@pytest.mark.asyncio
async def test_edit_with_one_image(upstream):
    fake = upstream()
    response = await edit([upload(b"image-one")], size="1024x1024", seed=3)
    assert str(fake.requests[0].url) == EDIT
    assert fake.body == {"prompt": PROMPT, "width": 1024, "height": 1024, "seed": 3, "true_cfg_scale": 1,
                         "image_b64s": [base64.b64encode(b"image-one").decode()]}
    assert base64.b64decode(response.data[0].b64_json) == JPEG


@pytest.mark.asyncio
async def test_edit_with_three_images(upstream):
    fake = upstream()
    images = [upload(b"first"), upload(b"second"), upload(b"third")]
    await edit(images)
    assert fake.body["image_b64s"] == [base64.b64encode(data).decode() for data in (b"first", b"second", b"third")]
    assert fake.body["true_cfg_scale"] == 1


@pytest.mark.asyncio
async def test_edit_with_one_image_not_in_a_list(upstream):
    fake = upstream()
    await edit(upload(b"single"))
    assert fake.body["image_b64s"] == [base64.b64encode(b"single").decode()]


@pytest.mark.asyncio
async def test_edit_takes_form_strings_as_numbers(upstream):
    fake = upstream()
    await edit([upload(b"x")], seed="11", num_inference_steps="8", true_cfg_scale="1")
    assert fake.body["seed"] == 11 and fake.body["num_inference_steps"] == 8 and fake.body["true_cfg_scale"] == 1


@pytest.mark.parametrize("count", [0, 4])
@pytest.mark.asyncio
async def test_edit_needs_one_to_three_images(upstream, count):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="1 to 3 images"):
        await edit([upload(b"x") for _ in range(count)])
    assert fake.requests == []


@pytest.mark.asyncio
async def test_edit_true_cfg_scale_other_than_one_is_a_400(upstream):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="true_cfg_scale must be 1"):
        await edit([upload(b"x")], true_cfg_scale=4)
    assert fake.requests == []


@pytest.mark.asyncio
async def test_edit_refuses_n_and_mask(upstream):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="n must be 1"):
        await edit([upload(b"x")], n=2)
    with pytest.raises(litellm.BadRequestError, match="mask"):
        await edit([upload(b"x")], mask=upload(b"m"))
    assert fake.requests == []


def test_edit_body_refuses_file_paths_and_empty_images():
    with pytest.raises(chutes_image.ChutesImageRequestError, match="uploaded file"):
        chutes_image.edit_body("p", ["/etc/passwd"], {})
    with pytest.raises(chutes_image.ChutesImageRequestError, match="empty"):
        chutes_image.edit_body("p", [b""], {})
    body = chutes_image.edit_body("p", [("a.png", b"tuple-bytes", "image/png")], {})
    assert body["image_b64s"] == [base64.b64encode(b"tuple-bytes").decode()]


# ---------------------------------------------------------------------------- endpoint


@pytest.mark.parametrize("api_base", [
    "http://vonkaiser-qwen-image-tee.chutes.ai/generate",
    "https://example.com/generate",
    "https://chutes.ai/generate",
    "https://otheruser-qwen-image-tee.chutes.ai/generate",       # a sibling chute of another Chutes user
    "https://vonkaiser-qwen-image-tee-2.chutes.ai/generate",     # near-miss of an allowed slug
    "https://vonkaiser-qwen-image.chutes.ai/generate",
    "https://llm.chutes.ai/generate",
    "https://api.chutes.ai/generate",
    "https://vonkaiser-qwen-image-tee.chutes.ai.evil.example/generate",
    "https://a.b.chutes.ai/generate",
    "https://user:pw@vonkaiser-qwen-image-tee.chutes.ai/generate",
    "https://vonkaiser-qwen-image-tee.chutes.ai:8443/generate",
    "https://vonkaiser-qwen-image-tee.chutes.ai/v1",
    "https://vonkaiser-qwen-image-tee.chutes.ai/generate?x=1",
    "https://vonkaiser-qwen-image-tee.chutes.ai/generate#f",
    "https://10.0.0.1/generate",
    None,
])
@pytest.mark.asyncio
async def test_api_base_outside_chutes_image_hosts_fails_closed(upstream, api_base):
    fake = upstream()
    with pytest.raises(litellm.BadRequestError, match="not a Chutes image endpoint"):
        await generate(api_base=api_base)
    assert fake.requests == []


def test_endpoint_url_accepts_the_chute_host():
    assert chutes_image.endpoint_url(GENERATE) == GENERATE
    assert chutes_image.endpoint_url("https://VonKaiser-Qwen-Image-TEE.chutes.ai:443/generate") == GENERATE


@pytest.mark.asyncio
async def test_missing_key_fails_before_any_request(upstream):
    fake = upstream()
    with pytest.raises(litellm.AuthenticationError):
        await generate(api_key="")
    assert fake.requests == []


# ---------------------------------------------------------------------------- upstream errors


@pytest.mark.parametrize(("status", "error"), [
    (500, litellm.APIError), (502, litellm.APIError), (503, litellm.APIError),
    (400, litellm.BadRequestError), (401, litellm.APIError), (404, litellm.APIError), (422, litellm.APIError),
    (429, litellm.RateLimitError),
])
@pytest.mark.asyncio
async def test_upstream_error_status_is_the_gateway_error(upstream, status, error, caplog):
    upstream(status=status, content=f'{{"detail": "{PROMPT}"}}'.encode(), content_type="application/json")
    # INFO and above: LiteLLM's own DEBUG call dump is off on the gateway (kubetee_privacy refuses debug).
    caplog.set_level(logging.INFO)
    with pytest.raises(error) as failed:
        await generate()
    assert failed.value.status_code == status
    assert f"HTTP {status}" in str(failed.value)
    assert "secret-prompt-marker" not in str(failed.value)
    assert "secret-prompt-marker" not in caplog.text


@pytest.mark.asyncio
async def test_upstream_500_on_edit(upstream):
    upstream(status=500, content=b"boom", content_type="text/plain")
    with pytest.raises(litellm.APIError) as failed:
        await edit([upload(b"x")])
    assert failed.value.status_code == 500


@pytest.mark.parametrize(("content_type", "content"), [
    ("application/json", b'{"images": []}'),
    ("text/html", b"<html></html>"),
    ("", JPEG),
    ("image/jpeg", b""),
])
@pytest.mark.asyncio
async def test_a_200_without_an_image_is_a_bad_gateway(upstream, content_type, content):
    upstream(content_type=content_type, content=content)
    with pytest.raises(litellm.BadGatewayError) as failed:
        await generate()
    assert failed.value.status_code == 502


@pytest.mark.asyncio
async def test_a_redirect_is_not_followed(upstream):
    fake = upstream(status=302, content=b"", content_type="text/plain")
    with pytest.raises(litellm.BadGatewayError):
        await generate()
    assert len(fake.requests) == 1


@pytest.mark.asyncio
async def test_timeout_is_a_gateway_timeout_error(upstream):
    upstream(error=httpx.ReadTimeout("slow"))
    with pytest.raises(litellm.Timeout):
        await generate()


@pytest.mark.asyncio
async def test_connection_failure_is_a_connection_error(upstream):
    upstream(error=httpx.ConnectError("refused"))
    with pytest.raises(litellm.APIConnectionError):
        await generate()


def test_sync_generation(upstream):
    fake = upstream()
    response = litellm.image_generation(model="kubetee_chutes_image/qwen-image-tee", prompt=PROMPT, api_base=GENERATE,
                                        api_key=KEY, size="512x512")
    assert fake.body == {"prompt": PROMPT, "width": 512, "height": 512}
    assert base64.b64decode(response.data[0].b64_json) == JPEG


def test_tls_context_is_public_pki_tls13():
    context = chutes_image.tls_context()
    assert context.minimum_version.name == "TLSv1_3"
    assert context.verify_mode.name == "CERT_REQUIRED" and context.check_hostname


# ---------------------------------------------------------------------------- rows


def image_row(**changes):
    row = {
        "model": "kubetee_chutes_image/qwen-image-tee",
        "api_base": GENERATE,
        "api_key": "os.environ/CHUTES_API_KEY",
        "num_retries": 0,
        "model_info": {"tags": ["origin=chutes", "tee"], "upstream_tracking": "receipt-forwarded-unverified",
                       "allow_fail_open": False, "mode": "image_generation"},
    }
    info = changes.pop("model_info", None)
    row.update(changes)
    if info is not None:
        row["model_info"] = {**row["model_info"], **info}
    return row


@pytest.mark.parametrize("api_base", [GENERATE, EDIT])
def test_a_chutes_image_row_passes_the_row_guard(api_base):
    redpill_tee.validate_public_upstream_deployment(image_row(api_base=api_base))
    assert redpill_tee.is_public_upstream_row(image_row(), {})


@pytest.mark.parametrize("changes", [
    {"model_info": {"tags": ["tee"]}},                                  # no origin tag
    {"model_info": {"tags": ["origin=chutes"]}},                         # not a TEE chute
    {"model_info": {"tags": ["origin=redpill", "tee"]}},                 # another upstream
    {"model_info": {"tags": ["origin=chutes", "tee", "default"]}},
    {"api_base": "https://llm.chutes.ai/v1"},
    {"api_base": "https://example.com/generate"},
    {"api_base": "http://vonkaiser-qwen-image-tee.chutes.ai/generate"},
    {"api_key": "sk-raw"},
    {"api_key": "os.environ/REDPILL_API_KEY"},
    {"num_retries": 2},
    {"fallbacks": ["other"]},
    {"model_info": {"allow_fail_open": True}},
    {"model_info": {"upstream_tracking": None}},
    {"model": "kubetee_chutes_image/"},
])
def test_a_chutes_image_row_breaking_the_contract_is_refused(changes):
    with pytest.raises(ValueError):
        redpill_tee.validate_public_upstream_deployment(image_row(**changes))


@pytest.mark.parametrize("api_base", [
    "https://otheruser-qwen-image-tee.chutes.ai/generate",
    "https://vonkaiser-flux-tee.chutes.ai/generate",
])
def test_a_row_on_a_sibling_chutes_host_is_refused(api_base):
    with pytest.raises(ValueError):
        redpill_tee.validate_public_upstream_deployment(image_row(api_base=api_base))


def test_the_allowlist_is_exactly_the_two_approved_chutes():
    assert chutes_image.ALLOWED_HOSTS == {
        "vonkaiser-qwen-image-tee.chutes.ai", "vonkaiser-qwen-image-edit-2511.chutes.ai",
    }


def test_an_openai_row_cannot_point_at_an_image_chute():
    with pytest.raises(ValueError):
        redpill_tee.validate_public_upstream_deployment(image_row(model="openai/qwen-image"))


def router_row(name: str = "qwen/qwen-image-tee", row_id: str = "chutes-image-row", price: float = 0.0125,
               **changes):
    """A row as the admin API stores it: the per-image price in ``litellm_params``, where the image
    routes read it (``CustomPricingLiteLLMParams``), and the routing facts in ``model_info``."""
    params = image_row(**changes)
    info = params.pop("model_info")
    params["output_cost_per_image"] = price
    return {"model_name": name, "litellm_params": params, "model_info": {"id": row_id, **info}}


@pytest.mark.asyncio
async def test_router_serves_a_row_and_charges_its_per_image_price(upstream, monkeypatch):
    monkeypatch.setenv("CHUTES_API_KEY", KEY)
    redpill_tee.apply_registry_row_guard()
    fake = upstream()
    router = litellm.Router(model_list=[router_row()])
    response = await router.aimage_generation(model="qwen/qwen-image-tee", prompt=PROMPT, size="1024x1024")
    assert fake.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert fake.body == {"prompt": PROMPT, "width": 1024, "height": 1024}
    assert base64.b64decode(response.data[0].b64_json) == JPEG
    assert response._hidden_params.get("response_cost") == pytest.approx(0.0125)


def test_router_refuses_a_row_outside_the_contract(monkeypatch):
    monkeypatch.setenv("CHUTES_API_KEY", KEY)
    redpill_tee.apply_registry_row_guard()
    with pytest.raises(ValueError):
        litellm.Router(model_list=[router_row(api_base="https://example.com/generate")])
    with pytest.raises(ValueError):
        litellm.Router(model_list=[router_row(model_info={"tags": ["origin=chutes"]})])


@pytest.mark.asyncio
async def test_router_serves_an_edit_row_and_charges_its_per_image_price(upstream, monkeypatch):
    monkeypatch.setenv("CHUTES_API_KEY", KEY)
    redpill_tee.apply_registry_row_guard()
    fake = upstream()
    row = router_row(name="qwen/qwen-image-edit-2511-tee", price=0.006, api_base=EDIT,
                     model="kubetee_chutes_image/qwen-image-edit-2511-tee")
    router = litellm.Router(model_list=[row])
    response = await router.aimage_edit(model="qwen/qwen-image-edit-2511-tee", prompt=PROMPT,
                                        image=[upload(b"one"), upload(b"two")])
    assert str(fake.requests[0].url) == EDIT
    assert fake.body["image_b64s"] == [base64.b64encode(b"one").decode(), base64.b64encode(b"two").decode()]
    assert base64.b64decode(response.data[0].b64_json) == JPEG
    assert response._hidden_params.get("response_cost") == pytest.approx(0.006)
