# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The public-upstream row policy on every path that puts a deployment into the router.

The proxy loads its database rows with ``Router.apply(ChangeSet(upsert=[...]))``
(``ProxyConfig._add_deployment``: at start-up, on every reconcile, and after each admin
write), and builds routers with ``Router(model_list=...)``. Neither call passes through
``Router.upsert_deployment`` or ``Router.add_deployment``: on the Rust router core both
reach ``HostRegistry`` directly. Every build there, whatever the entry point, validates
each deployment in ``HostRegistry._build_validate``, which is where the policy now runs.

A refused row follows the router's own rule for an invalid deployment: with
``ignore_invalid_deployments`` (the proxy always sets it) the row is left out and the
others are served; without it the registration raises. Rows on no public upstream, and
rows that keep the policy, are registered unchanged.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path

import pytest

# redpill_tee imports its sibling kubetee_redpill_receipts.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay"))
SPEC = importlib.util.spec_from_file_location(
    "redpill_tee",
    Path(__file__).resolve().parents[4] / "tools/kubetee-litellm-overlay/redpill_tee.py",
)
assert SPEC and SPEC.loader
sys.path.insert(0, str(Path(SPEC.origin).parent))  # redpill_tee imports sibling overlay modules by name
redpill_tee = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = redpill_tee
SPEC.loader.exec_module(redpill_tee)

from litellm import Router  # noqa: E402
from litellm.router_api import ChangeSet  # noqa: E402
from litellm.types.router import Deployment  # noqa: E402

REFUSED = "deployments require"
REDPILL_KEY = "resolved-redpill-key"
CHUTES_KEY = "resolved-chutes-key"


def contract_info(row_id: str, **overrides: object) -> dict:
    return {
        "id": row_id, "tags": ["origin=redpill", "tee"], "allow_fail_open": False,
        "access_groups": ["origin-redpill-models"], "upstream_tracking": "receipt-forwarded-unverified",
        **overrides,
    }


def good_row(row_id: str = "good-id") -> dict:
    return {
        "model_name": "qwen/qwen3.8-27b",
        "litellm_params": {
            "model": "openai/qwen/qwen3.8-27b", "api_base": redpill_tee.TEE_API_BASE,
            "api_key": "os.environ/REDPILL_API_KEY", "num_retries": 0,
        },
        "model_info": contract_info(row_id),
    }


OTHER_ROW = {
    "model_name": "local/model",
    "litellm_params": {"model": "openai/local-model", "api_base": "https://backend.internal.example/v1",
                       "api_key": "sk-backend"},
    "model_info": {"id": "other-id"},
}


def bad_rows() -> dict[str, dict]:
    contract = good_row("bad-id")
    return {
        # The RedPill host and tags, and the key pointer, but none of the rest of the contract.
        "missing-contract": {
            "model_name": "qwen/qwen3.8-27b-unchecked",
            "litellm_params": {"model": "openai/qwen/qwen3.8-27b", "api_base": redpill_tee.TEE_API_BASE,
                               "api_key": "os.environ/REDPILL_API_KEY"},
            "model_info": {"id": "bad-id", "tags": ["origin=redpill", "tee"]},
        },
        "literal-key": {**contract, "litellm_params": {**contract["litellm_params"], "api_key": "sk-literal"}},
        "another-environment-secret": {
            **contract, "litellm_params": {**contract["litellm_params"], "api_key": "os.environ/LITELLM_MASTER_KEY"},
        },
        "default-tag": {**contract, "model_info": contract_info("bad-id", tags=["origin=redpill", "tee", "default"])},
        "chutes-tee-label-on-a-non-tee-model": {
            "model_name": "chutes/non-tee",
            "litellm_params": {"model": "openai/deepseek-ai/DeepSeek-V4-Pro-0813", "api_base": "https://llm.chutes.ai/v1",
                               "api_key": "os.environ/CHUTES_API_KEY", "num_retries": 0},
            "model_info": {"id": "bad-id", "tags": ["origin=chutes", "tee"], "allow_fail_open": False,
                           "upstream_tracking": "receipt-forwarded-unverified"},
        },
    }


BAD = sorted(bad_rows())


@pytest.fixture(autouse=True)
def guarded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDPILL_API_KEY", REDPILL_KEY)
    monkeypatch.setenv("CHUTES_API_KEY", CHUTES_KEY)
    redpill_tee.apply_redpill_tee_trust()


def deployment(row: dict) -> Deployment:
    return Deployment(**copy.deepcopy(row))


def ids(router: Router) -> set[str]:
    return set(router.registry().names(kind="ids"))


def database_row(row: dict) -> types.SimpleNamespace:
    """A row as ``ProxyConfig.get_models_from_db`` hands it to ``_add_deployment``."""
    info = {key: value for key, value in copy.deepcopy(row["model_info"]).items() if key != "id"}
    return types.SimpleNamespace(
        model_id=row["model_info"]["id"], model_name=row["model_name"],
        litellm_params=copy.deepcopy(row["litellm_params"]), model_info=info, blocked=False,
    )


def assert_served_unchanged(router: Router) -> None:
    good = router.registry().deployment("good-id")
    assert good is not None and good.model_name == "qwen/qwen3.8-27b"
    assert good.litellm_params.api_base == redpill_tee.TEE_API_BASE
    assert good.litellm_params.api_key in ("os.environ/REDPILL_API_KEY", REDPILL_KEY)
    info = dict(good.model_info)
    assert info["tags"] == ["origin=redpill", "tee"]
    assert info["access_groups"] == ["origin-redpill-models"]
    assert info["upstream_tracking"] == "receipt-forwarded-unverified"
    other = router.registry().deployment("other-id")
    assert other is not None and other.model_name == "local/model"
    assert other.litellm_params.api_base == "https://backend.internal.example/v1"


# -- the proxy's own database path ------------------------------------------------------------


@pytest.mark.parametrize("name", BAD)
def test_proxy_database_reconcile_leaves_out_a_bad_row_and_serves_the_rest(monkeypatch, name):
    from litellm.proxy import proxy_server

    router = Router(model_list=[], ignore_invalid_deployments=True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    rows = [database_row(bad_rows()[name]), database_row(good_row()), database_row(OTHER_ROW)]
    added = proxy_server.ProxyConfig()._add_deployment(db_models=rows)
    assert ids(router) == {"good-id", "other-id"}
    assert added == 2
    assert_served_unchanged(router)


def test_proxy_database_reconcile_keeps_the_served_row_when_its_stored_row_turns_bad(monkeypatch):
    from litellm.proxy import proxy_server

    router = Router(model_list=[], ignore_invalid_deployments=True)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    config = proxy_server.ProxyConfig()
    assert config._add_deployment(db_models=[database_row(good_row()), database_row(OTHER_ROW)]) == 2
    turned = good_row()
    turned["litellm_params"]["api_key"] = "sk-literal"
    assert config._add_deployment(db_models=[database_row(turned), database_row(OTHER_ROW)]) == 0
    assert router.registry().deployment("good-id").litellm_params.api_key == REDPILL_KEY
    assert_served_unchanged(router)


# -- every router registration path --------------------------------------------------------------


@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize("ignore", [True, False])
def test_apply_upsert_refuses_a_bad_row(name, ignore):
    router = Router(model_list=[good_row(), OTHER_ROW], ignore_invalid_deployments=ignore)
    change = ChangeSet(upsert=[deployment(bad_rows()[name])])
    if ignore:
        assert router.apply(change).upserted == [None]
    else:
        with pytest.raises(ValueError, match=REFUSED):
            router.apply(change)
    assert ids(router) == {"good-id", "other-id"}
    assert_served_unchanged(router)


@pytest.mark.parametrize("name", BAD)
def test_router_construction_leaves_out_a_bad_row_when_invalid_rows_are_ignored(name):
    router = Router(model_list=[bad_rows()[name], good_row(), OTHER_ROW], ignore_invalid_deployments=True)
    assert ids(router) == {"good-id", "other-id"}
    assert_served_unchanged(router)


@pytest.mark.parametrize("name", BAD)
def test_router_construction_refuses_a_bad_row(name):
    with pytest.raises(ValueError, match=REFUSED):
        Router(model_list=[good_row(), bad_rows()[name], OTHER_ROW])


@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize("ignore", [True, False])
def test_set_model_list_refuses_a_bad_row(name, ignore):
    router = Router(model_list=[good_row(), OTHER_ROW], ignore_invalid_deployments=ignore)
    if ignore:
        router.set_model_list([bad_rows()[name], good_row(), OTHER_ROW])
    else:
        with pytest.raises(ValueError, match=REFUSED):
            router.set_model_list([good_row(), bad_rows()[name], OTHER_ROW])
    assert ids(router) == {"good-id", "other-id"}
    assert_served_unchanged(router)


@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize("method", ["upsert_deployment", "add_deployment"])
def test_the_deprecated_router_writes_still_refuse_a_bad_row(name, method):
    router = Router(model_list=[good_row(), OTHER_ROW], ignore_invalid_deployments=True)
    with pytest.raises(ValueError, match=REFUSED):
        getattr(router, method)(deployment(bad_rows()[name]))
    assert ids(router) == {"good-id", "other-id"}


@pytest.mark.parametrize("name", BAD)
def test_a_raw_model_list_assignment_refuses_a_bad_row(name):
    router = Router(model_list=[good_row(), OTHER_ROW])
    with pytest.raises(ValueError, match=REFUSED):
        router.model_list = [good_row(), bad_rows()[name]]
    assert ids(router) == {"good-id", "other-id"}


@pytest.mark.parametrize("ignore", [True, False])
def test_a_bad_replacement_through_apply_keeps_the_live_row(ignore):
    router = Router(model_list=[good_row(), OTHER_ROW], ignore_invalid_deployments=ignore)
    replacement = good_row()
    replacement["litellm_params"]["api_key"] = "sk-literal"
    if ignore:
        assert router.apply(ChangeSet(upsert=[deployment(replacement)])).upserted == [None]
    else:
        with pytest.raises(ValueError, match=REFUSED):
            router.apply(ChangeSet(upsert=[deployment(replacement)]))
    assert router.registry().deployment("good-id").litellm_params.api_key == REDPILL_KEY
    assert_served_unchanged(router)


def test_good_and_other_rows_register_unchanged_on_every_path(monkeypatch):
    from litellm.proxy import proxy_server

    assert_served_unchanged(Router(model_list=[good_row(), OTHER_ROW]))

    applied = Router(model_list=[])
    result = applied.apply(ChangeSet(upsert=[deployment(good_row()), deployment(OTHER_ROW)]))
    assert [d.model_info.id for d in result.upserted] == ["good-id", "other-id"]
    assert_served_unchanged(applied)

    for method in ("upsert_deployment", "add_deployment"):
        router = Router(model_list=[])
        for row in (good_row(), OTHER_ROW):
            assert getattr(router, method)(deployment(row)) is not None
        assert_served_unchanged(router)

    listed = Router(model_list=[])
    listed.set_model_list([good_row(), OTHER_ROW])
    assert_served_unchanged(listed)

    proxied = Router(model_list=[], ignore_invalid_deployments=True)
    monkeypatch.setattr(proxy_server, "llm_router", proxied)
    assert proxy_server.ProxyConfig()._add_deployment(db_models=[database_row(good_row()), database_row(OTHER_ROW)]) == 2
    assert_served_unchanged(proxied)


# -- the start-up check ----------------------------------------------------------------------------


def test_the_start_up_check_passes_with_every_guard_installed():
    redpill_tee.assert_installed()


def test_the_start_up_check_fails_without_the_build_step_guard(monkeypatch):
    from litellm.router_rust.surface.registry import HostRegistry

    monkeypatch.setattr(HostRegistry, "_build_validate", HostRegistry._build_validate._redpill_original)
    with pytest.raises(RuntimeError, match="_build_validate"):
        redpill_tee.assert_installed()


def test_the_start_up_check_fails_when_the_guarded_step_is_no_longer_on_the_build_path(monkeypatch):
    """A base that still has the guarded method but stops calling it is caught by the probe rows."""
    from litellm.router_rust.surface.registry import HostRegistry

    original = HostRegistry._build_validate._redpill_original

    def bypassed(self, build, index, step):
        return original(self, build, index, step)

    bypassed._redpill_guard = True
    bypassed._redpill_original = original
    monkeypatch.setattr(HostRegistry, "_build_validate", bypassed)
    with pytest.raises(RuntimeError, match="accepted"):
        redpill_tee.assert_installed()


def _renamed_step(self, build, step):  # the build step without its index: a changed upstream signature
    raise AssertionError("never called")


@pytest.mark.parametrize("change", ["missing", "signature", "build-fields"])
def test_a_moved_upstream_seam_stops_activation(monkeypatch, change):
    from litellm.router_rust.surface import registry

    if change == "missing":
        monkeypatch.delattr(registry.HostRegistry, "_build_validate")
    elif change == "signature":
        monkeypatch.setattr(registry.HostRegistry, "_build_validate", _renamed_step)
    else:
        monkeypatch.setattr(registry, "_Build", dataclasses.make_dataclass("_Build", [("path", str)]))
    with pytest.raises(RuntimeError, match="redpill_tee: upstream"):
        redpill_tee.apply_redpill_tee_trust()


# -- rows LiteLLM would serve with its own Rust client ------------------------------------------

OWN_BACKEND = "https://glm-1.inference.kubetee.ai:8443/v1"
RUST_MODELS = [
    "anthropic/local", "azure_ai/local", "bedrock/local", "bedrock_mantle/local", "vertex_ai/local",
    "aws_textract/local", "cohere/local", "mistral/local", "nace/local", "reducto/local", "claude-sonnet-4-5",
]


def own_row(model: str, **params: object) -> dict:
    return {
        "model_name": "local/own", "model_info": {"id": "own-id"},
        "litellm_params": {"model": model, "api_base": OWN_BACKEND, "api_key": "sk-backend", **params},
    }


@pytest.mark.parametrize("model", RUST_MODELS)
def test_a_rust_client_provider_is_refused_on_an_own_backend(model):
    router = Router(model_list=[own_row(model), OTHER_ROW], ignore_invalid_deployments=True)
    assert ids(router) == {"other-id"}
    with pytest.raises(ValueError, match="client the gateway's connection checks do not cover"):
        router.model_list = [own_row(model)]
    with pytest.raises(ValueError, match="cannot use the"):
        redpill_tee.validate_public_upstream_deployment(own_row(model)["litellm_params"], {"id": "own-id"})


@pytest.mark.parametrize(
    "params",
    [{"custom_llm_provider": "anthropic"}, {"api_base": OWN_BACKEND.upper().replace("HTTPS", "https"), "custom_llm_provider": "vertex_ai"}],
)
def test_the_provider_field_and_the_host_spelling_do_not_get_around_it(params):
    with pytest.raises(ValueError, match="cannot use the"):
        redpill_tee.refuse_router_row(own_row("local", **params)["litellm_params"], {"id": "own-id"})


@pytest.mark.parametrize(
    "params",
    [
        {"api_base": OWN_BACKEND.replace(".kubetee.ai", ".kubetee.ai.")},
        {"api_base": "os.environ/OWN_BACKEND_URL"},
        {"api_base": "https://api.anthropic.com", "base_url": OWN_BACKEND},
    ],
)
def test_no_other_way_to_write_the_address_gets_around_it(monkeypatch, params):
    monkeypatch.setenv("OWN_BACKEND_URL", OWN_BACKEND)
    with pytest.raises(ValueError, match="cannot use the anthropic provider"):
        redpill_tee.refuse_router_row(own_row("anthropic/local", **params)["litellm_params"], {"id": "own-id"})


@pytest.mark.parametrize("address", [OWN_BACKEND, "os.environ/OWN_BACKEND_URL"])
def test_the_bedrock_endpoint_field_is_an_address_too(monkeypatch, address):
    monkeypatch.setenv("OWN_BACKEND_URL", OWN_BACKEND)
    row = own_row("bedrock/anthropic.claude-sonnet-4-5", api_base=None, aws_bedrock_runtime_endpoint=address)
    assert ids(Router(model_list=[row, OTHER_ROW], ignore_invalid_deployments=True)) == {"other-id"}
    with pytest.raises(ValueError, match="cannot use the bedrock provider"):
        redpill_tee.refuse_router_row(row["litellm_params"], {"id": "own-id"})
    elsewhere = {**row["litellm_params"], "aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-east-1.amazonaws.com"}
    redpill_tee.refuse_router_row(elsewhere, {"id": "own-id"})


def test_an_address_left_to_a_stored_credential_is_refused_for_a_rust_client_provider():
    """The credential may point anywhere, now or after an edit; the row's own api_base wins over it."""
    params = {"litellm_credential_name": "stored", "api_base": None}
    for model in ("anthropic/local", "azure_ai/local"):
        with pytest.raises(ValueError, match="must write its own api_base"):
            redpill_tee.refuse_router_row(own_row(model, **params)["litellm_params"], {"id": "own-id"})
    redpill_tee.refuse_router_row(own_row("hosted_vllm/local", **params)["litellm_params"], {"id": "own-id"})
    own_address = own_row("anthropic/local", litellm_credential_name="stored", api_base="https://api.anthropic.com")
    redpill_tee.refuse_router_row(own_address["litellm_params"], {"id": "own-id"})


@pytest.mark.parametrize("model", ["openai/local", "hosted_vllm/local"])
def test_the_python_client_providers_stay_allowed_on_an_own_backend(model):
    assert ids(Router(model_list=[own_row(model)])) == {"own-id"}


def test_a_rust_client_provider_elsewhere_is_left_alone():
    row = own_row("anthropic/claude-sonnet-4-5", api_base="https://api.anthropic.com")
    assert ids(Router(model_list=[row])) == {"own-id"}


@pytest.mark.parametrize("target", ["shadow", ["shadow"], ""])
def test_a_row_that_mirrors_its_requests_is_refused(target):
    row = own_row("openai/local", silent_model=target)
    assert ids(Router(model_list=[row, OTHER_ROW], ignore_invalid_deployments=True)) == {"other-id"}
    with pytest.raises(ValueError, match="silent_model is refused"):
        redpill_tee.validate_redpill_config({"model_list": [row]})


def test_the_own_backend_suffix_is_the_gateways_own():
    import kubetee_attestation

    assert redpill_tee.OWN_BACKEND_SUFFIX == kubetee_attestation._KUBETEE_INFERENCE_SUFFIX


def test_every_provider_the_base_sends_through_rust_is_listed():
    """Read from the pinned base: one that moves another provider or route to its Rust client fails here."""
    from litellm.rust_bridge import catalog
    from litellm.rust_bridge.configuration import Rollout
    from litellm.rust_bridge.ocr.entrypoints import NATIVE_OCR_HEALTH_CHECK_DOCUMENT
    from litellm.types.utils import LlmProviders

    in_rust = [rule for rule in catalog.RULES if rule.rollout is not Rollout.PYTHON_ONLY]
    assert {rule.route.value for rule in in_rust} == {"ocr", "messages", "transcription"}
    named = set().union(*(rule.providers or () for rule in in_rust))
    assert [rule.route.value for rule in in_rust if rule.providers is None] == ["ocr"]

    ocr_document = NATIVE_OCR_HEALTH_CHECK_DOCUMENT.load()
    assert ocr_document is not None
    ocr = set()
    for provider in LlmProviders:
        try:
            ocr_document("detect-document-text", provider.value)
        except Exception:  # noqa: BLE001, S112  # no OCR in the Rust client for this provider
            continue
        ocr.add(provider.value)
    assert {"mistral", "aws_textract"} <= ocr
    assert named | ocr == redpill_tee.RUST_CLIENT_PROVIDERS
