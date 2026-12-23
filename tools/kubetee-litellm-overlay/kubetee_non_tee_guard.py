# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""A model row that is not in a TEE is called only when the request says so.

Almost every row of the gateway runs in a TEE and its name ends in ``-tee``. A
few outside rows do not, and their provider can read the request. A call to one
of them is refused with HTTP 400 unless the request carries the header
``X-KubeTEE-Allow-Non-TEE: 1``. The opt-in is per request: no key, team, user,
row or config setting stands in for the header or turns the check off, and the
module is installed by sitecustomize, not listed in the config's callbacks.

Which row is TEE: one tagged ``tee``, or one on KubeTEE's own inference domain
that names no other origin (``kubetee_attestation._is_tee_row``, the test the
``-tee`` rule already uses). redpill_tee checks at registration that an outside
row's ``tee`` tag matches the provider's own TEE listing. The ``-tee`` suffix is
not the signal: it is a name, and anyone who can add a row can type it. Every
other row, one with no tag or an unreadable one included, is not TEE.

Four checks:

- **The request** (``ProxyLogging.pre_call_hook``, which every model route of
  the proxy calls after authentication and before routing). When any row of the
  named model is not TEE and the header is absent, the answer is the 400:
  nothing is routed, sent, retried or billed. A model with TEE and non-TEE rows
  is refused each time, not only when the router picks the outside row.
- **Every attempt** (the router's attempt driver, which every routed call goes
  through: first try, retry, fallback, the auto router's pick, sync and async,
  whatever the route and whoever calls the router). The picked row is checked
  against the header of the request being served, kept in a context variable.
  Work that belongs to no request has no header, so it never reaches a non-TEE
  row.
- **A row picked for a direct call** (``Router.select`` and the token counter's
  ``route_count``). Token counting, live sessions and one pass-through ask the
  router only for a row and then call its provider themselves:
  ``/v1/messages/count_tokens`` sends the whole prompt that way.
- **A row's credentials** (``RouterRegistry.credentials``). File uploads, batches
  and vector-store files take the credentials of the row named in the query, a
  header, the form or a file id, and call its provider with no router attempt.
  Only a request that can carry content is checked: reading or deleting a file
  or batch, and cancelling a batch, send an id. Evals read the row in another
  way and hide an error raised there, so the request check covers them.

A request for a model whose name ends in ``-tee`` (``kubetee/auto-tee`` too) is
never served by a non-TEE row, with or without the header: the name promises a
TEE. Such an attempt fails before the call and the walk goes on to the next row
or fallback, as ``kubetee_attestation.refuse_non_tee_row`` does. A fallback
hop to a non-TEE row without the header fails the same way, so the client sees
the error of the model it asked for.

**A non-TEE row's own guardrails** (``litellm_params.guardrails``, e.g. the content
filter) are the second line, and they run before the row is called or the row is
not called. LiteLLM reads them for most routes only: image generation, speech,
moderation, transcription and rerank skip them, and so do a comma-separated
model list, a fallback (chat apart) and token counting. So the request check
adds them for every row the request names, and the attempt and picked-row checks
refuse a non-TEE row with a guardrail that did not run on this request or is not
loaded. The content filter also counts as not run on a call LiteLLM gives it no
text of (moderation, transcription, the decisions routes, realtime). TEE rows
keep LiteLLM's own behaviour.

Video polls and downloads (``GET /v1/videos/{id}`` and ``/content``) need no
header: they carry only the id the create call returned, and that call needed
it. Remix, edit and extension send a prompt and need it. Search tools are not
model rows and are not checked here.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import re
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from typing import Any, Final

HEADER: Final = "X-KubeTEE-Allow-Non-TEE"
OPT_IN: Final = b"1"
TEE_MODEL_SUFFIX: Final = "-tee"
# Calls on a video that exists already: they send its id and no content.
NO_CONTENT_CALLS: Final = frozenset({"avideo_status", "video_status", "avideo_content", "video_content"})
# The router's plan kind of a chat completion: the one call on which LiteLLM runs a row's guardrails at the
# attempt (``CustomGuardrail.async_pre_call_deployment_hook``).
_CHAT_KIND: Final = "chat"
# LiteLLM reads a transcription's answer for a guardrail, not its request.
_FILTER_READS_ANSWER_ONLY: Final = frozenset({"transcription", "atranscription"})
# Calls that send content with a row's parameters and no router attempt (``route_llm_request``).
_DIRECT_CALLS: Final = frozenset({"acreate_eval", "aupdate_eval", "acreate_run"})
_READ_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS", "DELETE"})
# Writes that send no content to a row's provider: cancelling a batch, and the admin's credential store.
_NO_CONTENT_WRITES: Final = re.compile(r"/batches/[^/]+/cancel/?$|^/credentials(/|$)")
# A router row picks another group's row; it is never called itself.
_ROUTER_MODEL_PREFIX: Final = "auto_router/"

PROXY_MODULE: Final = "litellm.proxy.proxy_server"
PROXY_UTILS_MODULE: Final = "litellm.proxy.utils"
ROUTER_CORE_MODULE: Final = "litellm.router_rust.core"
ROUTER_API_MODULE: Final = "litellm.router_api"
_MARKER: Final = "_kubetee_non_tee_guard"

logger = logging.getLogger("kubetee.non_tee_guard")

# Whether the request being served carries the header. Unset: no request, so no opt-in.
_ALLOWED: ContextVar[bool] = ContextVar("kubetee_allow_non_tee", default=False)
# Whether the request being served can carry content. Unset: no request.
_CARRIES_CONTENT: ContextVar[bool] = ContextVar("kubetee_carries_content", default=False)
# The guardrails of non-TEE rows that ran before this request was routed.
_RAN: ContextVar[frozenset[str]] = ContextVar("kubetee_row_guardrails_ran", default=frozenset())


def header_opts_in(headers: Iterable[tuple[bytes, bytes]]) -> bool:
    """True when the header is present and every value of it is exactly ``1``."""
    name: Final = HEADER.lower().encode("latin-1")
    values: Final = [value.strip() for key, value in headers if key.lower() == name]
    return bool(values) and all(value == OPT_IN for value in values)


def carries_content(method: str, path: str) -> bool:
    """False only for a request known to send no content to a model's provider."""
    return method.upper() not in _READ_METHODS and _NO_CONTENT_WRITES.search(path) is None


class AllowNonTeeMiddleware:
    """Keep the request's opt-in, and which row guardrails ran on it, where the checks below read them."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        allowed: Final = _ALLOWED.set(header_opts_in(scope.get("headers") or ()))
        ran: Final = _RAN.set(frozenset())
        content: Final = _CARRIES_CONTENT.set(carries_content(scope.get("method") or "", scope.get("path") or ""))
        try:
            await self.app(scope, receive, send)
        finally:
            _CARRIES_CONTENT.reset(content)
            _RAN.reset(ran)
            _ALLOWED.reset(allowed)


def is_tee_row(row: object) -> bool:
    """The gateway's one TEE test, on a router row. Anything unreadable is not TEE."""
    if not isinstance(row, Mapping):
        return False
    from kubetee_attestation import _is_tee_row

    params: Final = row.get("litellm_params")
    info: Final = row.get("model_info")
    return _is_tee_row(
        dict(params) if isinstance(params, Mapping) else {}, dict(info) if isinstance(info, Mapping) else {}
    )


def promises_tee(model: object) -> bool:
    return isinstance(model, str) and model.lower().endswith(TEE_MODEL_SUFFIX)


def refusal(model: object) -> Exception:
    """The 400, as the proxy's own error type: every route returns it in its usual error shape."""
    from litellm.proxy._types import ProxyException

    return ProxyException(
        message=(
            f"Model '{model}' does not run in a TEE: its provider can read your request. "
            f"To use it anyway, send the header {HEADER}: 1 with the request."
        ),
        type="invalid_request_error",
        param="model",
        code=400,
    )


def guardrail_missed(model: object) -> Exception:
    from litellm.proxy._types import ProxyException

    return ProxyException(
        message=f"The guardrail of model '{model}' did not check this request, so nothing was sent to the model.",
        type="invalid_request_error",
        param="model",
        code=400,
    )


class RowGuardrailMissed(Exception):
    """A fallback hop to a non-TEE row whose guardrail did not run on this request. 412: not retried on the row."""

    status_code = 412


class NonTeeFallbackRefused(Exception):
    """A fallback hop to a non-TEE row without the opt-in. 412: a 4xx the router does not retry on the row."""

    status_code = 412

    def __init__(self, model: object) -> None:
        super().__init__(f"fallback '{model}' does not run in a TEE and the request does not carry {HEADER}: 1")


# ---------------------------------------------------------------------------
# The request.
# ---------------------------------------------------------------------------


def _named_rows(router: Any, model: str, team_id: object) -> list[Mapping[str, Any]]:
    return _registry_rows(router.registry(), model, team_id)


def _registry_rows(registry: Any, model: str, team_id: object) -> list[Mapping[str, Any]]:
    """Every row the router could serve ``model`` from: its group (alias and wildcard too) or the one row it is."""
    rows: Final = list(registry.deployments(model, source="all") or [])
    if isinstance(team_id, str) and team_id:
        rows.extend(registry.deployments(model, source="all", team_id=team_id) or [])
    if not rows:
        row: Final = registry.deployment_dict(model)
        rows.extend([row] if row else [])
    return rows


def _named_models(data: Mapping[str, Any]) -> list[str]:
    """The models a request names: ``model``, a comma-separated list in it, and ``models``."""
    model: Final = data.get("model")
    names: Final = [model, *(part.strip() for part in model.split(","))] if isinstance(model, str) else []
    several: Final = data.get("models")
    names.extend(name for name in several if isinstance(name, str)) if isinstance(several, (list, tuple)) else None
    return list(dict.fromkeys(name for name in names if name))


def _is_router_row(row: Mapping[str, Any]) -> bool:
    model: Final = (row.get("litellm_params") or {}).get("model")
    return isinstance(model, str) and model.startswith(_ROUTER_MODEL_PREFIX)


def check_request(data: object, call_type: object, team_id: object = None) -> None:
    """Raise the 400 when the request names a model with a non-TEE row and does not opt in."""
    if _ALLOWED.get() or call_type in NO_CONTENT_CALLS or not isinstance(data, Mapping):
        return
    from litellm.proxy import proxy_server

    router: Final = proxy_server.llm_router
    if router is None:
        return
    for model in _named_models(data):
        # A "-tee" name on a non-TEE row is a wrong row, not a choice the client can make: the
        # attempt check refuses it, header or not.
        if promises_tee(model):
            continue
        if any(not is_tee_row(row) and not _is_router_row(row) for row in _named_rows(router, model, team_id)):
            raise refusal(model)


def _row_guardrails(row: object) -> frozenset[str]:
    """The guardrail names of one row, as LiteLLM reads them: a list of names or ``{name: params}``, or one name."""
    params: Final = row.get("litellm_params") if isinstance(row, Mapping) else None
    value: Final = params.get("guardrails") if isinstance(params, Mapping) else None
    entries: Final = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else []
    return frozenset(
        str(name) for entry in entries for name in (entry if isinstance(entry, Mapping) else (entry,)) if name
    )


def _missed_guardrails(row: object) -> frozenset[str]:
    return frozenset() if is_tee_row(row) else _row_guardrails(row) - _RAN.get()


def _running_guardrails() -> frozenset[str]:
    """The guardrails ``pre_call_hook`` runs: it walks ``litellm.callbacks``, not the other callback lists."""
    import litellm

    names: Final = (getattr(callback, "guardrail_name", None) for callback in litellm.callbacks)
    return frozenset(name for name in names if isinstance(name, str))


def _unread_filters(call_type: object) -> frozenset[str]:
    """The content filters that read nothing of a ``call_type`` request, though LiteLLM runs them on it."""
    import litellm
    from litellm.llms import load_guardrail_translation_mappings

    readable: Final = {kind.value for kind in load_guardrail_translation_mappings()} - _FILTER_READS_ANSWER_ONLY
    if getattr(call_type, "value", call_type) in readable:
        return frozenset()
    filters: Final = (
        c for c in litellm.callbacks if getattr(c, "guardrail_provider", None) == "litellm_content_filter"
    )
    return frozenset(str(callback.guardrail_name) for callback in filters)


def _with_row_guardrails(data: Any, team_id: object) -> tuple[Any, frozenset[str]]:
    """``data`` asking for the guardrails of every non-TEE row it names, and the names of those that are loaded."""
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import _merge_guardrails_with_existing

    router: Final = proxy_server.llm_router
    if router is None or not isinstance(data, dict):
        return data, frozenset()
    rows: Final = [row for model in _named_models(data) for row in _named_rows(router, model, team_id)]
    names: Final = frozenset(name for row in rows if not is_tee_row(row) for name in _row_guardrails(row))
    if not names:
        return data, names
    return _merge_guardrails_with_existing(data, sorted(names)), names & _running_guardrails()


def install_request_check(module: Any) -> None:
    logging_class: Final = module.ProxyLogging
    original: Final = logging_class.pre_call_hook
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    async def pre_call_hook(self: Any, user_api_key_dict: Any, data: Any, call_type: Any, *args: Any, **kw: Any) -> Any:
        team_id: Final = getattr(user_api_key_dict, "team_id", None)
        check_request(data, call_type, team_id)
        asked, names = _with_row_guardrails(data, team_id)
        prompt: Final = data.get("prompt") if isinstance(data, dict) else None
        checked: Final = await original(self, user_api_key_dict, asked, call_type, *args, **kw)
        skipped: Final = kw.get("skip_guardrails", args[1] if len(args) > 1 else False)
        if not skipped:
            _RAN.set(_RAN.get() | (names - _unread_filters(call_type) if names else names))
        if getattr(call_type, "value", call_type) in _DIRECT_CALLS:
            check_direct_call(checked, team_id)
        # The image route takes the prompt back from ``messages``, but a guardrail masks ``prompt``.
        if call_type == "image_generation" and isinstance(checked, dict) and checked.get("prompt") != prompt:
            checked["messages"] = [{"role": "user", "content": checked["prompt"]}]
        return checked

    setattr(pre_call_hook, _MARKER, True)
    logging_class.pre_call_hook = pre_call_hook


# ---------------------------------------------------------------------------
# Every attempt.
# ---------------------------------------------------------------------------


def _attempt_rows(driver: Any, step: Mapping[str, Any]) -> list[object]:
    """The rows this attempt sends to: the picked one, or for a file upload every row of the group."""
    picked: Final = step.get("deployment")
    if driver._plan.kind != "create_file":
        return [picked]
    group: Final = step.get("model_group") or step.get("model")
    return [picked, *driver._core.registry().deployments(group, source="all")]


def attempt_refusal(driver: Any, step: Mapping[str, Any]) -> tuple[Exception, bool] | None:
    """``(error, ends_the_call)`` when this attempt would reach a non-TEE row it may not reach."""
    if driver._plan.kind == "search" or driver._plan.endpoint in NO_CONTENT_CALLS:
        return None
    if all(is_tee_row(row) for row in _attempt_rows(driver, step)):
        return None
    requested: Final = driver._request.get("model")
    row: Final = step.get("deployment") or {}
    group: Final = row.get("model_name") or step.get("model")
    if promises_tee(requested) or promises_tee(group):
        from kubetee_attestation import NonTeeRowRefused

        row_id: Final = (row.get("model_info") or {}).get("id")
        logger.warning("kubetee: row %s is not TEE and is not used for a TEE model; attempt refused", row_id)
        return NonTeeRowRefused(str(requested if promises_tee(requested) else group), row_id), False
    if _ALLOWED.get():
        missed: Final = _missed_guardrails(row)
        # On a chat fallback LiteLLM runs the row's loaded guardrails itself, before the call.
        on_hop: Final = step.get("fallback_level") and driver._plan.kind == _CHAT_KIND
        if not missed or (on_hop and missed <= _running_guardrails()):
            return None
        logger.warning("kubetee: row guardrails %s did not run; attempt refused", sorted(missed))
        if step.get("fallback_level"):
            return RowGuardrailMissed(f"the guardrail of fallback '{group}' did not run on this request"), False
        return guardrail_missed(group), True
    # On the model the caller named, the refusal is the answer. On a fallback hop, it is one failed
    # hop: the client gets the error of the model it asked for.
    if step.get("fallback_level"):
        return NonTeeFallbackRefused(group), False
    return refusal(group), True


def _failed_hop(driver: Any, step: Mapping[str, Any], error: Exception) -> Mapping[str, Any]:
    """The attempt's failure record, with no cooldown: the row was not called."""
    return {**driver._failed(step, step.get("deployment") or {}, None, error), "recorded": True}


def install_attempt_check(module: Any) -> None:
    driver_class: Final = module._Driver
    attempt: Final = driver_class.attempt
    attempt_sync: Final = driver_class.attempt_sync

    if not getattr(attempt, _MARKER, False):

        @functools.wraps(attempt)
        async def checked(self: Any, step: Mapping[str, Any]) -> Mapping[str, Any]:
            refused: Final = attempt_refusal(self, step)
            if refused is None:
                return await attempt(self, step)
            error, ends_the_call = refused
            if ends_the_call:
                raise error
            return _failed_hop(self, step, error)

        setattr(checked, _MARKER, True)
        driver_class.attempt = checked

    if not getattr(attempt_sync, _MARKER, False):

        @functools.wraps(attempt_sync)
        def checked_sync(self: Any, step: Mapping[str, Any]) -> Mapping[str, Any]:
            refused: Final = attempt_refusal(self, step)
            if refused is None:
                return attempt_sync(self, step)
            error, ends_the_call = refused
            if ends_the_call:
                raise error
            return _failed_hop(self, step, error)

        setattr(checked_sync, _MARKER, True)
        driver_class.attempt_sync = checked_sync


# ---------------------------------------------------------------------------
# A row picked for a direct call.
# ---------------------------------------------------------------------------


def check_picked(requested: object, row: object) -> None:
    """Raise when the request may not reach ``row``, which its caller is about to call itself."""
    if is_tee_row(row):
        return
    fields: Final = row if isinstance(row, Mapping) else {}
    group: Final = fields.get("model_name") or requested
    if promises_tee(requested) or promises_tee(group):
        from kubetee_attestation import NonTeeRowRefused

        raise NonTeeRowRefused(str(requested), (fields.get("model_info") or {}).get("id"))
    if not _ALLOWED.get():
        raise refusal(group)
    if _missed_guardrails(row):
        raise guardrail_missed(group)


def check_direct_call(data: object, team_id: object) -> None:
    """Check every row a request names, for a call that takes the row's parameters and skips the router."""
    from litellm.proxy import proxy_server

    router: Final = proxy_server.llm_router
    if router is None or not isinstance(data, Mapping):
        return
    for model in _named_models(data):
        for row in _named_rows(router, model, team_id):
            check_picked(model, row)


def install_credentials_check(module: Any) -> None:
    registry_class: Final = module.RouterRegistry
    original: Final = registry_class.credentials
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    def credentials(self: Any, id: str, *, team_id: str | None = None, **kw: Any) -> Any:
        found: Final = original(self, id, team_id=team_id, **kw)
        if found is None or not _CARRIES_CONTENT.get():
            return found
        # The row the credentials belong to, and the rest of its group: a mixed group is refused as a whole.
        owner: Final = self._router._core_get_credential_deployment(model_id=id, team_id=team_id)
        for row in (owner.model_dump() if owner is not None else None, *_registry_rows(self, id, team_id)):
            check_picked(id, row)
        return found

    setattr(credentials, _MARKER, True)
    registry_class.credentials = credentials


def install_select_check(module: Any) -> None:
    core_class: Final = module.RustCore
    original: Final = core_class.select
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    async def select(self: Any, model: Any, *args: Any, **kw: Any) -> Any:
        picked: Final = await original(self, model, *args, **kw)
        # "healthy" lists rows for a later attempt; the attempt is checked.
        if kw.get("kind", "pick") != "healthy":
            check_picked(model, picked)
        return picked

    setattr(select, _MARKER, True)
    core_class.select = select


def install_count_check(module: Any) -> None:
    original: Final = module.route_count
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    async def route_count(model: Any, *args: Any, **kw: Any) -> Any:
        route: Final = await original(model, *args, **kw)
        # The counter may use the picked row or, when the pick failed, another row of the group.
        for row in route.routable:
            check_picked(model, row)
        for row in (route.deployment, route.fallback):
            if row is not None:
                check_picked(model, row)
        return route

    setattr(route_count, _MARKER, True)
    module.route_count = route_count


# ---------------------------------------------------------------------------
# Installation.
# ---------------------------------------------------------------------------


def install_middleware(app: Any) -> None:
    if any(middleware.cls is AllowNonTeeMiddleware for middleware in app.user_middleware):
        return
    if getattr(app, "middleware_stack", None) is not None:
        raise RuntimeError("Cannot add the non-TEE opt-in middleware after the application has started")
    from starlette.middleware import Middleware

    app.user_middleware.append(Middleware(AllowNonTeeMiddleware))


def install_proxy(module: Any) -> None:
    install_count_check(module)
    install_middleware(module.app)


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(ROUTER_CORE_MODULE, install_attempt_check)
    after_import(ROUTER_CORE_MODULE, install_select_check)
    after_import(ROUTER_API_MODULE, install_credentials_check)
    after_import(PROXY_UTILS_MODULE, install_request_check)
    after_import(PROXY_MODULE, install_proxy)


def assert_installed(app: Any | None = None) -> None:
    """Fail unless every check and the middleware is on the real modules of this process."""
    core: Final = importlib.import_module(ROUTER_CORE_MODULE)
    api: Final = importlib.import_module(ROUTER_API_MODULE)
    utils: Final = importlib.import_module(PROXY_UTILS_MODULE)
    proxy: Final = importlib.import_module(PROXY_MODULE)
    target: Final = proxy.app if app is None else app
    checks: Final = (
        ("attempt check", getattr(core._Driver.attempt, _MARKER, False)),
        ("attempt check (sync)", getattr(core._Driver.attempt_sync, _MARKER, False)),
        ("picked-row check", getattr(core.RustCore.select, _MARKER, False)),
        ("credentials check", getattr(api.RouterRegistry.credentials, _MARKER, False)),
        ("token count check", getattr(proxy.route_count, _MARKER, False)),
        ("request check", getattr(utils.ProxyLogging.pre_call_hook, _MARKER, False)),
        ("opt-in middleware", any(m.cls is AllowNonTeeMiddleware for m in target.user_middleware)),
    )
    for name, installed in checks:
        if not installed:
            raise RuntimeError(f"kubetee_non_tee_guard: the {name} is not installed in pid {os.getpid()}")
