"""A router fallback to a public upstream runs on an outage only, never on the request's own error.

Router fallbacks (``router_settings.fallbacks``) are operator settings. Upstream's router walks a
group's fallback chain after almost any failure: a backend's 400 for the request itself, a context
window or content policy refusal, a 401, 403 or 404. When the next group in the chain is served by
a public upstream (RedPill, Chutes, sayGM: ``redpill_tee.UPSTREAMS``), the request is resent to
that provider although nothing was down: the KubeTEE backend answered and refused this request.

This module gates every cross-group fallback hop the router takes. A hop into a group that has a
public-upstream row runs only when the error that ended the group before it is an outage:

- a timeout or a connection error;
- a 5xx answer;
- a 429, including the router's own "no deployments available" when every row is cooling down.

Any other error raises as it is, with no hop. So does an error this module cannot read: it fails
closed. Hops between KubeTEE-hosted groups, retries inside a group and order tiers are unchanged.

Scope: the gate sees cross-group hops only. Retries, order tiers and weighted failover stay inside
one model group, so a group that mixed KubeTEE and public-upstream rows would bypass it. Keep the
two in separate groups (as every live group is, 2026-12-13) and join them with a fallback.

The gate wraps ``_Driver.allow_fallback`` in ``litellm.router_rust.core``, the host step the Rust
router core calls before each cross-group fallback target (upstream's
``_is_fallback_target_authorized``). The error the hop would answer is the driver's record of the
level that failed. A refused hop is not recorded as a skipped target: upstream's skip reasons
(not authorized, over budget, rate limited) would each tell the caller something false. Upstream's
error explanation (``_Driver._explanation``) names every configured target that was not skipped as
"Fallback to <target> also failed: <the primary's error>", even when no hop ran; when this gate
refused a target and no hop ran, the explanation says "No fallback was attempted." instead, as
with no fallback configured. sitecustomize installs it once the module executes; ``kubetee-entrypoint.sh`` asserts it.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from typing import Any, Final

MODULE: Final = "litellm.router_rust.core"
_MARKER: Final = "__kubetee_fallback_scope__"
# The targets this gate refused during one call, kept on that call's driver.
_REFUSED: Final = "_kubetee_fallback_scope_refused"

# Exception classes (by name, anywhere in the MRO) that mean the group is out of service.
OUTAGE_CLASSES: Final = frozenset(
    {
        "Timeout",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "BadGatewayError",
        "ServiceUnavailableError",
        "RateLimitError",
        "RouterRateLimitError",
        "RouterRateLimitErrorBasic",
    }
)
# Classes that are the request's own error, whatever status they carry.
REQUEST_CLASSES: Final = frozenset(
    {
        "BadRequestError",
        "ContextWindowExceededError",
        "ContentPolicyViolationError",
        "UnsupportedParamsError",
        "UnprocessableEntityError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "GuardrailIntervention",
    }
)


def is_outage(error: BaseException | None) -> bool:
    """True only for an error that says the group could not serve, not that it refused the request."""
    if error is None:
        return False
    names = {cls.__name__ for cls in type(error).__mro__}
    if names & REQUEST_CLASSES:
        return False
    if names & OUTAGE_CLASSES:
        return True
    status = getattr(error, "status_code", None)
    return isinstance(status, int) and (status in (408, 429) or 500 <= status <= 599)


def _row_is_public_upstream(row: object) -> bool:
    import redpill_tee

    if not isinstance(row, Mapping):
        return True  # a row this module cannot read is treated as third-party
    params = row.get("litellm_params") or {}
    info = row.get("model_info") or {}
    if not isinstance(params, Mapping) or not isinstance(info, Mapping):
        return True
    return redpill_tee.is_public_upstream_row(params, info)


def serves_public_upstream(core: Any, group: str) -> bool:
    """True when any row of ``group`` is a public-upstream row, or the rows cannot be listed."""
    try:
        rows = core.registry().deployments(group)
    except Exception:  # noqa: BLE001  # fail closed: an unlisted target is treated as third-party
        return True
    return any(_row_is_public_upstream(row) for row in rows or ())


def triggering_error(driver: Any) -> BaseException | None:
    """The error the level that failed ended on, as the driver recorded it for this hop."""
    level = getattr(driver, "_level", 0)
    errors = getattr(driver, "_level_errors", None)
    found = errors.get(level) if isinstance(errors, Mapping) else None
    if found is None:
        found = getattr(driver, "_last_error", None)
    return found if isinstance(found, BaseException) else None


def _log_refusal(target: str, error: BaseException | None) -> None:
    from litellm._logging import verbose_router_logger

    verbose_router_logger.info(
        "kubetee_fallback_scope: no fallback to %s (public upstream) after %s: not an outage",
        target,
        type(error).__name__ if error is not None else "an unreadable error",
    )


def _patch(module: Any) -> None:
    driver_cls = module._Driver
    original = driver_cls.allow_fallback
    if getattr(original, _MARKER, False):
        return

    @functools.wraps(original)
    async def allow_fallback(self: Any, target: str) -> object:
        if serves_public_upstream(self._core, target):
            error = triggering_error(self)
            if not is_outage(error):
                _log_refusal(target, error)
                self.__dict__.setdefault(_REFUSED, set()).add(target)
                return False
        return await original(self, target)

    setattr(allow_fallback, _MARKER, True)
    driver_cls.allow_fallback = allow_fallback

    original_explanation = driver_cls._explanation

    @functools.wraps(original_explanation)
    def _explanation(self: Any, primary: BaseException, model: str, failed_hop: BaseException | None = None) -> str:
        if self.__dict__.get(_REFUSED) and getattr(self, "_fallback_depth", 0) == 0:
            from litellm.litellm_core_utils.routing_common_utils import format_fallback_outcome_message

            return format_fallback_outcome_message(model, None, "")
        return original_explanation(self, primary, model, failed_hop)

    setattr(_explanation, _MARKER, True)
    driver_cls._explanation = _explanation


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(MODULE, _patch)


def assert_installed() -> None:
    """Fail unless the gate is in place on the real router driver."""
    import importlib

    driver_cls = importlib.import_module(MODULE)._Driver
    if not (getattr(driver_cls.allow_fallback, _MARKER, False) and getattr(driver_cls._explanation, _MARKER, False)):
        raise RuntimeError(f"kubetee_fallback_scope: fallback gate is not installed in pid {os.getpid()}")


__all__ = [
    "OUTAGE_CLASSES",
    "REQUEST_CLASSES",
    "assert_installed",
    "install_on_import",
    "is_outage",
    "serves_public_upstream",
    "triggering_error",
]
