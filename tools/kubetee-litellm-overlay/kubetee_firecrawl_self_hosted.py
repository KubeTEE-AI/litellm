# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Allow keyless Firecrawl search only on non-Cloud endpoints."""

from __future__ import annotations

from typing import ClassVar, Final, Protocol, cast

from litellm.litellm_core_utils.url_utils import assert_same_origin
from litellm.llms.firecrawl.search.transformation import FirecrawlSearchConfig


class _FirecrawlSearchApi(Protocol):
    """The typed portion of the provider needed for destination comparison."""

    FIRECRAWL_API_BASE: ClassVar[str]

    def get_complete_url(
        self,
        *,
        api_base: str | None,
        optional_params: dict[str, object],
    ) -> str: ...


class _ValidateEnvironment(Protocol):
    """Typed view of the original callback captured before installation."""

    def __call__(
        self,
        config: FirecrawlSearchConfig,
        headers: dict[str, str],
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,
    ) -> dict[str, str]: ...


class _FirecrawlProviderHooks(Protocol):
    """Class-level view of the original unbound provider callback."""

    validate_environment: ClassVar[_ValidateEnvironment]


_ORIGINAL_VALIDATE_ENVIRONMENT: Final[_ValidateEnvironment] = cast(
    _FirecrawlProviderHooks, FirecrawlSearchConfig
).validate_environment


def _is_cloud_api(config: FirecrawlSearchConfig, api_base: str | None) -> bool:
    api: Final = cast(_FirecrawlSearchApi, config)
    complete_url: Final = api.get_complete_url(api_base=api_base, optional_params={})
    cloud_url: Final = api.get_complete_url(api_base=api.FIRECRAWL_API_BASE, optional_params={})
    try:
        # Normalize host case and the HTTPS default port. This is a local
        # comparison only; the usual transport URL validation still applies.
        assert_same_origin(candidate_url=complete_url, expected_url=cloud_url)
    except ValueError:
        return False
    return True


def _validate_environment(
    self: FirecrawlSearchConfig,
    headers: dict[str, str],
    api_key: str | None = None,
    api_base: str | None = None,
    **kwargs: object,
) -> dict[str, str]:
    resolved_api_key: Final[str | None] = self.resolve_server_api_key(
        caller_api_key=api_key,
        caller_api_base=api_base,
        key_env_vars=("FIRECRAWL_API_KEY",),
        base_env_var="FIRECRAWL_API_BASE",
        default_api_base=self.FIRECRAWL_API_BASE,
    )
    if resolved_api_key or _is_cloud_api(self, api_base):
        # Preserve the real configuration, original arguments, and keyword
        # forwarding so Cloud auth and caller credentials keep upstream behavior.
        return _ORIGINAL_VALIDATE_ENVIRONMENT(self, headers=headers, api_key=api_key, api_base=api_base, **kwargs)

    # The custom endpoint can be intentionally keyless. Keep caller headers
    # and leave the target URL and optional parameters unchanged.
    headers["Content-Type"] = "application/json"
    return headers


setattr(FirecrawlSearchConfig, "validate_environment", _validate_environment)
