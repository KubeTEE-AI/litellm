# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Per-backend accepted MRCONFIGIDs for the gateway's backend attestation check.

A TDX backend's MRCONFIGID is the SHA-384 of its InitData. Each backend with
its own InitData has its own value, and a backend that restarts onto new
InitData reports a new one while its old replicas still report the old one.

``KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS`` maps the HOSTNAME of a model row's
``api_base`` (the key the gateway's evidence cache and breaker already use) to
the MRCONFIGIDs that backend may report::

    {"kimi-k3-1-pro.example.internal": ["<96 hex>", "<96 hex>"], ...}

- A backend in the map is accepted only with one of ITS values. A value listed
  for another backend is drift for this one, and so is a missing MRCONFIGID.
- A backend not in the map keeps the single
  ``KUBETEE_BACKEND_EXPECTED_MRCONFIGID`` check, so an unset or empty variable
  changes nothing.
- Strict: a JSON object, exact lowercase hostnames (no scheme, port, path or
  wildcard), each a non-empty list of distinct 96-hex lowercase values, no
  backend listed twice. Anything else raises ``ValueError``.

``kubetee_attestation`` parses the variable at import. The entrypoint runs
``assert_from_env()`` before LiteLLM starts, so a malformed map stops the
container instead of leaving a gateway whose backend gate could not be read.
Stdlib only, so that check imports nothing else. MRCONFIGIDs are public (every
client reads them in the quote); this module handles no secret.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Final

ENV: Final = "KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS"
_HOSTNAME_RE: Final = re.compile(
    r"(?=.{1,253}\Z)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*\Z"
)
_MRCONFIGID_RE: Final = re.compile(r"[0-9a-f]{96}\Z")


class _DuplicateBackend(ValueError):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateBackend(f"{ENV}: backend {key!r} is listed twice")
        out[key] = value
    return out


def parse(raw: str | None) -> dict[str, tuple[str, ...]]:
    """{api_base hostname: accepted MRCONFIGIDs}. Unset or blank -> {}."""
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except _DuplicateBackend:
        raise
    except ValueError:
        raise ValueError(f"{ENV} is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{ENV} must be a JSON object of hostname -> list of MRCONFIGIDs")
    accepted: dict[str, tuple[str, ...]] = {}
    for host, values in parsed.items():
        if not _HOSTNAME_RE.match(host):
            raise ValueError(
                f"{ENV}: {host!r} is not an exact lowercase hostname (no scheme, port, path or wildcard)"
            )
        if not isinstance(values, list) or not values:
            raise ValueError(f"{ENV}: {host} needs a non-empty list")
        for value in values:
            if not isinstance(value, str) or not _MRCONFIGID_RE.match(value):
                raise ValueError(f"{ENV}: {host} has an entry that is not 96 lowercase hex characters")
        if len(set(values)) != len(values):
            raise ValueError(f"{ENV}: {host} lists a value twice")
        accepted[host] = tuple(values)
    return accepted


def from_env() -> dict[str, tuple[str, ...]]:
    return parse(os.environ.get(ENV))


def assert_from_env() -> None:
    """Entrypoint check: raise on a malformed map, else print the counts."""
    accepted = from_env()
    total = sum(len(values) for values in accepted.values())
    print(f"kubetee backend MRCONFIGID sets: {len(accepted)} backends, {total} accepted values", flush=True)


if __name__ == "__main__":
    assert_from_env()
