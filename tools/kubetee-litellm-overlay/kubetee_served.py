# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Which row served an answer, for the hook that writes the response headers.

LiteLLM hands that hook the row it tried first (``data["metadata"]["model_info"]``) whenever the answer names
none. After a fallback that is another row than the one that served, so it is never used here. The row is:

- the one LiteLLM put on the answer (``_hidden_params``), for an answer that is an object of LiteLLM's;
- for an answer that cannot hold that (a ``dict``: ``/v1/messages``, not streamed; bytes: a downloaded video; a
  raw response), the row of the last provider call made for it, noted as the router makes the call. A ``dict`` is
  the provider's own JSON: LiteLLM keeps its unknown fields, so a field named ``_hidden_params`` in it can be the
  provider's, and nothing in it is read.

Where neither names a row, the provider is not known.

Upstream response headers come from the answer too or, where LiteLLM does not put them there (``/v1/messages``,
a bridged Responses stream), from the call's logging object, and then only when the last provider call wrote
them: headers of an earlier, failed attempt are not the served answer's.
"""
from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any, Final

LOGGING_OBJECT: Final = "litellm_logging_obj"
UPSTREAM_PREFIX: Final = "llm_provider-"
HIDDEN: Final = "_hidden_params"

# Both keyed by the call's logging object, which the gateway makes and which lives as long as the call.
_rows: Final[weakref.WeakKeyDictionary[Any, str | None]] = weakref.WeakKeyDictionary()
_before: Final[weakref.WeakKeyDictionary[Any, object]] = weakref.WeakKeyDictionary()


def _logging_object(fields: object) -> Any:
    """The call's logging object; None where there is none (a request body cannot hold one)."""
    found: Final = fields.get(LOGGING_OBJECT) if isinstance(fields, Mapping) else None
    return found if isinstance(getattr(found, "model_call_details", None), dict) else None


def note_attempt(kwargs: object) -> None:
    """A provider call is about to be made: its row, and that headers the logging object holds now are not its own."""
    logging_object: Final = _logging_object(kwargs)
    if logging_object is None or not isinstance(kwargs, Mapping):
        return
    row: Final = kwargs.get("model_info")  # the router's, written over whatever a request held
    row_id: Final = row.get("id") if isinstance(row, Mapping) else None
    _rows[logging_object] = row_id if isinstance(row_id, str) and row_id else None
    _before[logging_object] = logging_object.model_call_details.get("response_headers")


def hidden_params(response: object) -> Mapping[str, Any]:
    """What LiteLLM put on the answer; {} for one that is not an object of LiteLLM's."""
    own: Final = None if isinstance(response, dict) else getattr(response, HIDDEN, None)
    return own if isinstance(own, Mapping) else {}


def call_info(data: object, response: object, info: Mapping[str, Any] | None) -> dict[str, Any]:
    """LiteLLM's call info with the row that served, and without the row that was tried first.

    ``unestablished``: a row was tried and nothing says which one served.
    """
    given: Final = dict(info or {})
    if isinstance(response, dict) or not hasattr(response, HIDDEN):
        logging_object: Final = _logging_object(data)
        model_id = None if logging_object is None else _rows.get(logging_object)
        api_base = None  # the row's own
    else:
        hidden: Final = hidden_params(response)
        model_id = given.get("model_id") or hidden.get("model_id")
        api_base = given.get("api_base") or hidden.get("api_base")
    return {**given, "model_id": model_id, "api_base": api_base, "model_info": {},
            "unestablished": not model_id and not api_base and bool(given.get("model_info"))}


def upstream_headers(data: object, response: object) -> dict[str, str]:
    """The headers the provider sent with this answer, by their own names in lower case; {} where not known."""
    additional: Final = hidden_params(response).get("additional_headers")
    own: Final = {name.lower().removeprefix(UPSTREAM_PREFIX): value for name, value in additional.items()
                  if isinstance(name, str) and name.lower().startswith(UPSTREAM_PREFIX) and isinstance(value, str)
                  } if isinstance(additional, Mapping) else {}
    if own:
        return own
    logging_object: Final = _logging_object(data)
    if logging_object is None or logging_object not in _before:
        return {}
    held: Final = logging_object.model_call_details.get("response_headers")
    if held is None or held is _before[logging_object] or not hasattr(held, "items"):
        return {}
    return {str(name).lower(): value for name, value in held.items() if isinstance(value, str)}
