# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""What an answer itself says about who served it, for the hook that writes the response headers.

LiteLLM hands that hook the row it tried first (``data["metadata"]["model_info"]``) whenever the answer names
none. After a fallback that is another row than the one that served. And an answer that is a plain ``dict``
(``/v1/messages``, not streamed) names none by then: the proxy takes ``_hidden_params`` out of it just before.

So the row is read from the answer only, and a ``dict`` answer's fields are kept from the success hook, which
runs while they are still there. An answer that names no row has no known provider; the row tried first is
never used in its place.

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
_answers: Final[weakref.WeakKeyDictionary[Any, dict[str, Any]]] = weakref.WeakKeyDictionary()
_before: Final[weakref.WeakKeyDictionary[Any, object]] = weakref.WeakKeyDictionary()


def _logging_object(fields: object) -> Any:
    """The call's logging object; None where there is none (a request body cannot hold one)."""
    found: Final = fields.get(LOGGING_OBJECT) if isinstance(fields, Mapping) else None
    return found if isinstance(getattr(found, "model_call_details", None), dict) else None


def note_attempt(kwargs: object) -> None:
    """A provider call is about to be made: upstream headers the logging object holds now are not its own."""
    logging_object: Final = _logging_object(kwargs)
    if logging_object is not None:
        _before[logging_object] = logging_object.model_call_details.get("response_headers")


def note_answer(data: object, response: object) -> None:
    """Keep the hidden fields of a ``dict`` answer (success hook), before the proxy removes them."""
    logging_object: Final = _logging_object(data)
    if logging_object is None or not isinstance(response, dict):
        return
    hidden: Final = response.get(HIDDEN)
    _answers[logging_object] = dict(hidden) if isinstance(hidden, Mapping) else {}


def hidden_params(data: object, response: object) -> Mapping[str, Any]:
    """The hidden fields of the answer itself."""
    own: Final = response.get(HIDDEN) if isinstance(response, dict) else getattr(response, HIDDEN, None)
    if isinstance(own, Mapping) and own:
        return own
    if not isinstance(response, dict):
        return {}
    logging_object: Final = _logging_object(data)
    return {} if logging_object is None else _answers.get(logging_object, {})


def call_info(data: object, response: object, info: Mapping[str, Any] | None) -> dict[str, Any]:
    """LiteLLM's call info with the row the answer names, and without the row that was tried first.

    ``unestablished``: a row was tried and the answer does not say which one served.
    """
    hidden: Final = hidden_params(data, response)
    given: Final = dict(info or {})
    model_id: Final = given.get("model_id") or hidden.get("model_id")
    api_base: Final = given.get("api_base") or hidden.get("api_base")
    return {**given, "model_id": model_id, "api_base": api_base, "model_info": {},
            "unestablished": not model_id and not api_base and bool(given.get("model_info"))}


def upstream_headers(data: object, response: object) -> dict[str, str]:
    """The headers the provider sent with this answer, by their own names in lower case; {} where not known."""
    additional: Final = hidden_params(data, response).get("additional_headers")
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
