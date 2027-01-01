# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Evidence of an outside provider's TEE, handed to the client with the answer it is about.

``KUBETEE_PROVIDER_EVIDENCE=off|on`` (unset: off). On, a response served by a provider the gateway holds
evidence for carries, when the client asked (``X-KubeTEE-Proof`` or ``X-KubeTEE-Nonce``), one JSON envelope:

- ``X-KubeTEE-Backend-Evidence``: the envelope, base64url without padding;
- ``X-KubeTEE-Backend-Evidence-Digest``: the SHA-256 of its bytes. The proof (``kubetee.proof.v1``) signs this
  value as ``backend_evidence_digest``, so the signature covers every field of the envelope;
- ``-Schema`` (``kubetee.provider-evidence.v1``), ``-Subject`` (``provider:<name>``), ``-Tee``, ``-Source``;
- ``X-KubeTEE-Backend-Attested``: ``provider-evidence (provider: <name>; …)`` where every check of the gateway
  passed, else ``not available (provider: <name>; <outcome>)``. An envelope can come with the second label: it
  then states what was not verified.

This module holds what is the same for every provider: the setting, the envelope and its headers. What was
checked, and the facts a client needs to check it again, come from the provider's own module (``SOURCES``), as a
``ProviderEvidence``. ``kind`` names the layout of the facts:

- ``chutes-e2ee/1``: the Chutes instances the request was encrypted to (``kubetee_chutes_e2ee``);
- ``aci-receipt/1``: the signed receipts of Phala's or RedPill's attested service, and the upstream each names
  (``kubetee_aci_evidence``);
- ``near-receipt/1``: the machines of NEAR AI that were checked before the request, and the signed receipt of the
  answer (``kubetee_near_evidence``; ``kubetee_aci_evidence`` keeps the exchanges of a call).

The envelope is the gateway's statement. What it says of a provider's hardware is worth what the client checks
of it against the provider's own evidence.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import inspect
import json
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

MODE_ENV: Final = "KUBETEE_PROVIDER_EVIDENCE"
OFF: Final = "off"
ON: Final = "on"
SCHEMA: Final = "kubetee.provider-evidence.v1"
RESERVED: Final = frozenset({"schema", "kind", "provider"})
# The module that knows what was verified for a call, by the provider's name. Each has
# ``provider_evidence(call_id, answer) -> ProviderEvidence | None`` (or an awaitable of it) and
# ``hold_stream(call_id) -> bool``: whether the rest of a stream's call will stay with what its headers say.
SOURCES: Final[Mapping[str, str]] = {
    "chutes": "kubetee_chutes_e2ee", "near": "kubetee_aci_evidence", "phala": "kubetee_aci_evidence",
    "redpill": "kubetee_aci_evidence"}

_log: Final = logging.getLogger("kubetee.provider_evidence")


def mode_from_env() -> str:
    """``off`` or ``on``; any other value, an empty one included, raises ``ValueError``."""
    value: Final = os.environ.get(MODE_ENV, OFF)
    if value not in (OFF, ON):
        raise ValueError(f"{MODE_ENV} must be off or on")
    return value


def assert_from_env() -> str:
    """The start check of the entrypoint: the setting is one of its two values and every source can answer."""
    mode: Final = mode_from_env()
    if mode == ON:
        for name, module in SOURCES.items():
            for needed in ("provider_evidence", "hold_stream", "apart"):
                if not callable(getattr(importlib.import_module(module), needed, None)):
                    raise RuntimeError(f"kubetee_provider_evidence: {module} has no {needed} for {name}")
    return f"provider evidence {mode}"


@contextlib.contextmanager
def apart() -> Iterator[None]:
    """A model call the gateway makes for itself while it serves a client's call, such as the check of a tool call.

    The evidence of an answer lists every request of the client's call, those of calls inside it included, and a
    stream whose headers name machines is held to them. A call made in here is none of these: it is not listed, and
    it is free to go to the machines of its own model. Nothing else changes for it: what a provider's module checks
    before a request leaves, and how it encrypts it, is the same for every call.
    """
    with contextlib.ExitStack() as sources:
        if MODE != OFF:
            for module in sorted(set(SOURCES.values())):
                sources.enter_context(importlib.import_module(module).apart())
        yield


# The most an envelope's header may take: aiohttp refuses a whole response with a longer header value (its default
# ``max_field_size``), and LiteLLM's own client is built on it. A client never loses an answer over its evidence.
MAX_HEADER_CHARS: Final = 8_190
EVIDENCE: Final = "X-KubeTEE-Backend-Evidence"
ATTESTED: Final = "X-KubeTEE-Backend-Attested"
LEFT_OUT: Final = "evidence left out, too large for a response header"


@dataclass(frozen=True)
class ProviderEvidence:
    """What the gateway states about the provider of one response."""
    provider: str  # as in X-KubeTEE-Provider
    kind: str  # the layout of ``facts``
    tee: str
    verified: bool  # every check the gateway makes for this kind passed
    label: str  # what was verified or, where ``verified`` is false, the outcome that says why not
    facts: Mapping[str, Any]
    outcome: str = ""  # the result that decides ``verified``, as one word
    shorter: ProviderEvidence | None = None  # the same with fewer facts, for a header that has no room for these


def envelope(evidence: ProviderEvidence) -> bytes:
    """The bytes a digest is signed over."""
    if RESERVED & set(evidence.facts):
        raise ValueError(f"reserved envelope fields: {sorted(RESERVED & set(evidence.facts))}")
    return json.dumps({"schema": SCHEMA, "kind": evidence.kind, "provider": evidence.provider, **evidence.facts},
                      separators=(",", ":"), sort_keys=True).encode()


def encoded(document: bytes) -> str:
    return base64.urlsafe_b64encode(document).decode().rstrip("=")


def attested(evidence: ProviderEvidence) -> str:
    """The two labels never share a beginning: one that did not verify starts like that of a provider without evidence."""
    said: Final = "provider-evidence" if evidence.verified else "not available"
    return f"{said} (provider: {evidence.provider}; {evidence.label})"


def headers(evidence: ProviderEvidence, budget: int) -> dict[str, str]:
    """The response headers of one envelope. ``budget``: the most characters its header may have.

    An envelope over ``budget`` or ``MAX_HEADER_CHARS`` gives way to its ``shorter`` form, with the label of that form,
    and one without such a form is left out whole, which the label says. The text is never cut, and no form lists fewer
    exchanges than there were.
    """
    document: Final = envelope(evidence)
    text: Final = encoded(document)
    if len(text) > min(budget, MAX_HEADER_CHARS):
        if evidence.shorter is not None:
            return headers(evidence.shorter, budget)
        why: Final = LEFT_OUT if evidence.verified else f"{evidence.label}; {LEFT_OUT}"
        return {ATTESTED: f"not available (provider: {evidence.provider}; {why})"}
    return {
        ATTESTED: attested(evidence),
        "X-KubeTEE-Backend-Evidence-Schema": SCHEMA,
        "X-KubeTEE-Backend-Evidence-Subject": f"provider:{evidence.provider}",
        "X-KubeTEE-Backend-Evidence-Tee": evidence.tee,
        "X-KubeTEE-Backend-Evidence-Source": "gateway-check",
        "X-KubeTEE-Backend-Evidence-Digest": hashlib.sha256(document).hexdigest(),
        EVIDENCE: text,
    }


def unsigned(headers: Mapping[str, str], why: str) -> dict[str, str]:
    """The headers of a response whose client asked for a signature that could not be made: without the envelope."""
    if headers.get("X-KubeTEE-Backend-Evidence-Schema") != SCHEMA:
        return dict(headers)
    said: Final = headers[ATTESTED]
    verified: Final = said.startswith("provider-evidence (")
    provider: Final = headers["X-KubeTEE-Backend-Evidence-Subject"].removeprefix("provider:")
    kept: Final = f"not available (provider: {provider}" if verified else said.removesuffix(")")
    return {**{name: value for name, value in headers.items() if not name.startswith(EVIDENCE)},
            ATTESTED: f"{kept}; evidence left out, {why})"}


async def headers_for(provider: str, call_id: object, answer: Mapping[str, str], *, stream: bool, budget: int) -> dict[str, str]:
    """The evidence headers of the response to this call; none while off, or where there is no evidence.

    ``call_id`` is the id the gateway generated for the call (``kubetee_privacy``); no client can choose one.
    ``answer``: the headers the provider sent with the answer that is served (``kubetee_served``). One call can
    have more than one answer (LiteLLM can race two models), so the id alone does not say which one this is.
    A failure here is logged and gives no headers: the answer goes out as it does without evidence.
    """
    module: Final = SOURCES.get(provider)
    if MODE == OFF or module is None or not isinstance(call_id, str) or not call_id:
        return {}
    try:
        source: Final = importlib.import_module(module)
        evidence = source.provider_evidence(call_id, answer)
        if inspect.isawaitable(evidence):
            evidence = await evidence
        # One module can serve two providers: what it found has to be about the one named in X-KubeTEE-Provider.
        made: Final = {} if evidence is None or evidence.provider != provider else headers(evidence, budget)
        # Last: a stream is held to its headers only where they name instances.
        return {} if stream and EVIDENCE in made and not source.hold_stream(call_id) else made
    except Exception as error:  # noqa: BLE001 -- an answer is never failed over its evidence
        _log.error("provider evidence: none for a response of %s: %s", provider, type(error).__name__)
        return {}


MODE: Final = mode_from_env()
