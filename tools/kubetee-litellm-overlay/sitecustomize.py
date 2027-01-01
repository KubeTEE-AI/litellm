# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
import os
import ssl

# East-west client-cert chain for httpx 0.28 (ssl_verify CA path +
# load_cert_chain into the shared SSLContext). Paths are env-driven since the
# strict-custody roll (2026-10-24): the material is fetched into the
# container's own scratch by kubetee_eastwest.py, not the host-shared /certs
# emptyDir (which the same roll retires).
#
# KEYING IS SECURITY-RELEVANT (2026-10-28, the MCP trust fix): the attach
# fires on `cafile == _CA`, i.e. the east-west trust anchor ONLY. That scope is
# what keeps the east-west CLIENT identity on the serving lane (LiteLLM ->
# GLM :8443) and off public upstreams (DeepWiki, HF, …). The MCP lane builds
# its own contexts (kubetee_mcp_trust.build_mcp_trust_context) which never
# carry _CA as cafile — do not relax either side of that pairing.
_orig = ssl.create_default_context
_EW_DIR = os.environ.get("KUBETEE_EASTWEST_DIR", "/run/kubetee-eastwest")
_CA = os.path.join(_EW_DIR, "ca.pem")
_CRT = os.path.join(_EW_DIR, "tls.crt")
_KEY = os.path.join(_EW_DIR, "tls.key")


# Opt-in backend evidence verification and connection key pinning
# (kubetee_backend_pin, KUBETEE_BACKEND_PIN=report|enforce). Only a gateway with
# the variable set loads it. The check attaches to every context created for
# the east-west CA file and to no other, on the same keying as the client
# identity below; the module decides per connection whether the peer is one of
# KubeTEE's own backends.
# kubetee-entrypoint.sh asserts the setting and the attachment.
_backend_pin = None
if os.environ.get("KUBETEE_BACKEND_PIN") is not None:
    import kubetee_backend_pin as _backend_pin


def _create_default_context(*args, **kwargs):
    ctx = _orig(*args, **kwargs)
    cafile = kwargs.get("cafile")
    if cafile == _CA and os.path.isfile(_CRT) and os.path.isfile(_KEY):
        ctx.load_cert_chain(_CRT, _KEY)
    if cafile == _CA and _backend_pin is not None:
        _backend_pin.attach(ctx)
    return ctx


ssl.create_default_context = _create_default_context

import kubetee_firecrawl_self_hosted  # noqa: E402,F401

# Measured refusal of LiteLLM custom-code guardrails (operator-supplied Python
# in the gateway process), in every process; and, when the gateway opts in
# with KUBETEE_METRICS_SUBJECT, /metrics decided by the guest-minted
# Kubernetes metrics identity instead of LiteLLM keys. Both patch their
# module right after it executes; kubetee-entrypoint.sh asserts both.
import kubetee_code_guard  # noqa: E402
import kubetee_metrics_auth  # noqa: E402

kubetee_code_guard.install_on_import()
kubetee_metrics_auth.install_on_import()

# Always on: a decision-model guardrail in the config may check MCP tool calls
# (mode pre_mcp_call), with one question about the whole call and a -tee model
# only, a decision model or a chat model (kubetee_mcp_decision_guard). Without such a guardrail it changes
# nothing. kubetee-entrypoint.sh asserts it.
import kubetee_mcp_decision_guard  # noqa: E402

kubetee_mcp_decision_guard.install_on_import()

# Always on: an MCP tool call that was sent to a server with a price runs to its
# end and its log entry, also when its caller drops the request or cancels it
# (kubetee_mcp_started_calls). kubetee-entrypoint.sh asserts it.
import kubetee_mcp_started_calls  # noqa: E402

kubetee_mcp_started_calls.install_on_import()

# Always on: the key a caller authenticates with to the gateway is in no header
# of a tool call that leaves it, whatever headers the MCP server's row passes on
# (kubetee_mcp_caller_key). kubetee-entrypoint.sh asserts it.
import kubetee_mcp_caller_key  # noqa: E402

kubetee_mcp_caller_key.install_on_import()

# Always on: a request that carries a connection setting (ssl_verify, a client
# object, the other TLS setting names) is refused with a 400 at the start of
# authentication, before a deployment is chosen or a connection is opened; so
# is a request that carries provider_specific_header, a name that picks another
# protocol, API or stored credential than the deployment's (deployment_id,
# azure, litellm_credential_name, ...), custom_llm_provider or api_key (on
# every route but the listed report routes that own api_key), a header in
# extra_headers/headers outside the allow list, a fallback entry that carries
# anything but its model, a name the proxy sets itself (mock_response, ...) in
# extra_body, a timeout that is not a number of seconds in range, and one that
# names the provider in a header or as a path prefix (kubetee_client_tls).
# kubetee-entrypoint.sh asserts it.
import kubetee_client_tls  # noqa: E402

kubetee_client_tls.install_on_import()

# Always on: the routes that relay a caller's prompt to Google, ChatGPT or Cursor
# on the caller's own subscription are never mounted, nor listed in the API
# description (kubetee_route_guard, imported only when LiteLLM loads them: it
# needs LiteLLM). kubetee-entrypoint.sh asserts it.
from kubetee_import_hooks import after_import as _after_import  # noqa: E402


def _remove_relay_routes(module):
    import kubetee_route_guard

    kubetee_route_guard.remove_relay_routes(module)


def _hide_relay_descriptions(module):
    import kubetee_route_guard

    kubetee_route_guard.hide_relay_descriptions(module)


_after_import("litellm.proxy.pass_through_endpoints.antigravity_subscription", _remove_relay_routes)
_after_import("litellm.proxy.pass_through_endpoints.codex_passthrough_endpoints", _remove_relay_routes)
_after_import("litellm.proxy.pass_through_endpoints.cursor_cli_passthrough_endpoints", _remove_relay_routes)
_after_import("litellm.proxy._lazy_features", _hide_relay_descriptions)


# Always on: the public price list holds LiteLLM's catalog alone, without the entries the
# router registers for the gateway's own rows (kubetee_route_guard).
# kubetee-entrypoint.sh asserts it.
def _serve_only_the_catalog(module):
    import kubetee_route_guard

    kubetee_route_guard.serve_only_the_catalog(module)


_after_import("litellm.proxy.public_endpoints.public_endpoints", _serve_only_the_catalog)

# Always on: repeated input_references uploads reach the vLLM-Omni backend as file parts, and
# the video download keeps the headers the gateway set (kubetee_videos).
# kubetee-entrypoint.sh asserts it.
import kubetee_videos  # noqa: E402

kubetee_videos.install_on_import()

# Always on: Chutes image chutes serve /v1/images/generations and /v1/images/edits
# through the kubetee_chutes_image provider, registered in litellm.custom_provider_map
# right after litellm is imported (no config entry). Its rows pass the Chutes row
# guard in redpill_tee. kubetee-entrypoint.sh asserts it.
import kubetee_chutes_image  # noqa: E402

kubetee_chutes_image.install_on_import()


# Opt-in (KUBETEE_CHUTES_E2EE=record or enforce): the instances of the Chutes chat
# rows are checked in the background from the proxy's start on, before a request
# needs one (kubetee_chutes_e2ee). Registered before kubetee_privacy, whose serving
# signal stays the outermost startup step. kubetee-entrypoint.sh asserts it.
def _check_chutes_ahead(module):
    import kubetee_chutes_e2ee

    kubetee_chutes_e2ee.install_checks_ahead(module)


if os.environ.get("KUBETEE_CHUTES_E2EE") is not None:
    _after_import("litellm.proxy.proxy_server", _check_chutes_ahead)


# Opt-in (KUBETEE_NEAR_EVIDENCE=record or enforce): the same for the machines of
# the NEAR AI chat rows (kubetee_near_evidence).
def _check_near_ahead(module):
    import kubetee_near_evidence

    kubetee_near_evidence.install_checks_ahead(module)


if os.environ.get("KUBETEE_NEAR_EVIDENCE") is not None:
    _after_import("litellm.proxy.proxy_server", _check_near_ahead)

# Always on: no request or response content in spend-log rows or logging
# callbacks, whatever the config, database, key, team or request says
# (kubetee_privacy, versioned invariants). kubetee-entrypoint.sh checks the
# config before LiteLLM starts and asserts the patches.
import kubetee_privacy  # noqa: E402

kubetee_privacy.install_on_import()

# Always on: token counts are computed on the gateway, for every row and on
# every count route (kubetee_token_count). kubetee-entrypoint.sh asserts it.
import kubetee_token_count  # noqa: E402

kubetee_token_count.install_on_import()

# Always on: a large or compressed request body is read only for a caller with a
# usable key and when there is memory for it (kubetee_request_size). Inside the
# error text middleware and outside everything else, whatever is installed after
# it. kubetee-entrypoint.sh asserts it.
import kubetee_request_size  # noqa: E402

kubetee_request_size.install_on_import()

# Always on: a request names at most 100 of each thing that only the gateway
# reads (header fields, query parameters, tags, guardrails, model names,
# fallbacks), and a path of at most 32 segments (kubetee_request_entries).
# Right inside the request size middleware. kubetee-entrypoint.sh asserts it.
import kubetee_request_entries  # noqa: E402

kubetee_request_entries.install_on_import()

# Always on: LiteLLM's redaction of secrets in log lines and error texts gives
# the same text as before (kubetee_redaction). It refuses a LiteLLM whose
# patterns have another text. kubetee-entrypoint.sh asserts it.
import kubetee_redaction  # noqa: E402

kubetee_redaction.install_on_import()

# Always on: errors returned to clients on inference routes keep the field and
# the reason but lose backend internals (paths, tracebacks, engine and provider
# names, internal rows, fallback narration), and every response loses the
# backend URL and model-string headers (kubetee_error_text). Installed as the
# outermost middleware once the proxy is imported; kubetee-entrypoint.sh asserts it.
from kubetee_error_text import install_on_import as _install_error_text  # noqa: E402

_install_error_text()

# Opt-in btauth/1 (Gamma V1.3). Only a gateway with KUBETEE_GAMMA_AUTH_FACTORY
# set loads it, and only once litellm.proxy.proxy_server is imported in this
# process: the middleware then verifies btauth/1 and injects the hotkey's
# derived key before native authentication. Budgets, routes and spend stay
# native. A broken factory makes the proxy import fail instead of serving
# without btauth/1; kubetee-entrypoint.sh asserts the attachment too.
if os.environ.get("KUBETEE_GAMMA_AUTH_FACTORY") is not None:
    from kubetee_gamma_hotkey_bindings import install_on_import as _install_gamma_hotkey_auth  # noqa: E402

    _install_gamma_hotkey_auth()

# Always on: Skills Hub downloads need a LiteLLM key or btauth/1, the list stays
# public (kubetee_skill_download_gate). Registered after btauth/1 so its import
# hook runs the btauth/1 one; it installs itself innermost, inside btauth/1.
# kubetee-entrypoint.sh asserts it.
from kubetee_skill_download_gate import install_on_import as _install_skill_download_gate  # noqa: E402

_install_skill_download_gate()

# Opt-in client-to-gateway encryption for the JSON POST routes
# (kubetee_client_e2ee, KUBETEE_CLIENT_E2EE=on). Unset, the module is not even
# imported; "off" imports it and installs nothing. It installs itself
# innermost, inside btauth/1 and the error text middleware.
# kubetee-entrypoint.sh makes the pod key and asserts the installation.
if os.environ.get("KUBETEE_CLIENT_E2EE") is not None:
    from kubetee_client_e2ee import install_on_import as _install_client_e2ee  # noqa: E402

    _install_client_e2ee()

# Opt-in east-west mutual TLS 1.3 for the Skills Hub scanner. Only a gateway
# with KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS set loads it; the scan client then
# reaches the named hosts with the east-west CA and client identity and every
# other endpoint as upstream does. kubetee-entrypoint.sh asserts it too.
if os.environ.get("KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS") is not None:
    from kubetee_skill_scanner_trust import install_on_import as _install_skill_scanner_trust  # noqa: E402

    _install_skill_scanner_trust()

# Opt-in evidence of a provider's TEE at the end of a streamed chat completion
# (kubetee_stream_evidence, KUBETEE_PROVIDER_EVIDENCE=on). Unset, the module is
# not imported here; "off" installs nothing. Registered after client encryption,
# whose hook it runs after: it installs itself innermost, inside that layer.
# kubetee-entrypoint.sh asserts it.
if os.environ.get("KUBETEE_PROVIDER_EVIDENCE") is not None:
    from kubetee_stream_evidence import install_on_import as _install_stream_evidence  # noqa: E402

    _install_stream_evidence()
