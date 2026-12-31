#!/bin/sh
# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
# KubeTEE gateway entrypoint — east-west mTLS material BEFORE LiteLLM starts.
#
#   1. east-west mTLS material  -> /run/kubetee-eastwest (fail-closed):
#      written by the measured startup from the sealed bundle
#      (KUBETEE_EASTWEST_SOURCE=files), or fetched through the CDH (cdh)
#
# then exec the base litellm entrypoint (/app/docker-entrypoint.sh)
# with the original CMD args. Public TLS: with KUBETEE_ACME_DIRECTORY set
# (measured), kubetee_acme generates the serving key here in guest memory and
# has it certified (GTS, dns-persist-01) before LiteLLM starts, so the TLS key
# is the quote-bound key (Phase 6 tls_possession); without it, the pair the
# measured startup wrote to /etc/tls (the 2026-10-24 re-scope).
# Strict per-boot in-TEE custody lands on the EAST-WEST identity with the
# attestation-gated signer follow-up (per-boot key + EAR-bound cert here).
# This replaces the retired fetch-certs init container: the fetch lives in
# the using container now, and every byte lands in the container's own
# scratch — never the host-shared /certs emptyDir.
set -eu

/app/.venv/bin/python -m kubetee_bootstrap

# Python reports a sitecustomize import failure and continues. Do not let that
# leave a gateway that runs operator-supplied guardrail code, one whose
# configured metrics identity is not checked, or one without its configured
# btauth/1 attachment, or one that serves Skills Hub downloads anonymously, or
# one where the check on MCP tool calls is refused or sees part of a call.
/app/.venv/bin/python -c 'import kubetee_code_guard, kubetee_mcp_decision_guard, kubetee_metrics_auth; kubetee_code_guard.assert_installed(); kubetee_metrics_auth.assert_installed(); kubetee_mcp_decision_guard.assert_installed()'
# The gateway never starts with a config (or environment, or debug flag) that
# stores or exports request content; the refusal names the setting.
/app/.venv/bin/python -m kubetee_privacy "$@"
# Client-to-gateway encryption (kubetee_client_e2ee). With KUBETEE_CLIENT_E2EE=on
# this container makes its own X25519 key here, in guest memory beside the TLS
# key, before anything imports the proxy; a value other than on or off stops
# the start, and so does a key file whose directory is not on a memory file
# system (tmpfs): the pod mounts the TLS directory as a memory volume, and the
# key must never reach a disk. Unset or off: no key, no middleware.
if [ -n "${KUBETEE_CLIENT_E2EE+set}" ]; then
  /app/.venv/bin/python -m kubetee_client_e2ee
fi
# A malformed per-backend MRCONFIGID map stops the start here: the gateway
# never serves with a backend gate it could not read.
if [ -n "${KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS+set}" ]; then
  /app/.venv/bin/python -c 'import kubetee_backend_mrconfigid; kubetee_backend_mrconfigid.assert_from_env()'
fi
# An unreadable KUBETEE_BACKEND_PIN, TCB policy or collateral URL, a missing
# verification library, a missing east-west CA file, a connection check that
# did not attach, or enforce without KUBETEE_REGISTRY_PUBLIC_KEY stops the
# start here: the gateway never serves in a mode other than the one configured.
# Runs after the east-west material above is in place.
if [ -n "${KUBETEE_BACKEND_PIN+set}" ]; then
  /app/.venv/bin/python -c 'import kubetee_backend_pin; print("kubetee:", kubetee_backend_pin.assert_from_env())'
fi
# Evidence of an outside provider's TEE in the response headers
# (kubetee_provider_evidence): a value other than off or on stops the start.
if [ -n "${KUBETEE_PROVIDER_EVIDENCE+set}" ]; then
  /app/.venv/bin/python -c 'import kubetee_provider_evidence; print("kubetee:", kubetee_provider_evidence.assert_from_env())'
fi
# The check of NEAR AI's TDX machines before a request (kubetee_near_evidence):
# a value other than off, record or enforce, an unreadable TCB policy or a
# missing verification library stops the start.
if [ -n "${KUBETEE_NEAR_EVIDENCE+set}" ]; then
  /app/.venv/bin/python -c 'import kubetee_near_evidence; print("kubetee:", kubetee_near_evidence.assert_from_env())'
fi
if [ -n "${KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS+set}" ]; then
  /app/.venv/bin/python -c 'from kubetee_skill_scanner_trust import assert_installed as assert_scanner_trust; assert_scanner_trust()'
fi
# The Skills Hub download gate is always on; btauth/1 is asserted only when
# KUBETEE_GAMMA_AUTH_FACTORY is set (its assert_installed is a no-op otherwise).
# One proxy import checks both, that btauth/1 has the function that makes an
# account's key, and that the gate sits inside btauth/1. The same
# import checks the video create patch (repeated input_references),
# the privacy patches (spend-log rows, redaction, callback payloads), the
# client error text middleware, the public-upstream row guards (RedPill,
# Chutes, sayGM, Phala, NEAR AI), with a probe row the router must refuse on its build paths,
# the Chutes image provider (kubetee_chutes_image) registered with its handler,
# and the refusal of connection settings in a request (kubetee_client_tls),
# with its list of report routes checked on the app, token counts computed on
# the gateway (kubetee_token_count), the Antigravity, Codex and
# Cursor CLI relay routes absent from the app and its API description
# (kubetee_route_guard), the public price list without the gateway's own rows
# (kubetee_route_guard), and the guard that keeps a verification stream on its
# provider (kubetee_attestation), and client-to-gateway encryption
# (kubetee_client_e2ee): absent unless KUBETEE_CLIENT_E2EE=on, and then inside
# btauth/1 and the error text middleware, with its key readable from a memory
# file system and its wire self-test passing, and the layer that adds evidence
# to the end of a stream (kubetee_stream_evidence): innermost, absent unless
# KUBETEE_PROVIDER_EVIDENCE=on, and the check of large request bodies
# (kubetee_request_size): inside the error text middleware, outside every layer
# that reads a body, with LiteLLM's limit on a decompressed body the same as its
# own. It prints how large a request may be and what all of them may hold.
# And the limit on the entries of the lists that only the gateway reads, and on
# the segments, names and length of a path (kubetee_request_entries): its layer
# inside the check of large request bodies, and each function of LiteLLM it wraps
# still the one it was written for, wrapped where LiteLLM calls it, and refusing in
# a rehearsal. A function that is gone or has changed stops the start, so the limit
# is looked at again with the update.
# With KUBETEE_CHUTES_E2EE=record or enforce it checks that the proxy app checks
# the Chutes instances ahead of requests (kubetee_chutes_e2ee), and with
# KUBETEE_NEAR_EVIDENCE=record or enforce NEAR AI's machines
# (kubetee_near_evidence).
# kubetee_model_files has no setting and no hook of its own: kubetee_aci_evidence
# imports it, so a build without it does not start.
# And it checks that an MCP tool call that was sent does not end with its
# caller (kubetee_mcp_started_calls), that no tool call leaves with the key its
# caller authenticated with (kubetee_mcp_caller_key), and that LiteLLM's redaction of secrets
# uses the patterns of kubetee_redaction, with LiteLLM's own text unchanged.
/app/.venv/bin/python -c 'from litellm.proxy.proxy_server import app as _app; from kubetee_gamma_hotkey_bindings import assert_installed as assert_hotkey_auth; from kubetee_skill_download_gate import assert_installed as assert_download_gate; assert_hotkey_auth(_app); assert_download_gate(_app); import kubetee_videos; kubetee_videos.assert_installed(); import kubetee_mcp_started_calls; kubetee_mcp_started_calls.assert_installed(); import kubetee_mcp_caller_key; kubetee_mcp_caller_key.assert_installed(); import kubetee_privacy; kubetee_privacy.assert_installed(); import kubetee_error_text; kubetee_error_text.assert_installed(_app); import redpill_tee; redpill_tee.assert_installed(); import kubetee_chutes_e2ee; kubetee_chutes_e2ee.assert_checks_ahead(_app); import kubetee_near_evidence; kubetee_near_evidence.assert_checks_ahead(_app); import kubetee_chutes_image; kubetee_chutes_image.assert_installed(); import kubetee_client_tls; kubetee_client_tls.assert_installed(_app); import kubetee_token_count; kubetee_token_count.assert_installed(); import kubetee_route_guard; kubetee_route_guard.assert_installed(_app); import kubetee_attestation; kubetee_attestation.assert_installed(); import kubetee_client_e2ee; print("kubetee:", kubetee_client_e2ee.assert_installed(_app)); import kubetee_stream_evidence; print("kubetee:", kubetee_stream_evidence.assert_installed(_app)); import kubetee_request_size; print("kubetee:", kubetee_request_size.assert_installed(_app)); import kubetee_request_entries; print("kubetee:", kubetee_request_entries.assert_installed(_app)); import kubetee_redaction; kubetee_redaction.assert_installed()'
# An unreadable KUBETEE_REDPILL_RECEIPTS (off|observe|enforce, default observe),
# or the removed KUBETEE_REDPILL_RECEIPTS_ENFORCE, stops the start here.
/app/.venv/bin/python -c 'import kubetee_redpill_receipts; print("kubetee:", kubetee_redpill_receipts.assert_from_env())'

# A refusal (no dns-persist-01, wrong certificate, CA unreachable) stops the
# start: the gateway never serves a key other than the one generated here.
if [ -n "${KUBETEE_ACME_DIRECTORY:-}" ]; then
  /app/.venv/bin/python -m kubetee_acme
fi

exec /app/docker-entrypoint.sh "$@"
