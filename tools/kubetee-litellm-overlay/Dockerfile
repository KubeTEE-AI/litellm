# KubeTEE LiteLLM gateway overlay image.
#
# One layer of measured KubeTEE code on top of the upstream litellm
# runtime (wolfi + python3.13 venv at /app/.venv + prisma + pgbouncer).
# Everything the gateway runs that is NOT upstream litellm ships here, so
# the TDX measurement chain covers it:
#   git (KubeTEE-AI/litellm, branch kubetee-prod) -> Actions -> ghcr.io/kubetee-ai/litellm-database:<tag>
#   -> measured container allowlist (policy-litellm.rego / initdata)
#
# Previously these modules were ConfigMap-mounted via subPath — unmeasured
# mutable state: the TDX quote proved the guest + the upstream image, but
# nothing bound the injected Python (including kubetee_attestation itself!)
# to git. See tools/kubetee-litellm-overlay/README.md.
#
# The venv site-packages path is the SAME one the subPath mounts targeted
# (/app/.venv/lib/python3.13/site-packages), so behavior is identical to the
# ConfigMap setup — the modules are just measured image content now.
#
# Tags: <upstream>-kubetee.N (e.g. 1.108.9-kubetee.1). Never reuse a tag.
# BASE_DIGEST is the cosign-verified upstream multi-architecture index.
# The AMD64 build resolves and records the matching child image digest.
# From 1.112 upstream publishes only ghcr.io/berriai/litellm (litellm-database
# stopped after 1.110.4); it carries prisma and pgbouncer and runs as 65532.
#
# The build is reproducible: build-image.sh gives the same image digest for the
# same commit (README.md, "Rebuild a release and compare its digest"). Three
# things in this file keep it so:
#   - every COPY sets the file mode, so the umask of the checkout does not
#     reach the image;
#   - uv installs with --no-cache, so its cache (random directory names,
#     index responses that change over time) is not left in the layer, and
#     no path is left whose content depends on the order wheels install in;
#   - nothing here reads the clock, the network beyond hash-pinned wheels, or
#     an unpinned image.
ARG BASE_TAG=1.115.1
ARG BASE_DIGEST=sha256:77a5829661ef3bcf03ba661ce9e59668ceaab6e1d1dc6dc52b14811209c43110
FROM ghcr.io/berriai/litellm@${BASE_DIGEST}

# The measured CRI policy pins the gateway to UID/GID 0 and the bootstrap
# writes under root-owned /run, so the image stays root instead of 65532.
USER root

# CVE-2026-107494, CVE-2026-124709 (OpenSSL) and CVE-2026-143941, -143942,
# -143943, -143948 (Node.js): from 1.112.7 the base already ships the fixed
# packages; 1.115.1 has openssl-4.0 4.0.5_git20261222-r0 with the 4.0.4-r6
# libcrypto/libssl and nodejs-26 26.15.1-r0, so the apk backports are gone. Re-adding them would pin older releases than the base
# has. The built-image check in build-litellm-overlay.yaml keeps both closed.

# CVE-2026-136270 (glibc, fixed in 2.44-r34): the 1.115.1 base ships glibc-2.44,
# ld-linux-2.44, libcrypt1-2.44 and glibc-2.44-locale-posix at 2.44-r39, so the
# overlay's own upgrade to 2.44-r38 is gone. The built-image check keeps it closed.

# The Gamma SDK target holds only closure packages absent from this exact base.
# Its .pth appends /opt/kubetee-gamma-sdk after base site-packages at interpreter
# startup, preserving inherited versions. This adds imports, not middleware wiring.
#
# eth-abi, eth-rlp and hexbytes each ship a top-level docs/ directory (Sphinx
# sources, nothing imports them) with different files under the same names. uv
# installs wheels in parallel, so the last one to finish would decide the
# content. The directory is removed, and check_install.py fails the build if
# any other path is installed by several wheels with different content.
#
# kubetee_redpill_evidence.py also uses two packages of this target, eth-keys and
# pycryptodome (secp256k1 recovery, Keccak-256), for RedPill's key custody check.
#
# The same step installs the TDX quote verification library of
# kubetee_tdx_quote.py (dcap-qvl: one wheel, one compiled extension, no Python
# dependencies), hash-pinned, into its own target /opt/kubetee-backend-pin,
# which its .pth appends after base site-packages like the SDK's, with the same
# install check. A gateway that sets KUBETEE_BACKEND_PIN imports it, and so do
# the RedPill receipt check (on by default, observe) and the Chutes evidence
# check, on their first quote.
#
# The same step installs the Sigstore verification library of
# kubetee_redpill_release.py (sigstore and the eight packages of its closure
# that the base lacks), hash-pinned, into /opt/kubetee-release-pin, appended
# after base site-packages in the same way, with the same install check. The
# RedPill receipt check imports it when it first compares RedPill's gateway
# with a signed release. It runs offline: its keys are the file
# kubetee_sigstore_trusted_root.json, copied next to the module below. The
# file is the one Sigstore's TUF repository serves: the build workflow fetches
# and verifies that one in every run and refuses a file with other bytes.
#
# The step first replaces the base's pypdf 7.2.0 with the
# hash-pinned release in pypdf_pin/requirements.txt, which gives the reasons. No
# --target here: an appended copy would never be imported, because the base's
# site-packages come first. uv removes the old release from the venv, and
# pypdf_pin/check_install.py fails the build unless the pinned one is the only
# copy and the one Python imports.
COPY --chmod=0644 pypdf_pin/requirements.txt /tmp/pypdf-pin-requirements.txt
COPY --chmod=0644 gamma_hotkey_sdk/requirements.txt /tmp/gamma-hotkey-sdk-requirements.txt
COPY --chmod=0644 backend_pin/requirements.txt /tmp/backend-pin-requirements.txt
COPY --chmod=0644 release_pin/requirements.txt /tmp/release-pin-requirements.txt
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,source=gamma_hotkey_sdk/check_install.py,target=/usr/local/bin/kubetee-check-install.py \
    --mount=type=bind,source=pypdf_pin/check_install.py,target=/usr/local/bin/kubetee-check-pypdf.py \
    uv pip install --python /app/.venv/bin/python \
      --no-cache \
      --require-hashes --no-deps \
      --requirement /tmp/pypdf-pin-requirements.txt \
    && /app/.venv/bin/python -I -B /usr/local/bin/kubetee-check-pypdf.py \
      /app/.venv/lib/python3.13/site-packages /tmp/pypdf-pin-requirements.txt \
    && rm -f /tmp/pypdf-pin-requirements.txt \
    && uv pip install --target /opt/kubetee-backend-pin \
      --python /app/.venv/bin/python \
      --no-cache \
      --require-hashes --no-deps \
      --requirement /tmp/backend-pin-requirements.txt \
    && rm -f /tmp/backend-pin-requirements.txt \
    && /app/.venv/bin/python -B /usr/local/bin/kubetee-check-install.py /opt/kubetee-backend-pin \
    && uv pip install --target /opt/kubetee-release-pin \
      --python /app/.venv/bin/python \
      --no-cache \
      --require-hashes --no-deps \
      --requirement /tmp/release-pin-requirements.txt \
    && rm -f /tmp/release-pin-requirements.txt \
    && /app/.venv/bin/python -B /usr/local/bin/kubetee-check-install.py /opt/kubetee-release-pin \
    && uv pip install --target /opt/kubetee-gamma-sdk \
      --python /app/.venv/bin/python \
      --no-cache \
      --require-hashes --no-deps \
      --requirement /tmp/gamma-hotkey-sdk-requirements.txt \
    && rm -f /tmp/gamma-hotkey-sdk-requirements.txt \
    && rm -rf /opt/kubetee-gamma-sdk/docs \
    && /app/.venv/bin/python -B /usr/local/bin/kubetee-check-install.py /opt/kubetee-gamma-sdk
COPY --chmod=0644 gamma_hotkey_sdk/site-path.pth /app/.venv/lib/python3.13/site-packages/zzz-kubetee-gamma-sdk.pth
COPY --chmod=0644 backend_pin/site-path.pth /app/.venv/lib/python3.13/site-packages/zzz-kubetee-backend-pin.pth
COPY --chmod=0644 release_pin/site-path.pth /app/.venv/lib/python3.13/site-packages/zzz-kubetee-release-pin.pth

# kubetee_route_guard.py: blocks GET /v1/videos (global-store enumeration).
# kubetee_attestation.py: GET /v1/attestation + inline X-KubeTEE-Nonce evidence.
# kubetee_binding.py: the kubetee.attestation.v1 report_data construction
#   (JCS statement -> SHA-256, zero-padded), pinned by
#   tests/test_litellm/tools/kubetee-litellm-overlay/test_kubetee_binding.py
#   against the spec's conformance vectors. Served alongside the live
#   SHA512(nonce) binding until the gateway flip.
# sitecustomize.py: east-west client-cert chain for httpx 0.28 (ssl_verify CA
#   path + load_cert_chain into the shared SSLContext). Keyed on the east-west
#   CA path, so the serving lane gets the identity and the MCP lane (which
#   builds its own context) never does.
# kubetee_mcp_trust.py: MCP-client trust scope — the outbound MCP client's
#   trust is built by measured code and never inherits the process-global
#   ssl_verify (east-west CA only) that broke public MCP servers ("unable to
#   get local issuer certificate"). Modes: certifi (default — measured web
#   PKI), system (opt-in), explicit CA path, or eastwest (opt-in composite =
#   measured anchor + certifi). Pinned by tests/.../test_kubetee_mcp_trust.py.
# kubetee_pricing.py is retired on 1.108.9: FLUX.2 and MiniMax-H3 are not
# live gateways lanes. Upstream's cost map remains unmodified.
# kubetee_glm_effort.py is retired (2026-12-09): it matched only the
#   pre-`-tee` GLM names, so it never fired after the hard cut-over.
# kubetee_ear.py: Trustee EAR / AR4SI appraisal (the bundle's appraisal{}
#   block) + evidence.vm_config from the measured initdata + the tee_pubkey
#   JWK helper for the RCAR mint. The EAR is a per-boot RCAR mint; the
#   per-request nonce binding stays the v1 statement.
# kubetee_eastwest.py: east-west mTLS material -> container scratch
#   (/run/kubetee-eastwest) at startup, retiring the fetch-certs init
#   container + the host-shared /certs emptyDir (eastwest-keys-strict).
#   Strict per-boot in-TEE custody lands here under the attestation-gated
#   signer follow-up (per-boot key + EAR-bound short-lived cert).
# kubetee_gamma_gateway.py: the KUBETEE_GAMMA_AUTH_FACTORY target for btauth/1
#   (kubetee_gamma_gateway:build). Bridge secret only, never the management key.
# kubetee_bootstrap.py + kubetee-entrypoint.sh: run the east-west fetch
#   before the base entrypoint — fail-closed.
# kubetee_acme.py: with KUBETEE_ACME_DIRECTORY set (measured), the entrypoint
#   generates the serving key in guest memory and has it certified
#   (dns-persist-01, so no DNS credential in the guest) before LiteLLM
#   starts; kubetee_ephemeral then binds that key into every quote (Phase 6
#   tls_possession). Unset: the TLS pair the measured startup wrote.
# kubetee_code_guard.py: refuses LiteLLM custom-code guardrails (operator
#   Python compiled and run in the gateway process) on every compile path;
#   upstream's built-in response-rejection constant still compiles.
# kubetee_metrics_auth.py: opt-in (KUBETEE_METRICS_SUBJECT); /metrics opens
#   only for the guest-minted Kubernetes metrics identity, verified against
#   the cluster's service-account signing keys. No LiteLLM key in a Secret.
# kubetee_mcp_decision_guard.py: always on; LiteLLM's decision-model guardrail
#   accepts mode pre_mcp_call and is asked once about the whole MCP tool call
#   (tool name and all arguments), by a -tee model only, which may be a chat
#   model. No guardrail in the config: no change.
# kubetee_mcp_started_calls.py: always on; an MCP tool call that was sent to a
#   priced server runs to its end and its log entry when the caller leaves,
#   within the server's time limit and fixed limits on how many.
# kubetee_mcp_caller_key.py: always on; the key a caller authenticates with to
#   the gateway is in no header of a tool call that leaves it.
# kubetee_gamma_account_key.py: used by kubetee_gamma_hotkey_auth; the gateway
#   makes the key of a signed /key/generate with "agent": true itself.
# kubetee_import_hooks.py: the after-import finder they use.
# kubetee_videos.py: always on; repeated input_references uploads reach the hosted_vllm (vLLM-Omni)
#   backend as one file part each, in order, instead of an UploadFile repr.
# kubetee_skill_download_gate.py: always on; Skills Hub archive/content
#   downloads need a LiteLLM key or btauth/1, the Hub list stays public.
# kubetee_skill_scanner_trust.py: opt-in (KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS);
#   the Skills Hub scan client reaches the named scanner hosts over mutual
#   TLS 1.3 with the east-west CA and client identity, never public trust.
# kubetee_privacy.py: always on; spend-log rows and every logging callback get
#   no request or response content (prompt storage, message redaction and the
#   client redaction opt-out are fixed by code, not by config, DB, key, team or
#   header), no request-triggered provider debug print, no LiteLLM record below
#   INFO; the entrypoint refuses a config that enables a content exporter.
# kubetee_error_text.py: always on; client-facing errors on inference routes keep
#   the field and reason without backend paths, tracebacks, engine/provider
#   names, internal rows or fallback narration, carry request_id (the call id,
#   logged without error text), and x-litellm-model-api-base/-name are dropped.
# kubetee_client_tls.py: always on; a request that carries a connection setting
#   (ssl_verify, a client object, the other TLS setting names) gets a 400 at
#   the start of authentication, before any deployment or connection; so does
#   a request that carries provider_specific_header, a name that picks
#   another protocol, API or stored credential than the deployment's
#   (deployment_id, azure, litellm_credential_name, ...), custom_llm_provider
#   or api_key (on every route but the listed report routes that own api_key),
#   a header in extra_headers/headers outside the allow list (anthropic-beta,
#   anthropic-version, openai-beta, x-stainless-*) or not written as an
#   object of text to text, a fallback entry that carries anything but its
#   model, a name the proxy sets itself (mock_response, ...) in extra_body, a
#   timeout that is not a number of seconds in range, and one that names the
#   provider in the custom-llm-provider header or as a path prefix.
# kubetee_backend_pin.py, kubetee_tdx_quote.py: opt-in (KUBETEE_BACKEND_PIN=
#   report|enforce); the gateway verifies each KubeTEE backend's TDX evidence
#   against Intel collateral and a stated TCB policy and compares the key of
#   connections built from the east-west TLS context to that backend with the
#   keyset the evidence binds. report records only; the entrypoint asserts the
#   setting and the attachment.
COPY --chmod=0644 kubetee_backend_pin.py kubetee_tdx_quote.py /app/.venv/lib/python3.13/site-packages/
COPY --chmod=0644 kubetee_skill_download_gate.py kubetee_skill_scanner_trust.py kubetee_route_guard.py kubetee_acme.py kubetee_attestation.py kubetee_backend_mrconfigid.py kubetee_binding.py kubetee_ear.py kubetee_eastwest.py kubetee_bootstrap.py kubetee_ephemeral.py kubetee_firecrawl_self_hosted.py kubetee_ea.py kubetee_gamma_account_key.py kubetee_gamma_gateway.py kubetee_gamma_hotkey_auth.py kubetee_gamma_hotkey_bindings.py sitecustomize.py kubetee_mcp_trust.py kubetee_health_latest.py kubetee_proof.py redpill_tee.py kubetee_redpill_receipts.py kubetee_redpill_evidence.py kubetee_redpill_release.py kubetee_sigstore_trusted_root.json kubetee_code_guard.py kubetee_metrics_auth.py kubetee_mcp_decision_guard.py kubetee_mcp_started_calls.py kubetee_mcp_caller_key.py kubetee_import_hooks.py kubetee_mcp_provider_costs.py kubetee_videos.py kubetee_privacy.py kubetee_error_text.py kubetee_client_tls.py /app/.venv/lib/python3.13/site-packages/
COPY --chmod=0755 kubetee-entrypoint.sh /app/docker/kubetee-entrypoint.sh

# kubetee_chutes_e2ee.py + kubetee_chutes_evidence.py: KUBETEE_CHUTES_E2EE (off unless set to record or
#   enforce). A Chutes TEE row's request is encrypted to the ML-KEM-768 key of one instance and sent through
#   Chutes' /e2e/invoke; that key is checked against the instance's TDX evidence (recorded, or enforced).
#   No package is added: ML-KEM-768, HKDF and ChaCha20-Poly1305 come from the base's own cryptography.
#   The reference values of that check (Chutes' measurement list and image digests) are fetched from
#   api.chutes.ai at run time: they are not in this image and not part of what it measures. The image fixes
#   the minimum VM image version (KUBETEE_CHUTES_MIN_VM_VERSION, default in kubetee_chutes_evidence.py).
#   kubetee_chutes_image.py: the kubetee_chutes_image provider (Chutes image chutes on /v1/images/generations
#   and /v1/images/edits, raw image bytes back as b64_json), registered by sitecustomize right after litellm
#   is imported; redpill_tee imports it for the Chutes image row contract. Always on, no package added.
COPY --chmod=0644 kubetee_chutes_e2ee.py kubetee_chutes_evidence.py kubetee_chutes_image.py /app/.venv/lib/python3.13/site-packages/
# kubetee_checks_ahead.py: the checks of Chutes' instances and of NEAR AI's machines run beside the requests, from
#   the start of the proxy app on. Imported by kubetee_chutes_e2ee and kubetee_near_evidence, whose settings turn it on.
COPY --chmod=0644 kubetee_checks_ahead.py /app/.venv/lib/python3.13/site-packages/

# kubetee_provider_evidence.py: KUBETEE_PROVIDER_EVIDENCE (off unless set to on). A client that asks for a
#   proof or evidence gets, in the response headers, what the gateway verified of an outside provider's TEE for
#   that response: the Chutes instances an encrypted request went to (kubetee_chutes_e2ee), or the receipts of
#   Phala's and RedPill's attested service or of NEAR AI (kubetee_aci_evidence.py), or, for a stream, those in a
#   last chunk (kubetee_stream_evidence.py). kubetee_model_files.py: which model files the machine behind such a
#   receipt checked at its start. Always imported, by kubetee_attestation and redpill_tee. No package is added.
#   client_checks/ is not copied.
COPY --chmod=0644 kubetee_provider_evidence.py kubetee_aci_evidence.py kubetee_model_files.py kubetee_stream_evidence.py /app/.venv/lib/python3.13/site-packages/

# kubetee_near_evidence.py: KUBETEE_NEAR_EVIDENCE (off unless set to record or enforce). NEAR AI's TDX machines are
#   checked ahead of the requests that are sent to them, and the receipt after the answer. The reference values (NEAR AI's
#   signed list and the files it names) are fetched from GitHub at run time: they are not in this image. The
#   Sigstore root that list is verified with is (kubetee_sigstore_trusted_root.json). No package is added.
COPY --chmod=0644 kubetee_near_evidence.py /app/.venv/lib/python3.13/site-packages/
# kubetee_served.py: which row served an answer, from the answer itself, for kubetee_attestation and redpill_tee.
COPY --chmod=0644 kubetee_served.py /app/.venv/lib/python3.13/site-packages/

# kubetee_client_e2ee.py: KUBETEE_CLIENT_E2EE (off unless set to on). Client-to-gateway encryption for the
#   JSON POST routes that CLIENT-E2EE.md lists (kubetee-e2ee/1): a request that opts in with its content
#   type is decrypted inside the gateway with a per-pod X25519 key made at container start, and its
#   answer is encrypted back. The gateway then handles the plaintext as it does any request and sends it
#   on to the model provider as before: this is not encryption to the model. No package is added: HPKE
#   (X25519, HKDF-SHA256, AES-256-GCM) comes from the base's own cryptography.
COPY --chmod=0644 kubetee_client_e2ee.py /app/.venv/lib/python3.13/site-packages/

# kubetee_evidence_format.py: the evidence headers in values of at most 6,000 characters for a request that
#   sends X-KubeTEE-Evidence-Format: compact; every other request gets the headers it got before.
#   kubetee_attestation imports it always. No setting, no package added.
COPY --chmod=0644 kubetee_evidence_format.py /app/.venv/lib/python3.13/site-packages/

# kubetee_token_count.py: always on; token counts are computed on the gateway. The entrypoint asserts it. No
#   setting, no package added.
COPY --chmod=0644 kubetee_token_count.py /app/.venv/lib/python3.13/site-packages/

# kubetee_request_size.py: always on; a request body over 1 MB, or a compressed one, is read only for a caller with
#   a usable key, up to 512 MB, and when there is memory for it. The limits are constants of the module; the memory
#   is worked out from the container's limit. The entrypoint asserts it. No setting, no package added.
COPY --chmod=0644 kubetee_request_size.py /app/.venv/lib/python3.13/site-packages/

# kubetee_request_entries.py: always on; a request names at most 100 of each thing that only the gateway reads
#   (header fields, query parameters, tags, guardrails, model names, fallbacks) and has a path of at most 32
#   segments, 100 names and 8192 characters; more is refused with 400. The entrypoint asserts it, and stops the
#   start when a function of LiteLLM that it wraps has changed. No setting, no package added.
COPY --chmod=0644 kubetee_request_entries.py /app/.venv/lib/python3.13/site-packages/

# kubetee_redaction.py: always on; LiteLLM's redaction of secrets in log lines and error texts gives the same
#   text as before. It stops the start when LiteLLM's two patterns or the two functions that use them have
#   another text than the one it was written for. The entrypoint asserts it. No setting, no package added.
COPY --chmod=0644 kubetee_redaction.py /app/.venv/lib/python3.13/site-packages/

# Wrap the base ENTRYPOINT (/app/docker-entrypoint.sh): strict key custody
# first, then exec the base entrypoint with the original CMD args.
ENTRYPOINT ["/app/docker/kubetee-entrypoint.sh"]