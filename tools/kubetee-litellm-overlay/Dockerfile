# KubeTEE LiteLLM gateway overlay image.
#
# One layer of measured KubeTEE code on top of the upstream litellm-database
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
ARG BASE_TAG=1.110.2
ARG BASE_DIGEST=sha256:3b239acc68e601c436e5feeec7ca0f01a41cd5dffe50975142b7fa7155c1b2ff
FROM ghcr.io/berriai/litellm-database@${BASE_DIGEST}

# CVE-2026-140095: replace the inherited semver 3.1.0 with its fixed 3.1.3.
# Verify the upstream PyPI wheel before installing it with no extra dependencies.
ADD --checksum=sha256:3d0612c1d1e7fd52371329f466b0de4a84ffb57fc082b546b9d90657ce77b835 https://files.pythonhosted.org/packages/6c/9b/62a54478970a9a56b08cef0fb95d8fd1ae22f4859565bcb3fea0395ed92d/semver-3.1.3-py3-none-any.whl /tmp/semver-3.1.3-py3-none-any.whl
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a,source=/uv,target=/usr/local/bin/uv \
    uv pip install --python /app/.venv/bin/python --no-deps --offline /tmp/semver-3.1.3-py3-none-any.whl \
    && rm -f /tmp/semver-3.1.3-py3-none-any.whl

# CVE-2026-107494 and CVE-2026-124709: upgrade the inherited OpenSSL 4.0.3-r8 to
# the fixed 4.0.4-r0. apk verifies the packages with the image's signing keys.
RUN apk add --no-cache openssl-4.0=4.0.4-r0 openssl-4.0-libcrypto=4.0.4-r0 openssl-4.0-libssl=4.0.4-r0

# The Gamma SDK target holds only closure packages absent from this exact base.
# Its .pth appends /opt/kubetee-gamma-sdk after base site-packages at interpreter
# startup, preserving inherited versions. This adds imports, not middleware wiring.
COPY gamma_hotkey_sdk/requirements.txt /tmp/gamma-hotkey-sdk-requirements.txt
RUN --mount=from=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a,source=/uv,target=/usr/local/bin/uv \
    uv pip install --target /opt/kubetee-gamma-sdk \
      --python /app/.venv/bin/python \
      --require-hashes --no-deps \
      --requirement /tmp/gamma-hotkey-sdk-requirements.txt \
    && rm -f /tmp/gamma-hotkey-sdk-requirements.txt
COPY gamma_hotkey_sdk/site-path.pth /app/.venv/lib/python3.13/site-packages/zzz-kubetee-gamma-sdk.pth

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
# kubetee_glm_effort.py: validates/maps reasoning_effort for GLM models
#   (Belarel audit item 10). GLM-5.3/Flash are always-on reasoners — the
#   chat template only accepts low/high/max and silently coerces anything
#   else (incl. "none") to "max"; the hook 400s unsupported values.
#   GLM-5.2 keeps the native enable_thinking toggle: "none" maps to
#   chat_template_kwargs={"enable_thinking": false} and is honored.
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
#   before the base entrypoint — fail-closed. Client-facing TLS stays
#   cert-manager (the ACME per-boot path was cut 2026-10-24).
COPY kubetee_route_guard.py kubetee_attestation.py kubetee_binding.py kubetee_ear.py kubetee_eastwest.py kubetee_bootstrap.py kubetee_ephemeral.py kubetee_firecrawl_self_hosted.py kubetee_ea.py kubetee_gamma_gateway.py kubetee_gamma_hotkey_auth.py kubetee_gamma_hotkey_bindings.py sitecustomize.py kubetee_glm_effort.py kubetee_mcp_trust.py kubetee_health_latest.py kubetee_proof.py redpill_tee.py kubetee_mcp_provider_costs.py /app/.venv/lib/python3.13/site-packages/
COPY kubetee-entrypoint.sh /app/docker/kubetee-entrypoint.sh
RUN chmod 0755 /app/docker/kubetee-entrypoint.sh

# Wrap the base ENTRYPOINT (docker/prod_entrypoint.sh): strict key custody
# first, then exec the base entrypoint with the original CMD args.
ENTRYPOINT ["/app/docker/kubetee-entrypoint.sh"]
