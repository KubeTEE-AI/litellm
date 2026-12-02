# KubeTEE LiteLLM Gateway Overlay

Derived image for the `llm.kubetee.ai` gateway (na-us-oakland-56, CPU-TDX
Kata pod). Everything the gateway runs that is **not** upstream LiteLLM
ships in this image so it is covered by the TDX measurement chain:

```
git (this repo, default branch kubetee-prod, base v1.108.9)
  -> GitHub Actions (.github/workflows/build-litellm-overlay.yaml)
  -> ghcr.io/kubetee-ai/litellm-database:<upstream>-kubetee.N
  -> measured container allowlist (nim/eastwest/policy-litellm.rego,
     re-encoded into cc_init_data -> measured into the TD)
```

## Why this exists (2026-10-05)

The gateway's custom modules used to be ConfigMap-mounted via subPath into
`/app/.venv/lib/python3.13/site-packages/`:

- `sitecustomize.py` — east-west client-cert chain for the httpx 0.28
  OpenAI path (ssl_verify CA path + `load_cert_chain`).
- `kubetee_attestation.py` — `GET /v1/attestation` + inline
  `X-KubeTEE-Nonce` evidence (source of truth: the root repo's
  `nim/eastwest/kubetee_attestation.py` — keep in sync).

The TDX quote proves the guest, kernel params, init-data policy, and the
image allowlist — but the ConfigMap-injected Python was **unmeasured**:
anyone with ConfigMap write access could swap the modules (including the
attestation module itself) without changing any measurement. Baking them
into an image built from this repo closes that gap.

## Modules

| Module | Purpose |
|---|---|
| `kubetee_route_guard.py` | Blocks `GET /v1/videos` (list) for every key incl. admin. The backend (`vllm-omni`) serves the list from a global in-memory store with no per-key scoping — any authenticated key could enumerate every tenant's video jobs. `CustomLogger.async_pre_call_hook` fires on `call_type="avideo_list"` before routing; raising `HTTPException(404)` there converts to a clean client-facing `ProxyException`. Create/status/content by unguessable ID remain open. **kubetee.8 (2026-10-07):** also 404s (`video_not_found`) `avideo_status`/`avideo_content` polls whose `video_id` does not decode to provider+model_id (raw backend ids, foreign ids, garbage). Without it the proxy defaults the provider to `openai` and dials `api.openai.com` from the TDX pod (east-west-only CA trust) → 148× 500 `SSLCertVerificationError` for Belarel on 2026-10-06 20:10-20:20 UTC. Gateway-issued ids still poll normally. |
| `kubetee_attestation.py` | Client-facing TDX attestation (`GET /v1/attestation?nonce=`, inline `X-KubeTEE-Nonce` on chat, TLS-possession proof). Identical bytes to the root repo's `nim/eastwest/kubetee_attestation.py` at the time of the first build. |
| `kubetee_binding.py` | The `kubetee.attestation.v1` `report_data` construction (fixed-template JCS statement -> SHA-256, zero-padded to 64 B) plus the served keyset built from the TLS leaf, AND the legacy `SHA512(nonce)` construction (the wire default). Conformance vectors pinned in `tests/test_litellm/tools/kubetee-litellm-overlay/test_kubetee_binding.py` against `kubetee-subnet/docs/ATTESTATION-SPEC-v2.md` section 4. **Wire default stays legacy** (`report_data_input: "sha512(nonce)"`, no `keyset`/`bindings`) until the gm-miner switch PR is accepted upstream and gm-miner is redeployed; `KUBETEE_ATTESTATION_V1=1` flips the quote binding to the v1 statement and adds the v1 bundle atomically. |
| `sitecustomize.py` | Loads the east-west client chain into the shared SSLContext when `ssl.create_default_context` is called with the east-west CA. Also imports the keyless self-hosted Firecrawl patch in each proxy worker. |
| `kubetee_firecrawl_self_hosted.py` | Allows Firecrawl search without a credential only when the complete request URL is not the canonical Cloud endpoint. Cloud still requires a key, server-managed-key destination checks stay intact, and caller-supplied keys and headers are preserved. |
| `kubetee_health_latest.py` | Replaces both latest-health SQL constants with name-first ordering. The public model hub keys health by model name, so the newest row must win even when legacy and UUID deployment IDs coexist. Retained: upstream v1.108.9 still uses `DISTINCT ON ("model_id", "model_name")`. |
| `kubetee_gamma_credit_guard.py` | Enforces hotkey-prepaid credit for keys in `KUBETEE_GAMMA_TEAM_ID`: conditional key writes, request-scope and key-contract checks, exact finite runtime `max_budget`/credit-proof equality, and operator holds. It skips Gamma's estimate-based pre-inference reservation; LiteLLM enforces the key's `max_budget` against actual spend and records actual usage without any LiteLLM core-code change. When a Gamma team is configured, custom auth must set `custom_auth_run_common_checks: true`; an unsafe resolved custom-auth pointer or setting is refused at request time for Gamma and by the post-configuration lifespan before serving. Without a Gamma team, ordinary custom auth keeps native LiteLLM behavior. For a supported custom-auth response marked `authenticated_by_custom_auth`, the guard explicitly reuses LiteLLM's native lifetime `max_budget` check and current-spend lookup; the direct custom-auth response otherwise returns before that native check. `GET /gamma/credit-guard/status` reports whether it is installed and whether the team is configured, without exposing the team id. Its installed check verifies both the module wrappers and the actual FastAPI endpoint and dependant callables for the guarded key-write, global-reset, and status routes; startup rejects a missing or replaced protected route. Installed by `sitecustomize.py` in every proxy worker; the health callback also installs it for compatibility. |
| `kubetee_glm_effort.py` | Validates/maps `reasoning_effort` for GLM models (Belarel audit item 10). `CustomLogger.async_pre_call_hook` before provider routing. GLM-5.3/Flash are always-on reasoners: `low`/`high`/`max` pass through, `none` gets a 400 (`reasoning_effort_not_supported`) because the client expects thinking OFF and the model cannot (v0.5.20 degenerate-loops on `none`), and `medium`/`minimal`/unknown **map to `max`** — the official card semantics ("defaults to max if… set to any other value"), so SDKs defaulting to `medium` keep working. GLM-5.2 keeps the native `enable_thinking` toggle: `none` → `chat_template_kwargs={"enable_thinking": false}`, `high`/`max` pass, and `low`/`medium`/`minimal`/unknown **map to `high`** (kubetee.7) — the template accepts high/max only and coerces everything else to `max`, so `high` is the only faithful downgrade path for clients asking for less thinking (kubetee.6's 400 broke a live client sending `effort=low`). Verified live 2026-10-06 at temperature 0 + unit table in the module header. |

## Registration

In the Fleet values (oakland overlay only — a failed callback import
crashes the proxy at startup):

```yaml
proxy_config:
  litellm_settings:
    callbacks: ["dynamic_rate_limiter_v3", "prometheus",
                "kubetee_attestation.kubetee_attestation_logger",
                "kubetee_route_guard.kubetee_route_guard_logger",
                "kubetee_health_latest.kubetee_health_latest_logger",
                "kubetee_glm_effort.kubetee_glm_effort_logger"]
```

Registration is import-time; the entry point instance names are
`kubetee_attestation_logger`, `kubetee_route_guard_logger`,
`kubetee_health_latest_logger`, and `kubetee_glm_effort_logger`.

The Firecrawl adjustment and the Gamma credit guard need no callback entry.
`sitecustomize.py` imports and installs them in each proxy worker. They must
not move into `kubetee_bootstrap.py`, which runs in a separate process before
the entrypoint execs the proxy.

`kubetee_pricing` was retired with the 1.108.3 overlay; the retired FLUX.2
and MiniMax-H3 lanes do not require a replacement cost-map module.

## Tags

`<upstream-version>-kubetee.N` — e.g. `1.108.9-kubetee.2`. The base tag
(default `1.108.9`) is overridable per run via `workflow_dispatch` inputs.
**Never reuse a tag** (a node with `imagePullPolicy: IfNotPresent` caches
by tag; overwriting a tag leaves stale layers on nodes — same rule as the
kata-deploy CSI `-kubetee3` incident).

## Build / verify

Pushes to `tools/kubetee-litellm-overlay/**` on branch `kubetee-prod`
build automatically; `workflow_dispatch` allows a custom tag + base.

CI gates:

1. Modules present, non-empty, contain their markers
   (`avideo_list` block rule, `KubeTEEAttestationLogger`, 404 status,
   `KubeTEEGlmEffort` + `reasoning_effort_not_supported` + `enable_thinking`).
2. Smoke test: modules import cleanly against the pulled base image
   (`docker run base python -c "import kubetee_route_guard, ..."`).
3. Post-push verify: modules import from the venv site-packages inside the
   pushed image, and file sizes are printed for the build log.

Pull requests targeting `kubetee-prod` run the same tests and build the image
locally without login, publishing, or signing. Only pushes and manual dispatches
on `kubetee-prod` publish and sign an image. Production deployment is always a
separate, reviewed measured-allowlist and Fleet change.

## Rollout coupling

The measured container allowlist (`policy-litellm.rego` →
`initdata-litellm.toml` → `cc_init_data` pod annotation) must be updated
with the new image tag **in the same Fleet change** — the policy allows
only the exact image-name+tag entries it carries, so a new tag without a
policy update wedges the pod at `CreateContainer` (and vice versa: the
old `berriai/litellm-database:1.103.2` entry must stay until the rollout
completes). Rollout order that works:

1. Add the new image entry to the policy allowlist + re-encode initdata.
2. Swap the image in the Fleet values.
3. Rollout completes; old entry becomes removable (keep it one release
   for rollback, then prune).

Verification after rollout (user key):

```bash
curl -s -o /dev/null -w "%{http_code}\n" https://llm.kubetee.ai/v1/videos -H "Authorization: Bearer $KEY"
# expect 404 (route_not_available)

# create + poll + download still work:
curl -s -X POST https://llm.kubetee.ai/v1/videos -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"model": "minimax/h3", "prompt": "...", "seconds": 5}'
# -> {"id": "video_...", "status": "queued", ...}
```

## Updating the modules

1. Edit the module in this directory.
2. Bump the `-kubetee.N` suffix (never reuse).
3. Merge a reviewed, passing PR to `kubetee-prod`, or dispatch that branch with a custom tag. A build publishes an image but never deploys it automatically.
4. Update `nim/eastwest/kubetee_attestation.py` (and `kubetee_binding.py`) in the root repo to match
   (source-of-truth sync), and the Fleet values if registration changed.
5. Update the policy allowlist if the image tag changed (see above).
