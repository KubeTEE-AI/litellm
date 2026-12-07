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
| `kubetee_attestation.py` | Client-facing TDX attestation (`GET /v1/attestation?nonce=`, inline `X-KubeTEE-Nonce` on chat, TLS-possession proof). Also mounts `GET /kubetee/tls-renewal` from `kubetee_acme.py`, each route on its own so one failed mount cannot hide the other. Identical bytes to the root repo's `nim/eastwest/kubetee_attestation.py` at the time of the first build. |
| `kubetee_acme.py` | Guest-generated TLS key (ACME mode: `KUBETEE_ACME_DIRECTORY` set, measured). `kubetee-entrypoint.sh` runs it before LiteLLM: a new P-256 key in guest memory at every container start, certified through dns-persist-01 (the static `_validation-persist` TXT record names the ACME account, so the guest holds no DNS credential; the account key comes from the sealed bundle and is deleted once used). Renewal is a container restart: `GET /kubetee/tls-renewal` answers 503 once the serving certificate is due (between two thirds and seven ninths of its lifetime, at a point set by the SHA-256 of the key, so replicas do not restart together) or cannot be read, and the ACME-mode liveness probe points at it. Outside ACME mode it always answers 200, since a restart cannot renew a pair the KBS delivers. |
| `kubetee_binding.py` | The `kubetee.attestation.v2` `report_data` construction: fixed-template JCS statement, SHA-384 over the framed per-boot evidence public key/nonce/context, zero-padded to 64 B, plus the served keyset. Legacy v1 and `SHA512(nonce)` gateway binding paths are hard-retired; there are no env toggles. Cross-language conformance vectors are pinned in `tests/test_litellm/tools/kubetee-litellm-overlay/test_kubetee_binding.py` against `kubetee-subnet/docs/ATTESTATION-SPEC-v2.md` §3.4. |
| `sitecustomize.py` | Loads the east-west client chain into the shared SSLContext when `ssl.create_default_context` is called with the east-west CA. Also imports the keyless self-hosted Firecrawl patch in each proxy worker. |
| `kubetee_firecrawl_self_hosted.py` | Allows Firecrawl search without a credential only when the complete request URL is not the canonical Cloud endpoint. Cloud still requires a key, server-managed-key destination checks stay intact, and caller-supplied keys and headers are preserved. |
| `kubetee_health_latest.py` | Replaces both latest-health SQL constants with name-first ordering. The public model hub keys health by model name, so the newest row must win even when legacy and UUID deployment IDs coexist. Retained: upstream v1.108.9 still uses `DISTINCT ON ("model_id", "model_name")`. |
| `kubetee_gamma_hotkey_auth.py` | Gamma V1.3 btauth/1 middleware (one LiteLLM team per hotkey). Requests without `X-Bittensor-*` headers, including every `sk-` key, reach LiteLLM untouched. A signed request is verified (401 `gamma_auth_failed`, 503 `gamma_auth_unavailable`), loses every caller credential header, and then: `POST /key/generate|update|block|unblock|delete` and `GET /key/list` are forwarded with the verified hotkey (never the signature) to the reconciler's `/v1/key-admin/{action}`; other management routes (`/key/*`, `/team/*`, `/user/*`, `/model/*`, `/global/*`, `/config/*`, ...) get 403 `forbidden`; everything else goes to native LiteLLM with the hotkey's derived btauth key as `Authorization`. Only for signed callers, LiteLLM's budget refusal (402) and its refusal of the injected key (401: never funded or blocked) become 402 `{"error": "insufficient_balance"}`; only those error bodies are buffered (64 KiB bound), everything else streams untouched. Also serves `GET /gamma/balance?hotkey=` (signed, own hotkey only, read in-process from native `/team/info` with the derived key, exact decimal strings, unknown reads zeros), and public `GET /gamma/services.json` and `/gamma/openapi.json` (CORS `*`; the spec is LiteLLM's own `app.openapi()` filtered to the 12 customer operations with `btauth` security). No account lookup, balance pre-check or body cap. |
| `kubetee_gamma_hotkey_bindings.py` | Opt-in loader for the middleware. `KUBETEE_GAMMA_AUTH_FACTORY=<module>:<callable>` names the factory (in this image `kubetee_gamma_gateway:build`) that returns exactly `verify_identity`, `key_for_hotkey`, `receiver_hotkey`, `netuid`, `reconciler_url`, `reconciler_client`, `public_base_url`. Unset: nothing is imported and the app is untouched. `sitecustomize.py` calls `install_on_import()`, which attaches the middleware right after `litellm.proxy.proxy_server` is imported in a process (a broken factory makes that import fail); `kubetee-entrypoint.sh` runs `assert_installed(app)` before exec when the factory is configured. |
| `kubetee_gamma_gateway.py` | The btauth/1 factory, deployed as `KUBETEE_GAMMA_AUTH_FACTORY=kubetee_gamma_gateway:build`. Verifies btauth/1 with the bittensor SDK (receiver = our service hotkey, SR25519 senders, a `SET NX PX` replay store shared by every replica through Redis or Redis Sentinel), derives a hotkey team's btauth key as `sk-kubetee-gamma-v1-` + HMAC-SHA256(bridge secret, `<namespace>\0<hotkey>`), and opens the mTLS client to the reconciler. `build()` reads only `KUBETEE_GAMMA_*` variables (listed in the module docstring); secret files, Redis and TLS material are used on first use. It holds the bridge secret, never the LiteLLM management key. |
| `kubetee_glm_effort.py` | Validates/maps `reasoning_effort` for GLM models (Belarel audit item 10). `CustomLogger.async_pre_call_hook` before provider routing. GLM-5.3/Flash are always-on reasoners: `low`/`high`/`max` pass through, `none` gets a 400 (`reasoning_effort_not_supported`) because the client expects thinking OFF and the model cannot (v0.5.20 degenerate-loops on `none`), and `medium`/`minimal`/unknown **map to `max`** — the official card semantics ("defaults to max if… set to any other value"), so SDKs defaulting to `medium` keep working. GLM-5.2 keeps the native `enable_thinking` toggle: `none` → `chat_template_kwargs={"enable_thinking": false}`, `high`/`max` pass, and `low`/`medium`/`minimal`/unknown **map to `high`** (kubetee.7) — the template accepts high/max only and coerces everything else to `max`, so `high` is the only faithful downgrade path for clients asking for less thinking (kubetee.6's 400 broke a live client sending `effort=low`). Verified live 2026-10-06 at temperature 0 + unit table in the module header. |
| `kubetee_code_guard.py` | Refuses LiteLLM custom-code guardrails. Upstream compiles PROXY_ADMIN-supplied Python with RestrictedPython and runs it in the gateway process (`POST /guardrails/test_custom_code`, guardrails of type `custom_code` from the config or the database); the proxy admin is the operator, and one sandbox escape would reach the gateway's keys and attestation agent. Every path compiles through `custom_code.sandbox.compile_sandboxed`, which this module replaces right after the sandbox module executes with one that raises `SyntaxError` for every source except upstream's built-in response-rejection constant. Unconditional; `kubetee-entrypoint.sh` asserts it. |
| `kubetee_metrics_auth.py` | Opt-in (`KUBETEE_METRICS_SUBJECT`, plus `KUBETEE_METRICS_AUDIENCE` and `KUBETEE_METRICS_ISSUER`). Upstream `/metrics` accepts only LiteLLM `sk-` keys; this replaces `PrometheusAuthMiddleware`'s decision on `/metrics` with verification of the guest-minted Kubernetes token: RS256 by a cluster service-account signing key (`/openid/v1/jwks` on the in-cluster API server, TLS 1.3 pinned to the service-account CA), exact issuer, audience and subject, validity window. Every other credential gets 401, so no customer key reads gateway-wide usage. Signing keys are re-read at most once a minute for an unknown `kid` and at least hourly; keys that cannot be re-read are dropped. `kubetee-entrypoint.sh` asserts it when configured. |
| `kubetee_import_hooks.py` | The after-import finder the two modules above use: the callback runs right after the target module executes, before any importer binds its names. |

## Backend registry selection (v2 cutover)

The backend's **shared-epoch and fresh-nonce `kubetee.attestation.v1` statements
are the current backend contract inside protocol spec v2** (§3.2/§3.3). They
are distinct from the gateway's `kubetee.attestation.v2` per-boot evidence-key
binding. `X-KubeTEE-Proof` remains the unlimited cached-epoch
proof-of-inference tier; `X-KubeTEE-Nonce` remains the rate-limited fresh mint.
Layer 2 remains optional: its absence weakens caller binding but is not an
invalid envelope. This cutover does not add nonce requirements or change either
path, header, statement, or signature handling.

The registry defaults are fail-closed:

- The published Ed25519 public key
  `FekS2fBdTq91Xe6IIUoGWot_ig7uybpX9vhO5WN_1Wc` is the built-in default.
  Missing/invalid signatures and chain-absent registries are rejected.
- Every **active** TDX record must carry direct, exact
  `machine_identity` + `machine_custody` metadata with `policy: "required"`, a
  nonempty active PIID allowlist, and `platform-ca` verified-PCK capture
  metadata. A malformed active record rejects the whole registry for v2.
  Retired/revoked/deprecated legacy records are audit-only and never selected.
- All active records are validated before measurement selection. Every active
  measurement match is evaluated; a match cannot hide a later malformed or
  conflicting identity-bearing record. A PIID cannot be both active and
  revoked in the same record.
- Registers are read from the raw quote that clients verify, never from
  backend-relayed `claims.quote.body` JSON. The quote must be a complete strict
  base64 Intel TDX quote version 4 with TEE type `0x81`; a version 5 quote puts
  a body descriptor before the report and is refused rather than read at the
  v4 offsets. Only a v4 quote can select an active measurement record.
- Every non-underscore measurement name a record declares is an expectation.
  A name the gateway cannot observe, including a typo or a register it does not
  read, makes that record nonmatching instead of silently weakening the pin.
  An empty validly signed registry approves nothing. A non-object record or a
  malformed active record rejects the whole document rather than disappearing
  through pre-validation filtering.
- The former `_EXPECTED_BACKEND` per-register env fallback is retired; the role
  and other composition gates described in the module still apply. A first
  registry-load failure cannot approve measurements. It is a freshness/degrade
  gap, not a measurement-drift trip or automatic model block. A previously
  verified registry may continue serving within the existing cache semantics,
  including retention after a rejected refresh, but past
  `KUBETEE_REGISTRY_MAX_STALE_S` (default 3600 seconds) that is reported as a
  `registry-stale` gap rather than treated as current. A successful clean
  observation clears the earlier degrade label; it does not reopen a tripped
  breaker.

Enforcement is separate from detection: `KUBETEE_BREAKER_ENFORCE` defaults to
off. While off, a tripped backend is labelled through response headers and can
still serve inference; the current auto-block request targets the single
configured `KUBETEE_BREAKER_BACKEND` row. Enabling it for multiple backends
requires routing that block to the endpoint that actually tripped. This source
change does not enable it or change any Fleet configuration.

This is only reference selection for the gateway's **measurement-drift**
breaker. Metadata presence is **not PIID verification** and the gateway emits no
claim that PIID or machine identity was verified. Client-side verifiers (the
Rust reference verifier and gm-miner `attestd`) own real Intel quote/PCK
verification and current PIID matching using the exact presented-quote
collateral. The historical signed `capture.quote_sha256` is capture provenance,
not an equality requirement against a newly minted quote. This overlay neither
invents an Intel PCK reader nor shells out to an unpackaged helper.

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

The Firecrawl adjustment and the Gamma btauth/1 attachment need no callback
entry. `sitecustomize.py` imports or hooks them in each proxy worker. They must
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
