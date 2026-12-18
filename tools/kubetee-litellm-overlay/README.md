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
| `kubetee_attestation.py` | Client-facing TDX attestation (`GET /v1/attestation?nonce=`, inline `X-KubeTEE-Nonce` on chat, TLS-possession proof). Also mounts `GET /kubetee/tls-renewal` from `kubetee_acme.py`, each route on its own so one failed mount cannot hide the other. Identical bytes to the root repo's `nim/eastwest/kubetee_attestation.py` at the time of the first build. **Provider (who served):** every response a deployment served carries `X-KubeTEE-Provider`, decided from the served row (its deployment id, then its `api_base`), never from the requested model name: `kubetee` for KubeTEE hardware (the request went to an `api_base` on `*.inference.kubetee.ai` and the row names no other origin; the `origin=kubetee` tag alone is not enough), `redpill`, `chutes` or `saygm` for a public upstream (`redpill_tee.UPSTREAMS`), `unknown` otherwise. When the client asked for `X-KubeTEE-Nonce` or `X-KubeTEE-Proof` and the served row is not KubeTEE (including a fallback-served response), `X-KubeTEE-Backend` names the served row, `X-KubeTEE-Backend-Attested` is `not available (provider: <provider>)`, no backend evidence is fetched from the provider, and the proof statement's `backend_evidence_digest` is empty with `backend_endpoint` the provider's URL. The gateway's own evidence (SNP report, binding, key possession) is unchanged. A response no deployment served, and every error response (the hook gets no response, and the request metadata still names the first row tried even when its fallback also failed), gets no provider and no backend headers, `not available (no served backend)`, and no evidence fetch. The evidence endpoint is the `api_base` the response reports, the row's own value only when that is absent. Known gap: on a stream whose first attempt sends a chunk and then fails over, the headers were already sent and still describe the first attempt. **Proof (`X-KubeTEE-Proof`):** the request URL decides the recipe (`kubetee_proof.proof_route`; by body shape only when the request has no URL). Chat completions and `/v1/messages` with a chat `messages` list get a response-bound proof on a non-streaming response and a request-bound one on a stream; `/v1/systemone` and `/v1/decisions` bind their answers and decision request. Every other route (image generation and edits, video create, status and download, embeddings, and the rest, whatever fields the body carries) gets `X-KubeTEE-Proof-Error: proof unavailable: no proof recipe for this route` and no proof statement, digest or signature: the chat request recipe over a missing `messages` signed `{messages: null, model}`, one digest for every request on the model. The evidence headers of those responses (gateway evidence, nonce, backend evidence) are unchanged. The fresh-mint 429 names `X-KubeTEE-Proof: 1` as the alternative; on a route with no recipe its message and `X-KubeTEE-RateLimit-Alternative` say that it returns the serving backend's most recent attestation with no signed proof, and on chat and decision routes the 429 is unchanged. Both use the same recipe test (`kubetee_proof.has_proof_recipe`). A request the fresh-mint limit refuses makes no gateway mint: the pre-call hook marks the call (its gateway-generated `litellm_call_id` with an expiry of one fresh-mint window, no request data) and the response-header hook returns no evidence headers for it. What reaches the client depends on the route's error handler: chat completions, embeddings, responses, `/v1/systemone`, `/v1/decisions`, audio speech and the video routes return the 429 message with `Retry-After` and `X-KubeTEE-RateLimit-*`; `/v1/messages`, text completions, image generation, moderations and rerank rebuild the error and return the message in the body without those headers. A request that passes the limit and then fails still gets the gateway's evidence on its error response. |
| `kubetee_backend_mrconfigid.py` | Opt-in per-backend accepted MRCONFIGIDs for `kubetee_attestation`'s backend gate. `KUBETEE_BACKEND_ACCEPTED_MRCONFIGIDS` is a JSON object mapping a model row's `api_base` hostname (exact, lowercase: no scheme, port, path or wildcard) to a non-empty list of distinct 96-hex lowercase MRCONFIGIDs. A backend in the map is accepted only with one of its own values: any other value, another backend's value included, or no MRCONFIGID trips `mrconfigid-drift`/`mrconfigid-absent`. A backend not in the map keeps the single `KUBETEE_BACKEND_EXPECTED_MRCONFIGID`, so unset or `{}` changes nothing. A malformed map raises at import, and `kubetee-entrypoint.sh` checks it before LiteLLM starts when the variable is set. The matched value is logged once per backend and value (`backend MRCONFIGID accepted: …`, logger `kubetee.attestation`), reported by `breaker_state()`, and returned on responses with backend evidence as `X-KubeTEE-Backend-Mrconfigid` and `X-KubeTEE-Backend-Mrconfigid-Accepted` (`per-backend; <i> of <n>` or `default; 1 of 1`). Stdlib only. |
| `kubetee_attestation.py` (verification streams) | A streaming request with `X-KubeTEE-Proof` (non-empty) or a valid `X-KubeTEE-Nonce` (exactly the requests the response hook attaches verification to) is never continued on another provider after the router has handed the stream to the proxy. `StreamAttempt.fallback`/`.retry` (the entries the chat, `/v1/messages` and Responses stream wrappers use to recover a stream they already returned) mark their walk, and the logger's `async_pre_call_check` refuses, before the call, a hop from a KubeTEE-served stream to any row that is not KubeTEE, or between two known, different providers (`served_backend`'s classification). The same deployment is never refused. A hop between two KubeTEE pods continues (known gap, by decision 2026-12-14: the backend labels and proof statement then still name the first pod). The refusal (412) is never retried; the other provider never receives the prompt. With no hop left the client gets a 503 naming the reason with the stable code `kubetee_verified_stream_not_continued` (chat: SSE `error` frame with `provider_specific_fields.kubetee_error_code`, then `[DONE]`; `/v1/messages`: an Anthropic error body). A check that fails to read the request leaves the stream unchanged (fail open); a verification row that cannot be classified lets only itself continue (fail closed). Requests without verification, non-stream requests and fallbacks before handover are unchanged. Also: when upstream rebuilds a stream's headers for the deployment that served (`_stream_response_headers`), `X-KubeTEE-Provider` is recomputed from that deployment. |
| `kubetee_acme.py` | Guest-generated TLS key (ACME mode: `KUBETEE_ACME_DIRECTORY` set, measured). `kubetee-entrypoint.sh` runs it before LiteLLM: a new P-256 key in guest memory at every container start, certified through dns-persist-01 (the static `_validation-persist` TXT record names the ACME account, so the guest holds no DNS credential; the account key comes from the sealed bundle and is deleted once used). Renewal is a container restart: `GET /kubetee/tls-renewal` answers 503 once the serving certificate is due (between two thirds and seven ninths of its lifetime, at a point set by the SHA-256 of the key, so replicas do not restart together) or cannot be read, and the ACME-mode liveness probe points at it. Outside ACME mode it always answers 200, since a restart cannot renew a pair the KBS delivers. |
| `kubetee_binding.py` | The `kubetee.attestation.v1` `report_data` construction (fixed-template JCS statement -> SHA-256, zero-padded to 64 B) plus the served keyset built from the TLS leaf, AND the legacy `SHA512(nonce)` construction (the wire default). Conformance vectors pinned in `tests/test_litellm/tools/kubetee-litellm-overlay/test_kubetee_binding.py` against `kubetee-subnet/docs/ATTESTATION-SPEC-v2.md` section 4. **Wire default stays legacy** (`report_data_input: "sha512(nonce)"`, no `keyset`/`bindings`) until the gm-miner switch PR is accepted upstream and gm-miner is redeployed; `KUBETEE_ATTESTATION_V1=1` flips the quote binding to the v1 statement and adds the v1 bundle atomically. |
| `sitecustomize.py` | Loads the east-west client chain into the shared SSLContext when `ssl.create_default_context` is called with the east-west CA. Also imports the keyless self-hosted Firecrawl patch in each proxy worker. |
| `kubetee_firecrawl_self_hosted.py` | Allows Firecrawl search without a credential only when the complete request URL is not the canonical Cloud endpoint. Cloud still requires a key, server-managed-key destination checks stay intact, and caller-supplied keys and headers are preserved. |
| `kubetee_health_latest.py` | Replaces both latest-health SQL constants with name-first ordering. The public model hub keys health by model name, so the newest row must win even when legacy and UUID deployment IDs coexist. Retained: upstream v1.108.9 still uses `DISTINCT ON ("model_id", "model_name")`. |
| `kubetee_gamma_hotkey_auth.py` | Gamma V1.3 btauth/1 middleware (one LiteLLM team per hotkey). Requests without `X-Bittensor-*` headers, including every `sk-` key, reach LiteLLM untouched. A signed request is verified (401 `gamma_auth_failed`, 503 `gamma_auth_unavailable`), loses every caller credential header, and then: `POST /key/generate|update|block|unblock|delete` and `GET /key/list` are forwarded with the verified hotkey (never the signature) to the reconciler's `/v1/key-admin/{action}`; other management routes (`/key/*`, `/team/*`, `/user/*`, `/model/*`, `/global/*`, `/config/*`, ...) get 403 `forbidden`; everything else goes to native LiteLLM with the hotkey's derived btauth key as `Authorization`. Only for signed callers, LiteLLM's budget refusal (402) and its refusal of the injected key (401: never funded or blocked) become 402 `{"error": "insufficient_balance"}`; only those error bodies are buffered (64 KiB bound), everything else streams untouched. Also serves `GET /gamma/balance?hotkey=` (signed, own hotkey only, read in-process from native `/team/info` with the derived key, exact decimal strings, unknown reads zeros), and public `GET /gamma/services.json` and `/gamma/openapi.json` (CORS `*`; the document's `keys` block maps `btcli service key {create,list,revoke}` to `generateKey`, `listKeys` and `deleteKey`; the spec is LiteLLM's own `app.openapi()` filtered to the 12 customer operations with `btauth` security). No account lookup, balance pre-check or body cap. |
| `kubetee_gamma_hotkey_bindings.py` | Opt-in loader for the middleware. `KUBETEE_GAMMA_AUTH_FACTORY=<module>:<callable>` names the factory (in this image `kubetee_gamma_gateway:build`) that returns exactly `verify_identity`, `key_for_hotkey`, `receiver_hotkey`, `netuid`, `reconciler_url`, `reconciler_client`, `public_base_url`. Unset: nothing is imported and the app is untouched. `sitecustomize.py` calls `install_on_import()`, which attaches the middleware right after `litellm.proxy.proxy_server` is imported in a process (a broken factory makes that import fail); `kubetee-entrypoint.sh` runs `assert_installed(app)` before exec when the factory is configured. |
| `kubetee_gamma_gateway.py` | The btauth/1 factory, deployed as `KUBETEE_GAMMA_AUTH_FACTORY=kubetee_gamma_gateway:build`. Verifies btauth/1 with the bittensor SDK (receiver = our service hotkey, SR25519 senders, a `SET NX PX` replay store shared by every replica through Redis or Redis Sentinel), derives a hotkey team's btauth key as `sk-kubetee-gamma-v1-` + HMAC-SHA256(bridge secret, `<namespace>\0<hotkey>`), and opens the mTLS client to the reconciler. `build()` reads only `KUBETEE_GAMMA_*` variables (listed in the module docstring); secret files, Redis and TLS material are used on first use. It holds the bridge secret, never the LiteLLM management key. |
| `kubetee_code_guard.py` | Refuses LiteLLM custom-code guardrails. Upstream compiles PROXY_ADMIN-supplied Python with RestrictedPython and runs it in the gateway process (`POST /guardrails/test_custom_code`, guardrails of type `custom_code` from the config or the database); the proxy admin is the operator, and one sandbox escape would reach the gateway's keys and attestation agent. Every path compiles through `custom_code.sandbox.compile_sandboxed`, which this module replaces right after the sandbox module executes with one that raises `SyntaxError` for every source except upstream's built-in response-rejection constant. Unconditional; `kubetee-entrypoint.sh` asserts it. |
| `kubetee_metrics_auth.py` | Opt-in (`KUBETEE_METRICS_SUBJECT`, plus `KUBETEE_METRICS_AUDIENCE` and `KUBETEE_METRICS_ISSUER`). Upstream `/metrics` accepts only LiteLLM `sk-` keys; this replaces `PrometheusAuthMiddleware`'s decision on `/metrics` with verification of the guest-minted Kubernetes token: RS256 by a cluster service-account signing key (`/openid/v1/jwks` on the in-cluster API server, TLS 1.3 pinned to the service-account CA), exact issuer, audience and subject, validity window. Every other credential gets 401, so no customer key reads gateway-wide usage. Signing keys are re-read at most once a minute for an unknown `kid` and at least hourly; keys that cannot be re-read are dropped. `kubetee-entrypoint.sh` asserts it when configured. |
| `kubetee_skill_download_gate.py` | Always on. The Skills Hub list stays public (`/public/skill_hub`, `/claude-code/marketplace.json`, the Agent Skills index are untouched); a download needs a credential. On `/claude-code/plugins/{name}/archive/{digest}.zip`, `/skill-hub/skills/{name}/archive`, `/skill-hub/skills/{name}/content` and `/v1/skills/{id}/archive` a request without `Authorization`, `x-litellm-api-key` or the configured `litellm_key_header_name` (LiteLLM's own `marketplace_key_header_present`) gets 401, `WWW-Authenticate: Bearer`, a LiteLLM error body (`auth_error`). A credential is verified with LiteLLM's `header_key_caller` (`/v1/skills/{id}/archive` checks none itself) and a refusal is sent as LiteLLM renders it. Installed innermost, inside btauth/1, so a btauth/1 caller is checked with its derived key and a hotkey that never paid gets Gamma's 402 `insufficient_balance`. Stock `claude_code_marketplace_auth_required` cannot do this: it also empties the public list. sitecustomize installs it after btauth/1 (its import hook composes with that one) and the entrypoint asserts it. |
| `kubetee_skill_scanner_trust.py` | Opt-in (`KUBETEE_SKILL_SCANNER_EASTWEST_HOSTS`, exact hostnames). Upstream's Skills Hub scan client verifies with public web PKI only (`ssl_verify=True`) and has no CA setting. For the named hosts the scan is sent over mutual TLS 1.3 that trusts the east-west CA alone and presents the east-west client identity; missing material or a non-HTTPS endpoint fails the scan. Other endpoints keep upstream's client. sitecustomize installs it and the entrypoint asserts it when the variable is set. |
| `kubetee_videos.py` | Always on, four fixes on `/v1/videos`. **Download headers:** upstream's `GET /v1/videos/{video_id}/content` (and `/videos/{video_id}/content`) returns its own `Response` for the MP4 bytes, so FastAPI dropped every header the gateway put on the injected response: the `x-litellm-*` headers and every callback header, the `X-KubeTEE-*` evidence and proof headers included. The download's endpoint is wrapped so its response also carries those headers, as every route that does not return its own response does; the download's own content type, length and disposition are kept. A valid `X-KubeTEE-Nonce` on the download therefore returns the fresh evidence it mints (the request counts against the fresh-mint limit as before). The wrapper replaces the route's endpoint on the module router before `proxy_server` includes it (the same after-import callback as the reference fix below, one per module); in a process that loaded the proxy first (importing `kubetee_attestation` does), the app's copies of the routes are wrapped in place. `assert_installed` checks both download routes of the real app. **Billing:** upstream rebuilds the create call's logged `litellm_params` from the request alone, so a per-second price on the deployment's `litellm_params` (the only place the admin API keeps a price since 1.112: it strips pricing from `model_info` on every write) never marks the call custom-priced, and the call is logged at $0 with `No cost information found for video model ...`. Before the create request is sent, the module copies the deployment's own pricing fields, as the router registered them under the deployment id in `litellm.model_cost`, onto the logged call (request bodies cannot carry prices: the proxy refuses them with 401). Billing is `usage.duration_seconds` (the backend's `seconds` echo) times `output_cost_per_video_per_second`, at create. **References:** the proxy reads multipart into a dict that keeps only the last `input_references` value, and the hosted_vllm config then sent that `UploadFile`'s repr as a string (vLLM-Omni 400 `Expected UploadFile`). The video endpoints' body reader now reads every `input_references` upload in form order (filename and content type kept), and the hosted_vllm create request sends one `input_references` file part per upload. A single `input_reference` and non-file values keep upstream's behaviour. **Billed length = generated length (refused with a 400 before anything is sent or billed):** the charge is the backend's `seconds` echo, which is the request's `seconds` or `"4"` when absent, but vLLM-Omni MiniMax H3 (deployed `14d4fb9b76a5`) takes the length from `extra_params.target.duration_seconds`, then `extra_params.duration_seconds`, then `extra_params.duration` (the request's `extra_params` replace the `duration` that `seconds` sets), then `num_frames`, then its default of 209 frames (8.7 s; 124 for Ref2VA), and makes `num_outputs_per_prompt` (1-10) clips per charge. So: `seconds` is required and must be a whole number (the backend's own format); `extra_params.{target.duration_seconds,duration_seconds,duration,seconds}` must each equal it exactly; `num_frames` (top level or in `extra_params`) is refused; every output-count key (`num_outputs_per_prompt`, `num_outputs`, `n`, `num_videos`, `video_count`, `batch_size`) must be 1 at the top level, in `extra_params` (object or JSON string) and under `extra_params.target` (the backend reads only the top-level `num_outputs_per_prompt`, up to 10 clips). Output dimensions come only from the top-level `size=WIDTHxHEIGHT`, or the default canvas from `aspect_ratio` (at most 768×1344 pixels). Every other key the backend lets set them is refused: top-level `width`, `height`, `short_edge` (and `resolution`, `video_params`, `canvas`); in `extra_params`, which override the top level, `size`, `width`, `height`, `short_edge`, `aspect_ratio`, `resolution`, `canvas`, `latent_upscale`, `regenerate`, and the same dimension keys under `extra_params.target`. A `continue_from` request must name `size` or `aspect_ratio` (otherwise the backend keeps the source clip's canvas). `size` is capped at 2K because the price is flat per second and the backend sets no size limit (it only floors each edge to a multiple of 32): after that flooring, either edge above 2560 or width × height above 2560 × 1440 is refused (`2560x1440` and `1440x2560` pass). Nothing is rewritten: a request either names one length or is refused. Price is flat per second (no resolution tiers in `pricing.json`); the 2K cap above bounds what one second can cost to make. Requests the backend can only fail after the charge are refused the same way: `seconds` below 4; above 15, or with `extra_params.long_video: true` above 30 in full mode (text-to-video, first/last-frame) or 300 in Ref2VA continuation; a non-boolean `long_video` or unknown `long_video_mode`; text-to-video (no reference) without `aspect_ratio`. The generated clip snaps up to H3's 17n+5 frame grid, at most 16 frames (0.67 s) beyond the billed `seconds`. sitecustomize installs it after each target module executes; `kubetee-entrypoint.sh` asserts it, the download routes of the app included. |
| `kubetee_privacy.py` | Always on. Privacy invariants `kubetee.gateway.privacy-invariants` (versioned list in `INVARIANTS`). **Spend-log rows:** both row builders (the Rust ledger's row input and the legacy builder) write `messages`, `response` and `proxy_server_request` as `"{}"` and drop MCP tool arguments and results, error message text and tracebacks, guardrail and eval text, vector-store queries and results, the requester IP, client `x-` headers and client metadata echo; cost, tokens, model, key and team ids, tool and server names, cost info, the MCP session id (LiteLLM binds it to the key that opened the session, so it authorizes nothing alone) and the error class stay. The client's User-Agent header value stays, cut to 512 characters (`USER_AGENT_MAX_CHARS`), as the metadata `user_agent` field (set by the proxy from the header, overwriting any client value) and as LiteLLM's automatic `request_tags` entry. The prompt storage gate always answers no, whatever the config, database, environment or key/team metadata says. **Redaction:** `should_redact_message_logging` always answers yes and the key/team `allow_client_message_redaction_opt_out` flag always reads false, so the `LiteLLM-Disable-Message-Redaction` header and request opt-outs have no effect. **Callbacks:** every callback that exports (key, team, database or config integrations, guardrails, and any module not named in `_IN_PROCESS_MODULES`) receives a scrubbed copy, through `CustomLogger.redact_standard_logging_payload_from_model_call_details` and, because some dispatch sites pass the live details, through a wrapper on each subclass's logging hooks (pre-call, post-call, stream, success, failure, failed attempt; installed by `CustomLogger.__init_subclass__`). In-process consumers, named module by module, keep theirs: the proxy's accounting, limits, routing and spend-log writer (whose rows are scrubbed above), LiteLLM's Prometheus logger (labels unchanged), the proxy's alerting logger (its outage check needs the real exception's status code; its alerts carry no request text, below) and the measured overlay loggers. Legacy string-named integrations, bare function callbacks (except the alerting slow-response check, which quotes no messages) and V2 exporters (the S3 logger), which read the live call details, are dropped from both dispatch lists (`get_combined_callback_list` and the pre/post-call `_input_callbacks`). An exporter's `logging_hook`/`async_logging_hook` (which receive the live details and replace them with what they return) are not called. Each callback that is not dispatched, receives a scrubbed copy or has its `logging_hook` skipped is reported once at WARNING on the `LiteLLM Proxy` logger, by class (or function or string name) and module only, never call details; at most 256 are named. **Logging integrations on keys, teams and requests:** an admin write that adds or changes one is refused with HTTP 400 naming the field, compared with the row's stored metadata in JSON form (so `true` does not stand for `1`), so a write that resends the stored setting unchanged (the admin UI resends it on every save; `PATCH /team/{id}` merges the stored metadata before validating), reorders or removes stored `logging` entries (compared whole) or `callback_settings` list items, or clears it passes: key metadata `logging` or `callback_settings` (`credential_reference_rejection`, run by every key write and bulk user creation with the key's stored `logging` entries; `raise_on_logging_credential_change` supplies the rest of the stored metadata), team metadata `logging` or `callback_settings` (`enforce_output_token_estimates_are_admin_only`, run by `/team/new`, `/team/update` and `PATCH /team/{id}` with the stored metadata; its parameter names and the endpoints' `entity="team"` calls are checked at start-up, so an upstream rename stops the gateway instead of opening the check), user metadata on `/user/update` (`prepare_metadata_fields`, with the stored metadata; LiteLLM never loads it), a top-level `logging` field (`set_object_metadata_field` and its `_set_object_metadata_field` alias, which project endpoints call; LiteLLM's request models on the pinned base drop the field, so this applies only if one accepts it), `POST /team/{id}/callback` (`_validate_team_callback`) and database writes of `default_team_settings`, `default_key_generate_params` or `default_team_params` (`ProxyConfig.reject_config_owned_writes`). Organization and project metadata `logging` is not refused: LiteLLM never loads it, and both are Enterprise features (refused with 403 without a licence). Keys and teams that already carry one keep serving: `key_and_team_logging_fields` no longer adds their callbacks or callback variables to the request, `resolve_tenant_otel_destinations` turns none of them into an OpenTelemetry destination, and each integration name is reported once. Request fields that name or configure one (`REQUEST_LOGGING_FIELDS`: dynamic callback destinations and credentials, per-call callback lists), in the body or a client metadata slot, are removed in `_strip_client_callback_credentials` and reported once per field name, not refused, so clients that send them by default keep working; LiteLLM's own request-body check already refuses the credential and destination fields with a 401 unless client-side credentials are enabled. Every logger the pinned LiteLLM source can register is classified in the module (`_IN_PROCESS_MODULES`, `_IN_PROCESS_V2_MODULES`, `_IN_PROCESS_FUNCTION_CALLBACKS`, `_EXPORTER_MODULES`, `_EXPORTER_BASES`, `_DROPPED_V2_MODULES`, `_DROPPED_CALLBACK_NAMES`), and `test_kubetee_privacy_callback_inventory.py` fails on a new upstream logger until it is. Request parameters reach an exporter only as scalar sampling and size settings (`_MODEL_PARAMETERS_KEPT`: temperature, top_p, max_tokens and its variants, n, stream, seed, penalties and similar); tool and function definitions, `response_format` schemas, `prediction`, `stop`, `user`, request `metadata`, `extra_body` and the built-in tool parameters are dropped from `optional_params`, the copies LiteLLM spreads over the call details, and `standard_logging_object.model_parameters`. **Alerts carry no request text:** alerting stays available (budget alerts, spend reports, outage, slow and hanging requests), and whatever the settings an alert says only identifiers and numbers. A failed call's alert (`ProxyLogging.post_call_failure_hook`) names the exception class, status code, model group and call id instead of the provider's error text, which can quote the rejected request field. A failed database call's alert (`failure_handler`) names the exception class and call type instead of the error text and 1000 characters of traceback. The slow-response alert never quotes the messages (`_response_taking_too_long_callback_helper`), whatever `turn_off_message_logging` says, and a failed cost-tracking alert names the model only. Sentry is never initialised (`initialize_sentry`), because it exports exceptions with their stack frames' local variables, so `sentry` as an alert destination is dropped. The config's `general_settings.alerting` loads only the destinations the proxy sends to itself (`ALERT_DESTINATIONS`: `slack`, `ms_teams`, `email`, `webhook`); LiteLLM would load any other name as a logging integration past the callback allowlist, so `ProxyConfig._load_alerting_settings` skips it and the startup check refuses it. Client `alerting_metadata` is kept on purpose. **Guardrails:** `InMemoryGuardrailHandler.initialize_guardrail` refuses any type outside `ALLOWED_GUARDRAILS` (`tool_permission`), so guardrails that call an outside service cannot be created from the config, the database or the admin API. `initialize_callbacks_on_proxy` (which loads `litellm_settings.callbacks` and the legacy `litellm_settings.guardrails` default-on callbacks, from the config or settings stored in the database) loads only `prometheus` and the overlay loggers; other names are logged and skipped. The live call details are never changed, so measured MCP billing still reads the crawl job id. **stdout:** a request's `litellm_request_debug` is ignored, and LiteLLM's three loggers drop records below INFO. **Startup:** `kubetee-entrypoint.sh` runs `python -m kubetee_privacy "$@"` before LiteLLM starts. It replays `docker-entrypoint.sh`'s component choice (only the `proxy` component passes) and reads the config path with LiteLLM's own click command (`-c`, `--config`, `--config=`, `-cPATH`, last one wins), so it checks the file LiteLLM loads. A key the config file sets is owned by the config, so a value stored in the database for it is never applied: the check therefore requires each setting the database could otherwise turn on as a literal safe value (a string such as `os.environ/X` is refused). Required: `store_prompts_in_spend_logs: false`, `turn_off_message_logging: true`, `log_raw_request_response: false`, `success_callback` and `failure_callback` (`[]` or allowed entries), `cache`, `set_verbose` and `json_logs_include_request: false`, `custom_prometheus_metadata_labels: []` and `disable_requester_ip_address_logging: true` (no `spend_logs_metadata_fields` pin: the row scrub alone keeps MCP names and the session id and drops arguments and results). It refuses an `include`, legacy `litellm_settings.guardrails`, `spend_logs_prompt_storage`, a callback outside `prometheus` and the overlay loggers, an `alerting` entry outside `ALERT_DESTINATIONS`, and a guardrail type outside `tool_permission`; and an environment with `CONFIG_FILE_PATH`, `WORKER_CONFIG` or `LITELLM_CONFIG_BUCKET_NAME`, `STORE_PROMPTS_IN_SPEND_LOGS`, `LITELLM_LOG=DEBUG`, `USE_DDTRACE=true`, `LITELLM_OTEL_V2` in any letter case set to anything pydantic reads as true, or `--debug`/`--detailed_debug` (flag or `DEBUG`/`DETAILED_DEBUG`). Each refusal names the setting. sitecustomize installs the patches after each target module executes (aliases imported earlier are rebound); `kubetee-entrypoint.sh` asserts them. No stream buffering: the scrubs run on logging copies after the call. |
| `kubetee_privacy.py` (stdout and stderr) | Always on, invariant `stdout-exception-text`. The guest's stdout and stderr are readable by the host and collected outside the guest, and a provider's error text quotes the request it rejected (an invalid `role`, an invalid `response_format` schema, a validation dump with the `input` value). LiteLLM writes that text on every failed call: the router's attempt line and fallback line, the proxy's failure line and its traceback. Once the gateway serves requests, no exception text reaches stdout or stderr. **Where it runs:** a log record factory (every logger of the process: LiteLLM, Uvicorn, asyncio, httpx, the overlay), the same scrub as a filter on LiteLLM's three loggers and its handler (it also covers a record's extra fields, which a JSON formatter prints), and the ways Python prints an exception without logging: `sys.excepthook`, `threading.excepthook`, `sys.unraisablehook` and `traceback.print_exception` (so also `traceback.print_exc` and `logging.Formatter.formatException`). LiteLLM's JSON-mode exception printers, which log `str(exception)`, are replaced by the same hooks. `logging.raiseExceptions` is off, because logging's report of a formatting error prints the record's message and arguments. **What a line shows instead:** `[withheld]` in place of the text, then fixed fields, `[kubetee_privacy: class=litellm.exceptions.BadRequestError status=400 provider=openai model_group=<group> litellm_call_id=<uuid>]`: the exception class, the HTTP status and provider the exception carries, and the model group and call id of the request the task serves. A traceback keeps its frames (file, line, function) and class names, and loses the messages, the source lines and the notes. **LiteLLM's own lines** (logger `LiteLLM*` or `litellm*`, not written by an overlay module): its log calls pass values as %-arguments, so the template is upstream source text and the arguments are the data. A line about a failure (it carries an exception, is at ERROR or above, has a template that names a failure, or an argument that reads as exception text: a class name ending in `Error` or `Exception`, a traceback, `Error code: NNN`, or text of an exception seen in the last two minutes) keeps its template, and every argument is gated: a number stays; a string stays only if it is a configured model group, deployment model, deployment id or provider, a `litellm.<function>` name or a UUID. The configured names are read from the proxy's router when a request arrives and when the app's startup completes, at most every 15 seconds; until the first read every string is withheld. So a model name or call id a client made up is not printed. A message with no arguments that reads as exception text is replaced whole by `log text withheld`. **Every other line** (Uvicorn, asyncio, httpx, the overlay modules) keeps its own text; an exception passed as an argument, and an argument that repeats the text of an exception the scrub has seen, is withheld, unless the argument is itself something the gate above lets through: a configured name, a UUID, or a `litellm.<function>` name. The call id is the gateway's own (invariant `call-id-generated`, next row), so the request id on the `kubetee_error_text` line is never a client's value. The gate does not know whose a UUID is: another id that a client chooses and shapes as a UUID (a session id, a trace id, a response, file or batch id) is printed when a line logs it as a whole argument. So the line `kubetee_error_text` writes for a rewritten error keeps `request_id`, `status`, `model_id`, `backend_model` and `model_group`; a `backend_model` that no deployment has is withheld when it repeats exception text, and `model_id` is then the key to find the deployment by. asyncio's report of an unhandled exception keeps its first line (the rest is `repr(task)`, which quotes the exception). **Before the gateway serves** (until the proxy app's ASGI startup completes, or the first request), records are unchanged: nothing can quote a request that has not arrived, and a failed start keeps its full error text. `assert_installed` checks the factory, the filters, the four hooks and the startup signal. **Nothing a record waits for:** a log record is created wherever Python runs a finalizer (the collector runs between two bytecodes, also inside the scrub and inside a handler's `emit`), so the scrub holds no lock that a record could wait for, on its own thread or on another, and while a record is written it reads neither the router's registry (which has a lock of its own) nor a lazy LiteLLM attribute (which would import a module). The memory of seen exception text is two generations of dict entries, each step one dict operation. A text is matched for two minutes, with one bound: a generation also turns when it holds more than 16384 pieces (24 characters each, about 390 KB of distinct exception text) or more than 256 short texts, and a text is dropped at the second turn after it was recorded. So under a burst that records more than that within two minutes of a text, the text stops matching earlier; it is always kept until at least 16384 further distinct pieces or 256 further distinct short texts have been recorded. **Not covered:** text written straight to the file descriptors (`print`, `warnings`, a subprocess such as the Prisma engine, native code), an access log (off in the deployed gateways), and a line that is not about a failure. What a client receives is unchanged. |
| `kubetee_privacy.py` (call id) | Always on, invariant `call-id-generated` (2026-12-15). **The gateway generates the id of every call** (`litellm_call_id`, a UUID). LiteLLM takes it from the client's `x-litellm-call-id` header when that is at most 256 characters, and on routes that hand the body on as it came (batches, files, fine-tuning) from a `litellm_call_id` in the body. The id is stored in the spend-log row (the `litellm_call_id` column, and `request_id` when the response has no id of its own: embeddings, a failed call), named on log lines and returned in the `x-litellm-call-id` response header, so a client could put text of its choice in each of them, and put any number of calls under one id. Now the function every route reads the header through (`resolve_litellm_call_id`, patched before a route module binds it) answers as it does for a request without the header, and a `litellm_call_id` in request data that is not this call's own is taken out in three places: where the common request processor takes the data and where LiteLLM adds its own fields to it (`add_litellm_data_to_request`) it is removed, and LiteLLM generates one as for a body without it; where a failed call is logged the gateway puts its own id in its place, because LiteLLM gives an id only to some of the failures that have none: the id of the call LiteLLM set up for that data (the one the response header answers with), or a new UUID when it set up none. Request data holds one in two places: the field itself, and `litellm_params.litellm_call_id`, which the spend-log row falls back to when the call has no id (a call refused before LiteLLM set it up, with the body as the row's data); that one is removed in all three places. An id is the call's own when the gateway generated it while handling this request, or when it is the id of a call LiteLLM set up: the id of the logging object in the same request data (a client cannot send that object), or of one set up earlier in the same request. The second covers the routes that make the id themselves and never read the header (the generic pass-through, an MCP operation). **Pass-through:** the generic pass-through moves every LiteLLM parameter of the body, `litellm_call_id` among them, under `litellm_params` of what its callbacks receive; that one is removed where the route builds it. No row took it (a pass-through call always has an id, and the row reads the fallback only without one), but it was text of the client's choice handed to every callback. **Ignored, not refused:** a client that sends one keeps working, and the response header carries the gateway's id. The first ignored header and the first unused field of each kind are each reported once at WARNING, without the value. The header is always a client's. An unused field is a client's, or an id LiteLLM set itself before it set up the call (an MCP tool listing that fails, a WebSocket turn, a failure logged without a call): the two cannot be told apart, and the WARNING says so. **What a client loses:** it can no longer choose the id its call is stored and logged under; it reads the id from the response header. No KubeTEE client sends one: the skills client reads the id from the response header, and the other KubeTEE clients do not use the call id. Billing does not key on it: prepaid (Gamma) billing reads the key's spend and the response cost, measured MCP billing its own tool-call metadata. **Startup:** `assert_installed` fails if the function, or the alias of it that any LiteLLM module holds, is not the patched one, if the patch that records the id of a call LiteLLM sets up or the pass-through patch is missing, if the function answers a client's value with anything but a new UUID, or if request data keeps a client's id, in the field or under `litellm_params`. **Not covered:** `metadata.litellm_call_id` in a body is request metadata, not an id LiteLLM uses (spend-log rows drop the client's metadata echo); the other ids a client chooses (`x-litellm-session-id`, `x-litellm-trace-id`, response, file and batch ids) are unchanged. |
| `kubetee_error_text.py` | Always on (2026-12-13). Errors returned to clients on client routes (inference, `/v1/search/*`, batches, files, vector stores, `/anthropic/*`, the MCP gateway) keep the field and the reason but lose backend internals: the `litellm.*Error: …Exception -` chain, engine tracebacks and source paths with line numbers, log timestamps, raw pydantic dicts (turned into `messages[0].role: … (got 'wizard')`, with `param` filled), provider envelopes (`Error code: 400 - {'detail': …}`), JSON Schema metaschema dumps, the router's fallback narration (internal row names, other groups' fallback config, the error repeated), cooldown deployment ids, internal hosts and private IPs, and the backend model string (replaced by the model group). A client's own paths and version strings stay. HTTP status and `type` never change; `code` takes the provider's own envelope `code` member, or `context_length_exceeded` for a 400/413 context-length reason (echoed client values ignored), only where it merely echoed the status. `provider_specific_fields` keeps only a guardrail's `detection_message`/`guardrail_name`/`guardrail_mode`, and the detection message is added to `message`. Every error object carries `request_id` (= `x-litellm-call-id`, added when absent), and one WARNING line on `LiteLLM Proxy` records the rewrite under it (status, route, type, code, row id, backend model, model group, classes of detail removed, SHA-256 prefix and length of the original) with no error text, in line with `kubetee_privacy`'s rule that request content stays off stdout. JSON error bodies, `{"detail": {"error": …}}`, string errors (kept as strings), SSE `data:` error frames (chat, Responses `response.failed`, Anthropic), failed Responses objects and MCP JSON-RPC errors are rewritten (a failed MCP tool result loses only in-cluster hosts and system-root paths: it is the tool's own report); streams are not buffered, and a successful Responses or MCP body is buffered up to 1 MiB (larger ones pass untouched, unless their first 1 MiB shows a real failure: then up to 8 MiB, cleaned). Public KubeTEE names (`llm.kubetee.ai`, `kbs.kubetee.ai`) stay; `*.inference.kubetee.ai` backend names, cluster names, bare service URLs and private addresses go. A failure inside the cleaner sends the original status, type and code with a generic message. `x-litellm-model-api-base`, `x-litellm-model-name`, `x-litellm-fallback-errors` and every `llm_provider-*` header are dropped from every response; `x-litellm-model-id` (session-affinity checks), the retry/fallback counts and the proof headers stay. Admin routes keep their full text. Outermost middleware, kept first even when btauth/1 is added later; installed when `proxy_server` is imported; `kubetee-entrypoint.sh` asserts it. |
| `kubetee_import_hooks.py` | The after-import finder the two modules above use: the callback runs right after the target module executes, before any importer binds its names. |

## Registration

In the Fleet values (oakland overlay only — a failed callback import
crashes the proxy at startup):

```yaml
proxy_config:
  litellm_settings:
    callbacks: ["dynamic_rate_limiter_v3", "prometheus",
                "kubetee_attestation.kubetee_attestation_logger",
                "kubetee_route_guard.kubetee_route_guard_logger",
                "kubetee_health_latest.kubetee_health_latest_logger"]
```

Registration is import-time; the entry point instance names are
`kubetee_attestation_logger`, `kubetee_route_guard_logger` and
`kubetee_health_latest_logger`.

`kubetee_glm_effort` was retired on 2026-12-09: it matched only the
pre-`-tee` GLM names. Remove `kubetee_glm_effort.kubetee_glm_effort_logger`
from both gateways' `callbacks` before deploying an image without it; a
listed callback that cannot be imported stops the proxy at startup.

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
   (`avideo_list` block rule, `KubeTEEAttestationLogger`, 404 status),
   and retired modules (`kubetee_pricing`, `kubetee_gamma_credit_guard`,
   `kubetee_glm_effort`) stay absent.
2. Smoke test: modules import cleanly against the pulled base image
   (`docker run base python -c "import kubetee_route_guard, ..."`).
3. Post-push verify: modules import from the venv site-packages inside the
   pushed image, and file sizes are printed for the build log.

Pull requests targeting `kubetee-prod` run the same tests and build the image
locally without login, publishing, or signing. Only pushes and manual dispatches
on `kubetee-prod` publish and sign an image. Production deployment is always a
separate, reviewed measured-allowlist and Fleet change.

## Rebuild a release and compare its digest

The image build is reproducible: the same commit gives the same image digest
on any machine. `build-image.sh` is the one definition of the build. CI
publishes with it, and you can run it yourself.

You need:

- `git`, `tar`, `python3`, `curl` and `jq`;
- Docker with buildx. The build runs for `linux/amd64`; on another host
  architecture Docker needs emulation for it;
- `cosign` 3.0.5 or later, to read the source commit from the signed
  provenance;
- network access to GHCR, Docker Hub and PyPI, which must still serve the
  pinned inputs listed below.

```bash
# The released image as tag@sha256, from the signed measurements document.
# For another release: IMAGE=ghcr.io/kubetee-ai/litellm-database:<tag>@sha256:<digest>
IMAGE="$(curl -fsS https://kubetee.ai/.well-known/tee-measurements.json | jq -r .provenance.image_ref)"

# 1. The commit the release was built from, read from its signed provenance.
COMMIT="$(cosign verify-attestation --type slsaprovenance "$IMAGE" \
  --certificate-identity https://github.com/KubeTEE-AI/litellm/.github/workflows/build-litellm-overlay.yaml@refs/heads/kubetee-prod \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  | jq -r '.payload | @base64d | fromjson | .predicate.invocation.configSource.uri | sub("^.*@"; "")' | sort -u)"
echo "$COMMIT"

# 2. That commit, in a clone.
git clone https://github.com/KubeTEE-AI/litellm.git && cd litellm
git checkout --detach "$COMMIT"

# 3. Rebuild and compare with the published digest. The build time is the
#    commit time, so the shell must not set another one.
unset SOURCE_DATE_EPOCH
tools/kubetee-litellm-overlay/build-image.sh compare "$IMAGE"
```

`COMMIT` must be one commit id. `sort -u` folds the lines of an image that
carries its provenance more than once; if it prints two different commits,
stop there.

The last lines name both digests and say `SAME` or `DIFFERENT`; the exit
status is 0 only when they are equal. `$IMAGE` carries the digest, so the
comparison is with the digest in the measurements document, which is also the
one in the measured container policy, and not with whatever the tag names
today.

The image depends on the commit and on the inputs the commit pins. This is
what the script fixes so that the machine adds nothing:

- The build context is `git archive` of the commit, unpacked into a temporary
  directory: the files as committed, each with the commit time. The files in
  the checkout are not read, so their times and modes, the line-ending
  settings of the machine (`.gitattributes` here turns conversion off) and
  uncommitted edits do not reach the image. An old checkout gives the same
  digest as a new clone.
- No build cache. A cached step keeps the file times of the build that made
  it.
- BuildKit, pinned by digest, in its own builder (`kubetee-overlay-repro`).
- `SOURCE_DATE_EPOCH`, the commit time: the image `created` field and its
  history. With `rewrite-timestamp` BuildKit also lowers to it every later
  file time in the layers the build adds, which is everything the install
  step writes. It does not raise an older time; the copied files have the
  commit time because the archive gives it to them. The script refuses any
  other `SOURCE_DATE_EPOCH` unless `ALLOW_OTHER_SOURCE_DATE_EPOCH=1` is set,
  which builds something that is not the release.
- BuildKit's `compatibility-version`, so a later BuildKit can still give the
  same bytes.
- No buildx provenance or SBOM attestation in the image; the release gets its
  signature and provenance from cosign in the workflow.

The Dockerfile does its part: every `COPY` sets the file mode, `uv` leaves no
cache in the layer, and no path is left whose content depends on the order
the wheels install in.

These are the inputs the build downloads, each pinned in the commit:

| Input | Pinned by | Served by |
|---|---|---|
| Base image `ghcr.io/berriai/litellm` | digest, `BASE_DIGEST` in the Dockerfile | GHCR |
| `uv` binary, `ghcr.io/astral-sh/uv` | tag and digest, in the Dockerfile | GHCR |
| BuildKit, `moby/buildkit` | tag and digest, in `build-image.sh` | Docker Hub |
| Wheels | SHA-256 of each file, in `gamma_hotkey_sdk/requirements.txt` | PyPI |

Nothing in the build reads the clock or an input that is not in this table,
so the date of a rebuild does not change the result: a rebuild months later
gives the same digest for as long as those four are still served. When one of
them has been withdrawn the build fails; it does not give another image. The
equal digest has been checked on `linux/amd64` in CI and on an arm64 Mac
under emulation, in the days after the commit. A rebuild long after a release
has not been tried yet.

To see what differs between two builds, write each one to an archive and
compare them. The tool names the layer and the files:

```bash
tools/kubetee-litellm-overlay/build-image.sh oci /tmp/first.tar
tools/kubetee-litellm-overlay/build-image.sh oci /tmp/second.tar
python3 .github/scripts/kubetee_oci_diff.py /tmp/first.tar /tmp/second.tar
```

CI runs those two builds on every run, gives every overlay file in its
checkout an old time between them, and stops before anything is pushed if
their digests differ. A release tag is given only to the manifest the two
builds agreed on: the image is pushed by digest, the digest is checked, and
only then does that manifest get its tag.

This holds from the first release built with `build-image.sh`. Earlier tags
cannot be rebuilt to their digest: their builds set no `SOURCE_DATE_EPOCH`
and did not rewrite file times, left the `uv` cache in a layer, and kept a
`docs/` directory whose content depended on the order the wheels were
installed in. Their base image layers are the upstream ones, byte for byte,
and their signature and provenance still tie them to a commit.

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

# kubetee_videos refusals: each must be a 400 with the quoted message, and
# none appears in the key's spend (nothing is sent to the backend or billed):
V='{"model": "minimaxai/minimax-h3-tee", "prompt": "a cat", "aspect_ratio": "16:9"'
for body in "$V}" \
            "$V, \"extra_params\": {\"duration\": 15}}" \
            "$V, \"seconds\": \"4\", \"extra_params\": {\"duration\": 15}}" \
            "$V, \"seconds\": \"4\", \"num_outputs_per_prompt\": 10}" \
            "$V, \"seconds\": \"4\", \"extra_params\": \"{\\\"num_outputs_per_prompt\\\": 3}\"}" \
            "$V, \"seconds\": \"30\"}" \
            "$V, \"seconds\": \"4\", \"size\": \"4096x4096\"}"; do
  curl -s -X POST https://llm.kubetee.ai/v1/videos -H "Authorization: Bearer $KEY" \
    -H "Content-Type: application/json" -d "$body" | head -c 300; echo
done
# -> seconds is required / seconds is required / extra_params.duration (15) must equal seconds (4)
#    / num_outputs_per_prompt must be 1 / extra_params.num_outputs_per_prompt must be 1 / seconds must be at most 15
#    / size 4096x4096 is above the 2K output limit

# A paid create (seconds 4 = 4 x the per-second price) still queues:
#   -d "$V, \"seconds\": \"4\"}"  -> {"id": "video_...", "status": "queued", "seconds": "4", ...}
```

## Updating the modules

1. Edit the module in this directory.
2. Bump the `-kubetee.N` suffix (never reuse).
3. Merge a reviewed, passing PR to `kubetee-prod`, or dispatch that branch with a custom tag. A build publishes an image but never deploys it automatically.
4. Update `nim/eastwest/kubetee_attestation.py` (and `kubetee_binding.py`) in the root repo to match
   (source-of-truth sync), and the Fleet values if registration changed.
5. Update the policy allowlist if the image tag changed (see above).
