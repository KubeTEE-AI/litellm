#!/usr/bin/env bash
# Overlay and upstream regression tests against the exact pinned base image.
# build-litellm-overlay.yaml runs this script; run it locally the same way,
# from anywhere in the repository (needs docker and git):
#
#   .github/scripts/kubetee-overlay-tests.sh                     # every group
#   .github/scripts/kubetee-overlay-tests.sh test_kubetee_ear.py upstream-unit-filtered
#   .github/scripts/kubetee-overlay-tests.sh --list              # the plan, one group per line
#
# Every overlay test file runs whole, without -k, in its own container: a new
# test file is always run, and module patches in one file cannot leak into
# another. The upstream unit selections keep their -k filter in their own
# containers. Containers run in parallel, KUBETEE_TEST_JOBS at a time
# (default 4: the public-repository runner has 4 CPUs and 16 GB).
#
# A file that takes longer than the rest together is run in parts (parts_of):
# N containers, part K running every Nth collected test starting at the Kth,
# in the file's own order. Each part prints how many tests it runs and how
# many the file has, and the run fails unless the parts add up to the file.
#
# BASE_REPOSITORY and DEFAULT_BASE_DIGEST come from the workflow env in CI and
# default to the Dockerfile's pinned base. Test dependencies go to
# KUBETEE_TEST_DEPS: a fresh /tmp directory in CI, and locally a cache that is
# reused while uv.lock, pyproject.toml, the Gamma SDK, backend, release and pypdf
# pin requirements, the base digest and the uv image are unchanged.
set -euo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
SELF="$ROOT/.github/scripts/kubetee-overlay-tests.sh"
BASE_REPOSITORY="${BASE_REPOSITORY:-ghcr.io/berriai/litellm}"
DEFAULT_BASE_DIGEST="${DEFAULT_BASE_DIGEST:-$(sed -n 's/^ARG BASE_DIGEST=//p' tools/kubetee-litellm-overlay/Dockerfile)}"
BASE="${BASE_REPOSITORY}@${DEFAULT_BASE_DIGEST}"
UV_IMAGE=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a
if [ -n "${CI:-}" ]; then
  DEPS="${KUBETEE_TEST_DEPS:-/tmp/litellm-overlay-test-deps}"
else
  DEPS="${KUBETEE_TEST_DEPS:-${XDG_CACHE_HOME:-$HOME/.cache}/kubetee-overlay-test-deps}"
fi
JOBS="${KUBETEE_TEST_JOBS:-4}"
OVERLAY_DIR=tests/test_litellm/tools/kubetee-litellm-overlay
OVERLAY=/tests/test_litellm/tools/kubetee-litellm-overlay
COMMON=(-q -p no:cacheprovider --import-mode=importlib)
UNIT_K='azure_entra_credential or secret_reference_in_a_credential or resolved_client_auth_reference_still or routes_to_reader or routes_to_writer or passphrase_returns_none or streaming'
LAUNCH='import os, sys
sys.path[:0] = ["/workspace/test-deps", "/app/.venv/lib/python3.13/site-packages"]
import pytest


class Part:
    """KUBETEE_TEST_PART=K/N: every Nth collected test, starting at the Kth, in the order of the file."""

    def __init__(self, spec):
        self.k, self.n = (int(number) for number in spec.split("/"))
        assert 1 <= self.k <= self.n, spec
        self.line = None

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config, items):
        mine = [item for index, item in enumerate(items) if index % self.n == self.k - 1]
        config.hook.pytest_deselected(items=[item for index, item in enumerate(items) if index % self.n != self.k - 1])
        self.line = f"kubetee-part {self.k}/{self.n}: runs {len(mine)} of {len(items)} collected tests"
        items[:] = mine

    def pytest_report_collectionfinish(self):
        return self.line


part = os.environ.get("KUBETEE_TEST_PART")
raise SystemExit(pytest.main(sys.argv[1:], plugins=[Part(part)] if part else []))'

# parts_of FILE: how many containers an overlay test file is split over.
parts_of() {
  case "$1" in
    # About 3,400 tests against the real proxy app: longer than every other group together.
    test_kubetee_client_tls.py) echo 4 ;;
    *) echo 1 ;;
  esac
}

# groups_of FILE: the group of an overlay test file, or one group per part.
groups_of() {
  local parts part
  parts="$(parts_of "$1")"
  if [ "$parts" = 1 ]; then
    echo "overlay:$1"
  else
    for part in $(seq 1 "$parts"); do echo "overlay:$1@$part/$parts"; done
  fi
}

all_groups() {
  echo upstream-unit-filtered
  echo upstream-unit-selected
  echo upstream-unit-pdf
  for path in "$OVERLAY_DIR"/test_*.py; do
    groups_of "${path##*/}"
  done
}

# spec GROUP sets NET (on|off), WORKDIR, ENVS, ASYNCIO (auto|strict), TARGETS
# and KEXPR. Overlay files keep the flags their dedicated CI step had; files
# that only ran in the old -k filtered selection keep that selection's flags.
spec() {
  NET=on
  WORKDIR=/tests
  ENVS="PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True"
  ASYNCIO=auto
  KEXPR=""
  case "$1" in
    upstream-unit-filtered)
      WORKDIR=/tests/unit
      TARGETS=(/tests/unit/proxy/auth/test_auth_utils.py
               /tests/unit/proxy/db/test_routing_prisma_wrapper.py
               /tests/unit/proxy/guardrails/guardrail_hooks/test_tool_permission.py)
      KEXPR="$UNIT_K" ;;
    upstream-unit-selected)
      WORKDIR=/tests/unit
      TARGETS=(/tests/unit/llms/bedrock/passthrough/test_bedrock_passthrough_transformation.py
               /tests/unit/proxy/openai_files_endpoint/test_files_common_utils.py
               /tests/unit/test_router/test_router.py::test_team_byok_wildcard_is_served_before_a_proxy_wide_wildcard_of_the_same_name
               /tests/unit/proxy/common_utils/test_reset_budget_job.py
               /tests/unit/repositories/test_unit_of_work.py) ;;
    # The base's own PDF tests, on the pypdf the image pins.
    upstream-unit-pdf)
      NET=off
      WORKDIR=/tests/unit
      TARGETS=(/tests/unit/litellm_core_utils/test_token_counter.py)
      KEXPR="pdf" ;;
    overlay:test_*.py|overlay:test_*.py@*/*)
      local file="${1#overlay:}" part=""
      if [ "$file" != "${file%@*}" ]; then part="${file##*@}"; file="${file%@*}"; fi
      [ -f "$OVERLAY_DIR/$file" ] || { echo "no such overlay test file: $file" >&2; return 2; }
      if [ -n "$part" ]; then
        case "$part" in
          [1-9]/"$(parts_of "$file")") [ "${part%/*}" -le "${part#*/}" ] ;;
          *) false ;;
        esac || { echo "no such part of $file: $part (it has $(parts_of "$file"))" >&2; return 2; }
      fi
      TARGETS=("$OVERLAY/$file")
      case "$file" in
        # Release gates (registry matcher, SNP evidence, provider-invoice
        # metering, response-header latin-1): their own process, default env.
        test_kubetee_snp_evidence.py|test_mcp_provider_costs.py|test_kubetee_attestation_registry.py|test_kubetee_header_latin1.py)
          ENVS="" ;;
        # Response-priced MCP admission: replaces the global MCP server manager.
        test_mcp_charging_admission.py)
          ENVS="LITELLM_LOCAL_MODEL_COST_MAP=True"; ASYNCIO=strict; NET=off ;;
        # MCP trust lanes, including mutual TLS 1.3 to private MCP upstreams.
        test_kubetee_mcp_trust.py)
          ENVS=""; ASYNCIO=strict; NET=off ;;
        test_kubetee_gamma_hotkey_auth.py|test_kubetee_firecrawl_self_hosted.py)
          ENVS="PYTHONDONTWRITEBYTECODE=1" ;;
        # Imports the real proxy with the sitecustomize hook.
        test_kubetee_gamma_hotkey_bindings.py)
          NET=off ;;
        # Binds loopback fake Redis and Sentinel servers.
        test_kubetee_gamma_gateway.py)
          ENVS="PYTHONDONTWRITEBYTECODE=1"; NET=off ;;
        # Imports the real proxy with the sitecustomize hook, like the btauth/1 bindings.
        test_kubetee_skill_download_gate.py)
          NET=off ;;
        # Real proxy app, router and video handler against a fake backend transport.
        test_kubetee_videos.py)
          NET=off ;;
        # Wire vectors, a local fake instance and relay, evidence fixtures; the real router with the network replaced.
        test_kubetee_chutes_e2ee.py|test_kubetee_chutes_evidence.py|test_kubetee_chutes_ahead.py)
          NET=off ;;
        # The real proxy app over the same stand-in for Chutes; the client's check script over loopback TLS.
        test_kubetee_provider_evidence.py | test_kubetee_served_row.py)
          NET=off ;;
        # The same for Phala's and RedPill's service: a stand-in for both hosts behind the real client.
        test_kubetee_aci_evidence.py | test_kubetee_aci_evidence_proxy.py | test_kubetee_stream_evidence.py)
          NET=off ;;
        # Real session records and start files as fixtures; quotes verified against committed Intel collateral.
        test_kubetee_model_files.py)
          NET=off ;;
        # The real image dispatch and router; every Chutes answer comes from a mock transport.
        test_kubetee_chutes_image.py)
          NET=off ;;
        # Real proxy app, router and image dispatch billing the Chutes image rows; Chutes is a mock transport.
        test_kubetee_chutes_image_billing.py)
          NET=off ;;
        # Real proxy app, router and decisions handler on the Phala decisions rows; Phala is a mock transport.
        test_phala_decisions.py)
          NET=off ;;
        # Real proxy app and router on NEAR AI and Phala rows; both providers are stand-ins at the HTTP transport.
        test_near_upstream.py)
          NET=off ;;
        # The checks of NEAR AI's machines: its saved report, list and collateral, a stand-in for it, a local TLS server.
        test_kubetee_near_evidence.py | test_kubetee_near_evidence_proxy.py | test_kubetee_near_ahead.py)
          NET=off ;;
        # The real guardrail, MCP server manager and router; the decision model is a loopback server.
        # With "_evidence": the real proxy app; the providers are stand-ins in the test's own process.
        test_kubetee_mcp_decision_guard.py|test_kubetee_mcp_decision_guard_evidence.py)
          NET=off ;;
        # The real proxy app under uvicorn on loopback; the tool server and the model are loopback servers.
        test_kubetee_mcp_started_calls.py|test_kubetee_mcp_caller_key.py|test_kubetee_gamma_account_key.py)
          NET=off ;;
        # Imports the real logging, spend-log and proxy modules with the sitecustomize hook.
        test_kubetee_privacy.py)
          NET=off ;;
        # Real proxy app and router against local backends that echo the invalid value in their 400.
        test_kubetee_log_scrub.py)
          NET=off ;;
        # Real proxy app and router against a local backend; reads the pinned LiteLLM source for header reads.
        test_kubetee_call_id.py)
          NET=off ;;
        # Real proxy app and router; the failing row dials a closed loopback port.
        test_kubetee_fresh_mint_refusal.py)
          NET=off ;;
        # Reads the installed (pinned) LiteLLM source; imports only kubetee_privacy.
        test_kubetee_privacy_callback_inventory.py)
          NET=off ;;
        # The entrypoint's assertion lines in fresh interpreters, with the sitecustomize hooks.
        test_kubetee_entrypoint_asserts.py)
          NET=off ;;
        # Real proxy app under uvicorn on loopback, a default aiohttp client, a throwaway signing chain.
        test_kubetee_evidence_format.py)
          NET=off ;;
        # Imports the real proxy with the sitecustomize hook (error text middleware).
        test_kubetee_error_text.py)
          NET=off ;;
        # Real proxy app under uvicorn on loopback, with every overlay hook.
        test_kubetee_request_size.py)
          NET=off ;;
        # Real proxy app under uvicorn on loopback, with every overlay hook.
        test_kubetee_request_entries.py)
          NET=off ;;
        # LiteLLM's own patterns from the pinned source, and the real proxy app under uvicorn on loopback.
        test_kubetee_redaction.py)
          NET=off ;;
        # Real proxy app and router against a local backend, with the overlay's sitecustomize hooks.
        test_kubetee_client_tls.py|test_kubetee_client_tls_scan.py)
          NET=off ;;
        # Real proxy app and router against a local backend, with the content filter on a row.
        test_kubetee_content_filter.py)
          NET=off ;;
        # Real proxy app and router against local TLS servers.
        test_kubetee_token_count.py|test_kubetee_text_completion_tls.py)
          NET=off ;;
        # The base's PDF code on the pinned pypdf; no request leaves the process.
        test_kubetee_pypdf_pin.py)
          NET=off ;;
        # Fixture receipts and synthetic exchanges; the real router path with the network replaced.
        test_kubetee_redpill_receipts.py)
          NET=off ;;
        # RedPill's served quote, verified with the pinned library against committed Intel collateral.
        test_kubetee_redpill_quote.py)
          NET=off ;;
        # RedPill's served evidence and a synthetic gateway; the image's own custody libraries.
        test_kubetee_redpill_evidence.py)
          NET=off ;;
        # Synthetic releases and certificates; the pinned Sigstore library with the shipped trust root.
        test_kubetee_redpill_release.py)
          NET=off ;;
        # Real router and LiteLLM HTTP clients against local TLS backends; quotes verified with the
        # pinned library against committed collateral. Nothing leaves the container.
        test_kubetee_backend_pin.py|test_kubetee_backend_pin_router.py|test_kubetee_tdx_quote.py)
          NET=off ;;
        # Three local pods behind the real middlewares, a client from primitives and a WebCrypto client
        # under the image's own Node, over loopback; the real proxy app for the attestation route.
        # KUBETEE_REQUIRE_NODE=1: the WebCrypto tests fail, not skip, when the image has no Node 20.
        test_kubetee_client_e2ee.py)
          ENVS="$ENVS KUBETEE_REQUIRE_NODE=1"; NET=off ;;
        # The real btauth/1 middleware (bittensor's HTTP signatures) around the encryption layer.
        test_kubetee_client_e2ee_btauth.py)
          NET=off ;;
        # Real proxy app, router, content filter and accounting with the feature on, against a local
        # backend: each call plain and encrypted.
        test_kubetee_client_e2ee_proxy.py)
          NET=off ;;
        test_kubetee_metrics_auth.py|test_kubetee_code_guard.py|test_kubetee_eastwest.py|test_kubetee_acme.py|test_kubetee_skill_scanner_trust.py|test_kubetee_backend_mrconfigid_set.py)
          NET=off ;;
      esac
      if [ -n "$part" ]; then ENVS="${ENVS:+$ENVS }KUBETEE_TEST_PART=$part"; fi ;;
    *)
      echo "unknown group: $1 (see --list)" >&2
      return 2 ;;
  esac
}

pytest_args() {
  ARGS=("${COMMON[@]}")
  if [ "$ASYNCIO" = auto ]; then ARGS+=(-o asyncio_mode=auto); fi
  ARGS+=("${TARGETS[@]}")
  if [ -n "$KEXPR" ]; then ARGS+=(-k "$KEXPR"); fi
}

list() {
  local group
  for group in $(all_groups); do
    spec "$group"
    pytest_args
    printf '%s\tnetwork=%s\tworkdir=%s\tenv=%s\tpytest' "$group" "$NET" "$WORKDIR" "${ENVS:--}"
    printf ' %q' "${ARGS[@]}"
    printf '\n'
  done
}

run_group() {
  spec "$1"
  pytest_args
  local docker=(docker run --rm --user 0:0)
  if [ "$NET" = off ]; then docker+=(--network none); fi
  local pair
  for pair in $ENVS; do docker+=(-e "$pair"); done
  docker+=(-e LITELLM_MASTER_KEY=unit-test-key
           -e PYTHONPATH=/app/.venv/lib/python3.13/site-packages:/workspace/test-deps
           -v "$DEPS:/workspace:ro" -v "$ROOT/tools:/tools:ro" -v "$ROOT/tests:/tests:ro"
           -w "$WORKDIR" --entrypoint /app/.venv/bin/python "$BASE" -c "$LAUNCH" "${ARGS[@]}")
  "${docker[@]}"
}

sha256() {
  if command -v sha256sum > /dev/null; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi
}

install_dependencies() {
  mkdir -p "$DEPS"
  local key
  key="$({ echo "kubetee-overlay-test-deps 1 $BASE $UV_IMAGE"
           cat uv.lock pyproject.toml tools/kubetee-litellm-overlay/gamma_hotkey_sdk/requirements.txt \
             tools/kubetee-litellm-overlay/backend_pin/requirements.txt \
             tools/kubetee-litellm-overlay/release_pin/requirements.txt \
             tools/kubetee-litellm-overlay/pypdf_pin/requirements.txt; } | sha256)"
  if [ -d "$DEPS/test-deps" ] && [ "$(cat "$DEPS/.kubetee-key" 2>/dev/null)" = "$key" ]; then
    echo "test dependencies: reusing $DEPS"
  else
    rm -f "$DEPS/.kubetee-key"
    if [ -e "$DEPS/test-deps" ]; then
      # Written as root by the install container; remove it the same way.
      docker run --rm --user 0:0 -v "$DEPS:/workspace" --entrypoint /bin/sh "$BASE" -c 'rm -rf /workspace/test-deps'
    fi
    local name="kubetee-test-uv-$$"
    docker create --name "$name" --entrypoint /uv "$UV_IMAGE" > /dev/null
    docker cp "$name:/uv" "$DEPS/uv"
    docker rm "$name" > /dev/null
    # The export runs in the uv image too, so the host can be any platform.
    docker run --rm -v "$ROOT:/src:ro" -w /src --entrypoint /uv "$UV_IMAGE" \
      export --format requirements.txt --no-emit-project --frozen --group dev --group e2e-dev \
      --no-hashes | grep -v -E '^(litellm(-enterprise|-proxy-extras)?|platformdirs)([ =@]|$)' > "$DEPS/requirements.txt"
    # Public signature tests use the SDK only in this isolated test target,
    # never as a native application import or core dependency.
    cat tools/kubetee-litellm-overlay/gamma_hotkey_sdk/requirements.txt >> "$DEPS/requirements.txt"
    # The quote verification library of kubetee_tdx_quote.py, at the image's pin.
    cat tools/kubetee-litellm-overlay/backend_pin/requirements.txt >> "$DEPS/requirements.txt"
    # The Sigstore library of kubetee_redpill_release.py, at the image's pins; its platformdirs
    # replaces the older one the export takes from pylint, which no test runs.
    cat tools/kubetee-litellm-overlay/release_pin/requirements.txt >> "$DEPS/requirements.txt"
    # The pypdf the image runs, instead of the base's own.
    cat tools/kubetee-litellm-overlay/pypdf_pin/requirements.txt >> "$DEPS/requirements.txt"
    docker run --rm \
      --user 0:0 \
      -v "$DEPS/uv:/usr/local/bin/uv:ro" \
      -v "$DEPS/requirements.txt:/tmp/requirements.txt:ro" \
      -v "$DEPS:/workspace" \
      --entrypoint /usr/local/bin/uv \
      "$BASE" \
      pip install --quiet --target /workspace/test-deps \
        --python /app/.venv/bin/python \
        --requirement /tmp/requirements.txt
    echo "$key" > "$DEPS/.kubetee-key"
  fi
  # Do not shadow the base's litellm or enterprise runtime with the
  # test-deps directory; only its tools and test helpers are added.
  ! grep -q '^litellm-enterprise' "$DEPS/requirements.txt"
  test ! -d "$DEPS/test-deps/litellm"
  test ! -d "$DEPS/test-deps/litellm_enterprise"
  # Assert the packaged public and enterprise APIs are one coherent base.
  docker run --rm -v "$ROOT/tests:/tests:ro" \
    --user 0:0 \
    --entrypoint /app/.venv/bin/python \
    "$BASE" -c \
    'from pathlib import Path; import litellm._internal_context as context; assert Path(context.__file__).resolve().is_relative_to(Path("/app/.venv")), context.__file__; from litellm._internal_context import internal_sub_call; from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles; print(Path(context.__file__).resolve())'
}

case "${1:-}" in
  --list)
    list
    exit 0 ;;
  --run-one)
    # Internal: one group, its output and exit code into the log directory.
    safe="$(printf '%s' "$2" | tr -c 'A-Za-z0-9._-' '_')"
    set +e
    run_group "$2" > "$3/$safe.log" 2>&1
    echo $? > "$3/$safe.rc"
    exit 0 ;;
esac

if [ "$#" -gt 0 ]; then
  selected=()
  for wanted in "$@"; do
    case "$wanted" in
      upstream-unit-*|overlay:*@*) groups="$wanted" ;;
      # A file named without a part: all of its parts.
      *) groups="$(groups_of "${wanted##*[:/]}")" ;;
    esac
    for group in $groups; do
      spec "$group" > /dev/null
      selected+=("$group")
    done
  done
else
  selected=()
  for group in $(all_groups); do selected+=("$group"); done
fi

install_dependencies
logs="$(mktemp -d "${TMPDIR:-/tmp}/kubetee-overlay-tests.XXXXXX")"
trap 'rm -rf "$logs"' EXIT
echo "running ${#selected[@]} groups, $JOBS at a time"
printf '%s\n' "${selected[@]}" | xargs -P "$JOBS" -I{} "$SELF" --run-one {} "$logs"

failed=()
for group in "${selected[@]}"; do
  safe="$(printf '%s' "$group" | tr -c 'A-Za-z0-9._-' '_')"
  rc="$(cat "$logs/$safe.rc" 2>/dev/null || echo missing)"
  if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::group::$group (exit $rc)"; else echo "== $group (exit $rc)"; fi
  cat "$logs/$safe.log" 2>/dev/null || true
  if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::endgroup::"; fi
  if [ "$rc" != 0 ]; then failed+=("$group"); fi
done
# A file run in parts ran whole only if the parts add up to the file. Checked when all of its
# parts were in this run.
for path in "$OVERLAY_DIR"/test_*.py; do
  file="${path##*/}"
  parts="$(parts_of "$file")"
  [ "$parts" != 1 ] || continue
  ran=0
  total=""
  state=ok
  for part in $(seq 1 "$parts"); do
    group="overlay:$file@$part/$parts"
    case " ${selected[*]} " in *" $group "*) ;; *) state=skipped; break ;; esac
    safe="$(printf '%s' "$group" | tr -c 'A-Za-z0-9._-' '_')"
    line="$(grep -a -m1 -o "kubetee-part $part/$parts: runs [0-9]* of [0-9]* collected tests" "$logs/$safe.log" 2>/dev/null || true)"
    counts="${line#*: runs }"
    counts="${counts% collected tests}"
    if [ -z "$line" ] || { [ -n "$total" ] && [ "$total" != "${counts#* of }" ]; }; then state=bad; break; fi
    total="${counts#* of }"
    ran=$((ran + ${counts% of *}))
  done
  [ "$state" != skipped ] || continue
  if [ "$state" = ok ] && [ "$ran" = "$total" ]; then
    echo "$file: $parts parts ran $ran of $total collected tests"
  else
    echo "the parts of $file do not add up to the file ($ran of ${total:-?} collected tests)" >&2
    failed+=("overlay:$file@*/$parts")
  fi
done
if [ "${#failed[@]}" -gt 0 ]; then
  echo "FAILED: ${#failed[@]} of ${#selected[@]} groups: ${failed[*]}" >&2
  exit 1
fi
echo "PASSED: ${#selected[@]} groups"
