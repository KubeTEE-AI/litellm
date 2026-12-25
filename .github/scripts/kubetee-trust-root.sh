#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
# The Sigstore trust root of the gateway image (needs docker, git and python3):
#
#   kubetee-trust-root.sh compare        the shipped file is Sigstore's current one; prints its SHA-256
#   kubetee-trust-root.sh prove IMAGE    RedPill's public signatures and evidence against a built image, no network
#
# build-litellm-overlay.yaml runs both in every build, check-sigstore-trust-root.yaml runs compare once a day.
# compare installs the image's own hash-pinned library into a temporary directory, in the pinned base image.
set -euo pipefail

ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
OVERLAY="$ROOT/tools/kubetee-litellm-overlay"
BASE="ghcr.io/berriai/litellm@$(sed -n 's/^ARG BASE_DIGEST=//p' "$OVERLAY/Dockerfile")"
UV_IMAGE=ghcr.io/astral-sh/uv:0.11.7@sha256:240fb85ab0f263ef12f492d8476aa3a2e4e1e333f7d67fbdd923d00a506a516a
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

case "${1:-}:$#" in
  compare:1)
    name="kubetee-trust-root-uv-$$"
    docker create --name "$name" --entrypoint /uv "$UV_IMAGE" > /dev/null
    docker cp --quiet "$name:/uv" "$work/uv"
    docker rm "$name" > /dev/null
    # The library lives and dies inside the container, so nothing owned by root is left here.
    docker run --rm --user 0:0 -e HOME=/tmp -e PYTHONPATH=/tmp/release-pin -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$work/uv:/usr/local/bin/uv:ro" -v "$OVERLAY:/overlay:ro" -v "$ROOT/.github/scripts:/scripts:ro" \
      --entrypoint /bin/sh "$BASE" -c '
        set -e
        uv pip install --quiet --target /tmp/release-pin --python /app/.venv/bin/python --no-cache \
          --require-hashes --no-deps --requirement /overlay/release_pin/requirements.txt >&2
        exec /app/.venv/bin/python /scripts/kubetee_sigstore_trust_root.py compare \
          /overlay/kubetee_sigstore_trusted_root.json /overlay/README.md' ;;
  prove:2)
    mkdir "$work/answers"
    python3 "$ROOT/.github/scripts/kubetee_sigstore_trust_root.py" fetch "$work/answers"
    chmod -R a+rX "$work"
    # Read-only and without a network: the library needs neither a second host nor a cache directory.
    docker run --rm --network none --read-only --tmpfs /tmp -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$work/answers:/answers:ro" -v "$ROOT/.github/scripts:/scripts:ro" \
      -v "$ROOT/tests/test_litellm/tools/kubetee-litellm-overlay/fixtures/redpill_gateway_release:/recorded:ro" \
      --entrypoint /app/.venv/bin/python "$2" /scripts/kubetee_sigstore_trust_root.py prove /answers /recorded ;;
  *)
    sed -n '4,11p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2 ;;
esac
