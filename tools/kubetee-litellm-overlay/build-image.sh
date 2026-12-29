#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
# Reproducible build of the KubeTEE LiteLLM gateway overlay image.
#
# The same commit gives the same image digest on any machine: CI publishes
# with this script, and anyone can rebuild a released tag with it and compare.
# See README.md, "Rebuild a release and compare its digest".
#
#   build-image.sh oci <file.tar>      build into an OCI layout archive
#   build-image.sh load <name:tag>     build and load into the local Docker engine
#   build-image.sh push <name:tag>     build, push by digest, then tag (CI only)
#   build-image.sh compare <image>     build, then compare with a published image
#   build-image.sh context <dir>       only write the build context of HEAD into <dir>
#
# The image is built from the commit at HEAD, not from the files in the
# checkout: uncommitted edits, file times and file modes do not reach it.
# Every build runs without the build cache.
#
# Environment:
#   SOURCE_DATE_EPOCH  leave unset: it is the commit time of HEAD. Another
#                      value is refused unless ALLOW_OTHER_SOURCE_DATE_EPOCH=1.
#   EXPECT_DIGEST      required for push, optional for load: the build must
#                      give this digest, and push tags nothing if it does not
#   METADATA_FILE      where buildx writes the build metadata (default: a temp file)
#   BUILDER            buildx builder name (default: kubetee-overlay-repro)
#
# The last line printed is the image manifest digest (sha256:...).
set -euo pipefail

# What fixes the digest:
#  - the build context is `git archive` of HEAD, unpacked into a temporary
#    directory. Every file has the commit time and the content git stores, so
#    the age of the checkout, its line-ending settings and uncommitted edits
#    do not matter. This is needed because COPY keeps a file's time and
#    rewrite-timestamp (below) only lowers times that are later than
#    SOURCE_DATE_EPOCH: a file older than the commit would keep its own time.
#  - no build cache. BuildKit matches a cached COPY or RUN step by content,
#    not by file time, so a step cached by a build of another commit (or of a
#    checkout with other file times) would bring that build's times with it.
#  - BuildKit, pinned by digest. It assembles and compresses the layers, so a
#    different BuildKit may give different bytes for the same content.
#  - SOURCE_DATE_EPOCH, the commit time: the image config `created` field and
#    its history entries.
#  - rewrite-timestamp: file times in the layers this build adds that are
#    later than SOURCE_DATE_EPOCH (everything the install step writes) are set
#    to it. The base image layers are kept byte for byte.
#  - compatibility-version: BuildKit's own switch for digest-affecting image
#    assembly behaviour, so a later BuildKit can still reproduce this output.
#  - no buildx provenance or SBOM attestation: both carry build times and
#    would turn the image into an index. The release is signed and gets its
#    provenance from cosign in the workflow instead.
BUILDKIT_IMAGE="moby/buildkit:v0.35.2@sha256:806a47f64ca083ba5729962932a9a5221cce2caf09948e20e671161835091f0c"
COMPATIBILITY_VERSION=30
PLATFORM=linux/amd64
EXPORT_OPTIONS="rewrite-timestamp=true,oci-mediatypes=true,compression=gzip,compatibility-version=${COMPATIBILITY_VERSION}"
OVERLAY_PATH=tools/kubetee-litellm-overlay

usage() {
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

[ $# -eq 2 ] || usage
mode="$1"
target="$2"
here="$(cd "$(dirname "$0")" && pwd)"
builder="${BUILDER:-kubetee-overlay-repro}"

case "$mode" in
  oci|load|push|compare|context) ;;
  *) usage ;;
esac

# Everything temporary goes away on every exit path.
context=""
archive=""
metadata_temp=""
cleanup() {
  [ -z "$context" ] || rm -rf "$context"
  [ -z "$archive" ] || rm -f "$archive"
  [ -z "$metadata_temp" ] || rm -f "$metadata_temp"
}
trap cleanup EXIT

if ! repository="$(git -C "$here" rev-parse --show-toplevel 2>/dev/null)"; then
  echo "this script builds from a git commit: run it from a git clone, not from a source archive" >&2
  exit 1
fi
commit="$(git -C "$repository" rev-parse HEAD)"
commit_time="$(git -C "$repository" log -1 --pretty=%ct HEAD)"

if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  SOURCE_DATE_EPOCH="$commit_time"
fi
case "$SOURCE_DATE_EPOCH" in
  ''|*[!0-9]*) echo "SOURCE_DATE_EPOCH must be a Unix time in seconds" >&2; exit 1 ;;
esac
if [ "$SOURCE_DATE_EPOCH" != "$commit_time" ] && [ "${ALLOW_OTHER_SOURCE_DATE_EPOCH:-}" != "1" ]; then
  echo "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} is not the commit time of HEAD (${commit_time})." >&2
  echo "A release is built with the commit time: unset SOURCE_DATE_EPOCH, or set ALLOW_OTHER_SOURCE_DATE_EPOCH=1 to build something else." >&2
  exit 1
fi

# The build context: the overlay directory as the commit has it.
#  - core.autocrlf=false, core.eol=lf: no line-ending conversion, whatever the
#    machine is configured to do (.gitattributes in this directory says the same);
#  - tar.umask: plain 0644/0755 modes (the Dockerfile sets every mode itself).
write_context() {
  mkdir -p "$1"
  git -C "$repository" -c core.autocrlf=false -c core.eol=lf -c tar.umask=0022 \
    archive --format=tar "$commit" -- "$OVERLAY_PATH" \
    | tar -x -f - -C "$1" --strip-components=2
  [ -f "$1/Dockerfile" ] || { echo "the commit has no ${OVERLAY_PATH}/Dockerfile" >&2; exit 1; }
}

if [ "$mode" = "context" ]; then
  if [ -e "$target" ] && [ -n "$(ls -A "$target" 2>/dev/null)" ]; then
    echo "context directory ${target} is not empty" >&2
    exit 1
  fi
  write_context "$target"
  echo "$commit"
  exit 0
fi

if [ -n "$(git -C "$repository" status --porcelain -- "$OVERLAY_PATH" 2>/dev/null)" ]; then
  echo "note: ${OVERLAY_PATH} has uncommitted changes; the image is built from commit ${commit} without them" >&2
fi

image_repository=""
if [ "$mode" = "push" ]; then
  # <registry>/<name>:<tag>, and the digest the tag must point to.
  tag="${target##*:}"
  image_repository="${target%:*}"
  if [ "$tag" = "$target" ] || [ -z "$image_repository" ] || [ -z "$tag" ] || [ "${tag#*/}" != "$tag" ]; then
    echo "push needs <registry>/<name>:<tag>" >&2
    exit 1
  fi
  if ! printf '%s' "${EXPECT_DIGEST:-}" | grep -Eq '^sha256:[0-9a-f]{64}$'; then
    echo "push needs EXPECT_DIGEST, the sha256 digest the compared builds gave" >&2
    exit 1
  fi
fi

# One builder, always on the pinned BuildKit. A builder of the same name that
# runs another BuildKit is refused rather than silently used.
if inspect="$(docker buildx inspect "$builder" 2>/dev/null)"; then
  if ! printf '%s\n' "$inspect" | grep -qF "image=\"${BUILDKIT_IMAGE}\""; then
    echo "builder '${builder}' does not run ${BUILDKIT_IMAGE}; remove it (docker buildx rm ${builder}) or set BUILDER" >&2
    exit 1
  fi
else
  docker buildx create --name "$builder" --driver docker-container \
    --driver-opt "image=${BUILDKIT_IMAGE}" >/dev/null
fi

metadata="${METADATA_FILE:-}"
if [ -z "$metadata" ]; then
  metadata_temp="$(mktemp)"
  metadata="$metadata_temp"
fi

context="$(mktemp -d)"
write_context "$context"

case "$mode" in
  oci)     output="type=oci,dest=${target},${EXPORT_OPTIONS}" ;;
  load)    output="type=docker,name=${target},${EXPORT_OPTIONS}" ;;
  # By digest only: no tag exists until the digest has been checked below.
  push)    output="type=image,name=${image_repository},push-by-digest=true,push=true,${EXPORT_OPTIONS}" ;;
  compare) archive="$(mktemp)"; output="type=oci,dest=${archive},${EXPORT_OPTIONS}" ;;
esac

set -- --builder "$builder" --platform "$PLATFORM" \
  --no-cache \
  --provenance=false --sbom=false \
  --build-arg "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}" \
  --metadata-file "$metadata" \
  --output "$output" \
  -f "$context/Dockerfile"

echo "BuildKit ${BUILDKIT_IMAGE}" >&2
echo "commit ${commit}" >&2
echo "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} compatibility-version=${COMPATIBILITY_VERSION} platform=${PLATFORM}" >&2
docker buildx version >&2
docker buildx build "$@" "$context" >&2

digest="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$metadata")"

if [ -n "${EXPECT_DIGEST:-}" ] && [ "$digest" != "$EXPECT_DIGEST" ]; then
  echo "built ${digest}, expected ${EXPECT_DIGEST}" >&2
  [ "$mode" != "push" ] || echo "nothing was tagged: ${image_repository}@${digest} is an untagged manifest" >&2
  exit 1
fi

if [ "$mode" = "push" ]; then
  # Give the tag to the manifest that was just checked, as it is.
  # --prefer-index=false: imagetools copies a single image unchanged; without
  # it buildx wraps the image in a new index, which has another digest. The
  # dry run shows what would be tagged while no tag exists yet.
  pushed_ref="${image_repository}@${digest}"
  pushed="$(docker buildx imagetools inspect --builder "$builder" --raw "$pushed_ref")"
  planned="$(docker buildx imagetools create --builder "$builder" --prefer-index=false --dry-run --tag "$target" "$pushed_ref")"
  if ! python3 -c 'import json, sys; sys.exit(0 if json.loads(sys.argv[1]) == json.loads(sys.argv[2]) else 1)' "$pushed" "$planned"; then
    echo "the tag would not name ${pushed_ref} as it is; nothing was tagged" >&2
    exit 1
  fi
  docker buildx imagetools create --builder "$builder" --prefer-index=false --tag "$target" "$pushed_ref" >&2
  tagged="$(docker buildx imagetools inspect --builder "$builder" "$target" --format '{{.Manifest.Digest}}')"
  if [ "$tagged" != "$digest" ]; then
    echo "${target} resolves to ${tagged}, not to the pushed ${digest}" >&2
    exit 1
  fi
  echo "tagged ${target} -> ${digest}" >&2
fi

if [ "$mode" = "compare" ]; then
  published="$(docker buildx imagetools inspect "$target" --format '{{.Manifest.Digest}}')"
  echo "rebuilt:   ${digest}" >&2
  echo "published: ${published}  (${target})" >&2
  if [ "$digest" != "$published" ]; then
    echo "DIFFERENT: commit ${commit} does not rebuild to the published image" >&2
    exit 1
  fi
  echo "SAME: the published image is commit ${commit}, bit for bit" >&2
fi

echo "$digest"
