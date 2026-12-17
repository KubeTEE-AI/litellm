#!/usr/bin/env bash
# Reproducible build of the KubeTEE LiteLLM gateway overlay image.
#
# The same commit gives the same image digest on any machine: CI publishes
# with this script, and anyone can rebuild a released tag with it and compare.
# See README.md, "Rebuild a release and compare its digest".
#
#   build-image.sh oci <file.tar>      build into an OCI layout archive
#   build-image.sh load <name:tag>     build and load into the local Docker engine
#   build-image.sh push <name:tag>     build and push (CI only)
#   build-image.sh compare <image>     build, then compare with a published image
#
# Environment:
#   SOURCE_DATE_EPOCH  default: commit time of HEAD (git log -1 --pretty=%ct)
#   NO_CACHE=1         rebuild every step instead of using the build cache
#   METADATA_FILE      where buildx writes the build metadata (default: a temp file)
#   BUILDER            buildx builder name (default: kubetee-overlay-repro)
#
# The last line printed is the image manifest digest (sha256:...).
set -euo pipefail

# What fixes the digest, besides the Dockerfile and the files it copies:
#  - BuildKit, pinned by digest. It assembles and compresses the layers, so a
#    different BuildKit may give different bytes for the same content.
#  - SOURCE_DATE_EPOCH, the commit time: the image config `created` field and
#    its history entries.
#  - rewrite-timestamp: file times in the layers this build adds are set to
#    SOURCE_DATE_EPOCH (the base image layers are kept byte for byte).
#  - compatibility-version: BuildKit's own switch for digest-affecting image
#    assembly behaviour, so a later BuildKit can still reproduce this output.
#  - no buildx provenance or SBOM attestation: both carry build times and
#    would turn the image into an index. The release is signed and gets its
#    provenance from cosign in the workflow instead.
BUILDKIT_IMAGE="moby/buildkit:v0.35.2@sha256:806a47f64ca083ba5729962932a9a5221cce2caf09948e20e671161835091f0c"
COMPATIBILITY_VERSION=30
PLATFORM=linux/amd64
EXPORT_OPTIONS="rewrite-timestamp=true,oci-mediatypes=true,compression=gzip,compatibility-version=${COMPATIBILITY_VERSION}"

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

[ $# -eq 2 ] || usage
mode="$1"
target="$2"
here="$(cd "$(dirname "$0")" && pwd)"
builder="${BUILDER:-kubetee-overlay-repro}"

if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
  SOURCE_DATE_EPOCH="$(git -C "$here" log -1 --pretty=%ct)"
fi
case "$SOURCE_DATE_EPOCH" in
  ''|*[!0-9]*) echo "SOURCE_DATE_EPOCH must be a Unix time in seconds" >&2; exit 1 ;;
esac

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
  metadata="$(mktemp)"
  trap 'rm -f "$metadata"' EXIT
fi

case "$mode" in
  oci)     output="type=oci,dest=${target},${EXPORT_OPTIONS}" ;;
  load)    output="type=docker,name=${target},${EXPORT_OPTIONS}" ;;
  push)    output="type=image,name=${target},push=true,${EXPORT_OPTIONS}" ;;
  compare) archive="$(mktemp)"; output="type=oci,dest=${archive},${EXPORT_OPTIONS}" ;;
  *)       usage ;;
esac

set -- --builder "$builder" --platform "$PLATFORM" \
  --provenance=false --sbom=false \
  --build-arg "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH}" \
  --metadata-file "$metadata" \
  --output "$output" \
  -f "$here/Dockerfile"
if [ "${NO_CACHE:-}" = "1" ]; then
  set -- "$@" --no-cache
fi

echo "BuildKit ${BUILDKIT_IMAGE}" >&2
echo "SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} compatibility-version=${COMPATIBILITY_VERSION} platform=${PLATFORM}" >&2
docker buildx version >&2
docker buildx build "$@" "$here" >&2

digest="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$metadata")"

if [ "$mode" = "compare" ]; then
  rm -f "$archive"
  published="$(docker buildx imagetools inspect "$target" --format '{{.Manifest.Digest}}')"
  echo "rebuilt:   ${digest}" >&2
  echo "published: ${published}  (${target})" >&2
  if [ "$digest" != "$published" ]; then
    echo "DIFFERENT: this checkout does not rebuild to the published image" >&2
    exit 1
  fi
  echo "SAME: the published image is this source, bit for bit" >&2
fi

echo "$digest"
