#!/usr/bin/env python3
"""Say where two builds of the gateway overlay image differ.

Input: two OCI layout archives written by
``tools/kubetee-litellm-overlay/build-image.sh oci <file.tar>``. Prints the two
manifest digests and, when they differ, the image config fields and the layers
that differ, down to the files inside each layer (path, type, mode, owner,
size, time, link target, content hash).

Exit 0 when the manifests are identical, 1 when they differ, 2 when an archive
cannot be read as one image (the message says why). Layers may be gzip or
uncompressed, as build-image.sh writes them; a layer in another compression is
reported by digest and its files are not listed. Standard library only.

    python3 .github/scripts/kubetee_oci_diff.py first.tar second.tar
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from typing import Any

_SHOWN = 40
_GZIP = b"\x1f\x8b"
_ZSTD = b"\x28\xb5\x2f\xfd"


class DiffError(Exception):
    """An archive is not one image this tool can read; the text says why."""


class Image:
    def __init__(self, path: str) -> None:
        self.path = path
        try:
            self._archive = tarfile.open(path)
        except (OSError, tarfile.TarError) as error:
            raise DiffError(f"{path}: not a readable tar archive ({error})") from error
        try:
            self._load()
        except BaseException:
            self._archive.close()
            raise

    def _load(self) -> None:
        try:
            index = json.load(self._member("index.json"))
            manifests = index.get("manifests", [])
            if len(manifests) != 1:
                raise DiffError(
                    f"{self.path}: expected one manifest in index.json, found {len(manifests)}"
                )
            self.digest: str = manifests[0]["digest"]
            self.manifest: dict[str, Any] = json.loads(self.blob(self.digest))
            if "manifests" in self.manifest or "config" not in self.manifest:
                raise DiffError(
                    f"{self.path}: {self.digest} is an image index, not one image "
                    "(a build with attestations or for several platforms). "
                    "Write the archive with build-image.sh oci."
                )
            self.config: dict[str, Any] = json.loads(self.blob(self.manifest["config"]["digest"]))
            if not isinstance(self.manifest.get("layers"), list):
                raise DiffError(f"{self.path}: the manifest {self.digest} lists no layers")
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise DiffError(f"{self.path}: not an OCI layout archive of one image ({error!r})") from error

    def __enter__(self) -> "Image":
        return self

    def __exit__(self, *_: object) -> None:
        self._archive.close()

    def _member(self, name: str) -> io.BufferedReader:
        try:
            member = self._archive.extractfile(name)
        except KeyError:
            member = None
        if member is None:
            raise DiffError(f"{self.path}: the archive has no {name}")
        return member

    def blob(self, digest: str) -> bytes:
        algorithm, _, value = digest.partition(":")
        if not value:
            raise DiffError(f"{self.path}: {digest!r} is not a digest")
        return self._member(f"blobs/{algorithm}/{value}").read()

    def layer_entries(self, digest: str) -> tuple[dict[str, tuple[Any, ...]], list[str]]:
        raw = self.blob(digest)
        if raw[:4] == _ZSTD:
            raise DiffError(f"{digest} is zstd-compressed; this tool reads gzip and uncompressed layers")
        try:
            if raw[:2] == _GZIP:
                raw = gzip.decompress(raw)
            return self._entries(raw)
        except (OSError, EOFError, tarfile.TarError) as error:
            raise DiffError(f"{digest} is not a gzip or uncompressed tar layer ({error})") from error

    @staticmethod
    def _entries(raw: bytes) -> tuple[dict[str, tuple[Any, ...]], list[str]]:
        entries: dict[str, tuple[Any, ...]] = {}
        order: list[str] = []
        with tarfile.open(fileobj=io.BytesIO(raw)) as layer:
            for member in layer:
                content = b""
                if member.isfile():
                    extracted = layer.extractfile(member)
                    content = extracted.read() if extracted is not None else b""
                entries[member.name] = (
                    member.type.decode(),
                    oct(member.mode),
                    member.uid,
                    member.gid,
                    member.size,
                    member.mtime,
                    member.linkname,
                    hashlib.sha256(content).hexdigest(),
                    tuple(sorted(member.pax_headers.items())),
                )
                order.append(member.name)
        return entries, order


def _show(lines: list[str], what: str) -> None:
    print(f"    {what}: {len(lines)}")
    for line in lines[:_SHOWN]:
        print(f"      {line}")
    if len(lines) > _SHOWN:
        print(f"      ... and {len(lines) - _SHOWN} more")


def compare(first: Image, second: Image) -> bool:
    print(f"first:  {first.digest}")
    print(f"second: {second.digest}")
    if first.digest == second.digest:
        print("SAME: the two builds are one image")
        return True
    for key in sorted(set(first.config) | set(second.config)):
        if first.config.get(key) == second.config.get(key):
            continue
        if key == "rootfs":
            continue  # the layer list below says which layers differ
        print(f"config differs in {key!r}:")
        print(f"  first:  {json.dumps(first.config.get(key), sort_keys=True)}")
        print(f"  second: {json.dumps(second.config.get(key), sort_keys=True)}")
    for key in sorted((set(first.manifest) | set(second.manifest)) - {"layers", "config"}):
        if first.manifest.get(key) != second.manifest.get(key):
            print(f"manifest differs in {key!r}: {first.manifest.get(key)!r} vs {second.manifest.get(key)!r}")
    one, two = first.manifest["layers"], second.manifest["layers"]
    if len(one) != len(two):
        print(f"layer count differs: {len(one)} vs {len(two)}")
    for number, (left, right) in enumerate(zip(one, two)):
        if left == right:
            continue
        print(
            f"layer {number} differs: {left['digest']} ({left.get('size')} bytes) "
            f"vs {right['digest']} ({right.get('size')} bytes)"
        )
        if left.get("mediaType") != right.get("mediaType"):
            print(f"    media type: {left.get('mediaType')} vs {right.get('mediaType')}")
        try:
            left_entries, left_order = first.layer_entries(left["digest"])
            right_entries, right_order = second.layer_entries(right["digest"])
        except DiffError as error:
            print(f"    files not listed: {error}")
            continue
        _show(sorted(set(left_entries) - set(right_entries)), "only in the first build")
        _show(sorted(set(right_entries) - set(left_entries)), "only in the second build")
        changed = [
            f"{name}\n        first:  {left_entries[name]}\n        second: {right_entries[name]}"
            for name in sorted(set(left_entries) & set(right_entries))
            if left_entries[name] != right_entries[name]
        ]
        _show(changed, "files that differ")
        if not changed and set(left_entries) == set(right_entries):
            if left_order != right_order:
                print("    same files in another order")
            else:
                print("    same files and metadata: the compressed bytes differ (another BuildKit?)")
    return False


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        with Image(argv[1]) as first, Image(argv[2]) as second:
            return 0 if compare(first, second) else 1
    except DiffError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
