#!/usr/bin/env python3
"""Say where two builds of the gateway overlay image differ.

Input: two OCI layout archives written by
``tools/kubetee-litellm-overlay/build-image.sh oci <file.tar>``. Prints the two
manifest digests and, when they differ, the image config fields and the layers
that differ, down to the files inside each layer (path, type, mode, owner,
size, time, link target, content hash).

Exit 0 when the manifests are identical, 1 when they differ. Standard library
only.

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


class Image:
    def __init__(self, path: str) -> None:
        self._archive = tarfile.open(path)
        index = json.load(self._member("index.json"))
        manifests = index.get("manifests", [])
        if len(manifests) != 1:
            raise SystemExit(f"{path}: expected one manifest in index.json, found {len(manifests)}")
        self.digest: str = manifests[0]["digest"]
        self.manifest: dict[str, Any] = json.loads(self.blob(self.digest))
        self.config: dict[str, Any] = json.loads(self.blob(self.manifest["config"]["digest"]))

    def __enter__(self) -> "Image":
        return self

    def __exit__(self, *_: object) -> None:
        self._archive.close()

    def _member(self, name: str) -> io.BufferedReader:
        member = self._archive.extractfile(name)
        if member is None:
            raise SystemExit(f"archive has no {name}")
        return member

    def blob(self, digest: str) -> bytes:
        algorithm, value = digest.split(":", 1)
        return self._member(f"blobs/{algorithm}/{value}").read()

    def layer_entries(self, digest: str) -> tuple[dict[str, tuple[Any, ...]], list[str]]:
        raw = self.blob(digest)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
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
        print(f"layer {number} differs: {left['digest']} ({left['size']} bytes) vs {right['digest']} ({right['size']} bytes)")
        if left["mediaType"] != right["mediaType"]:
            print(f"    media type: {left['mediaType']} vs {right['mediaType']}")
        left_entries, left_order = first.layer_entries(left["digest"])
        right_entries, right_order = second.layer_entries(right["digest"])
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
    with Image(argv[1]) as first, Image(argv[2]) as second:
        return 0 if compare(first, second) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
