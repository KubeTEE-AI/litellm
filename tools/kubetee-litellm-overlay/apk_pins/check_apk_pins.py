# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Build-time check: the wolfi packages the overlay upgrades are the pinned files.

Run by the Dockerfile right after ``apk add``, with the image's own Python:

    python -I -B check_apk_pins.py /usr/lib/apk/db/installed NAME=VERSION=CHECKSUM ...

``apk`` has already verified each package's signature with the image's wolfi
keys. This adds the pin a reproducible build needs: CHECKSUM is the package's
``C:`` field from the wolfi APKINDEX (the SHA-1 of the signed control segment,
which carries the SHA-256 of the package data), and apk records the same value
in its installed database. A rebuild therefore installs these exact files or
fails here; it never gives another image.

Exit status 0 when every pin matches exactly one installed package, 1 when one
does not, 2 on a usage error. Standard library only.
"""

from __future__ import annotations

import sys
from pathlib import Path


def installed(database: str) -> list[dict[str, str]]:
    """The records of an apk installed database: one dict of single-letter fields each."""
    records: list[dict[str, str]] = []
    for block in database.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if len(line) >= 2 and line[1] == ":" and line[0] not in fields:
                fields[line[0]] = line[2:]
        if "P" in fields:
            records.append(fields)
    return records


def parse_pin(argument: str) -> tuple[str, str, str]:
    parts = argument.split("=", 2)
    if len(parts) != 3 or not all(parts) or not parts[2].startswith("Q1"):
        raise ValueError(f"not NAME=VERSION=Q1CHECKSUM: {argument!r}")
    return parts[0], parts[1], parts[2]


def mismatches(records: list[dict[str, str]], pins: list[tuple[str, str, str]]) -> list[str]:
    problems: list[str] = []
    for name, version, checksum in pins:
        found = [record for record in records if record["P"] == name]
        if len(found) != 1:
            problems.append(f"{name}: {len(found)} installed records, expected 1")
            continue
        got_version, got_checksum = found[0].get("V", ""), found[0].get("C", "")
        if got_version != version or got_checksum != checksum:
            problems.append(f"{name}: installed {got_version} {got_checksum}, pinned {version} {checksum}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print(f"usage: {argv[0]} <installed-db> NAME=VERSION=CHECKSUM ...", file=sys.stderr)
        return 2
    try:
        pins = [parse_pin(argument) for argument in argv[2:]]
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    problems = mismatches(installed(Path(argv[1]).read_text(encoding="utf-8")), pins)
    for problem in problems:
        print(f"apk pin mismatch: {problem}", file=sys.stderr)
    if problems:
        return 1
    for name, version, checksum in pins:
        print(f"apk pin ok: {name} {version} {checksum}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
