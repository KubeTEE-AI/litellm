# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Fail the image build when the SDK install depends on install order.

uv installs wheels in parallel. When two wheels ship the same path with
different content, the wheel that finishes last wins, so two builds of the same
commit can differ. This runs in the Dockerfile right after the install and
refuses any such path that is still on disk, which keeps the image digest
reproducible (README.md, "Rebuild a release and compare its digest").

Usage: python -B check_install.py <target directory>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path


def conflicts(target: Path) -> list[str]:
    """Paths under ``target`` that several wheels install with different content."""
    owners: dict[str, dict[str, str]] = {}
    for record in sorted(target.glob("*.dist-info/RECORD")):
        distribution = record.parent.name
        with record.open(newline="", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                if not row or not row[0]:
                    continue
                owners.setdefault(row[0], {})[distribution] = row[1] if len(row) > 1 else ""
    found = []
    for path, claimed in sorted(owners.items()):
        if len(claimed) < 2 or len(set(claimed.values())) == 1:
            continue
        if (target / path).exists() or (target / path).is_symlink():
            found.append(f"{path}: {', '.join(sorted(claimed))}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    target = Path(argv[1])
    if not any(target.glob("*.dist-info/RECORD")):
        print(f"no installed distribution under {target}", file=sys.stderr)
        return 1
    found = conflicts(target)
    if found:
        print("paths that several wheels install with different content:", file=sys.stderr)
        for line in found:
            print(f"  {line}", file=sys.stderr)
        print("remove them in the Dockerfile, or the image digest depends on install order", file=sys.stderr)
        return 1
    print(f"SDK install under {target} does not depend on install order")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
