# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Fail the image build unless Python imports exactly the pinned pypdf.

The pin replaces the copy the base ships, so an install that left the old one in
place, or part of it, would look right in requirements.txt and still run the old
code. Run by the Dockerfile right after the install, and by CI on the built image:

    python -I -B check_install.py <site-packages> <requirements.txt>

Exit status 0 when the pinned release is the only one installed, has no file its
RECORD does not list, and is the one imported. Standard library only.
"""

from __future__ import annotations

import csv
import importlib
import re
import sys
from pathlib import Path


def problems(site: Path, requirements: str) -> list[str]:
    pins = re.findall(r"(?m)^pypdf==([0-9][0-9A-Za-z.]*)", requirements)
    if len(pins) != 1:
        return [f"{len(pins)} pypdf pins in the requirements, expected 1"]
    version = pins[0]
    expected = f"pypdf-{version}.dist-info"
    installed = sorted(path.name for path in site.glob("pypdf-*.dist-info"))
    if installed != [expected]:
        return [f"installed {installed}, expected {[expected]}"]
    with (site / expected / "RECORD").open(newline="", encoding="utf-8") as handle:
        recorded = {row[0] for row in csv.reader(handle) if row}
    present = {path.relative_to(site).as_posix() for path in (site / "pypdf").rglob("*") if path.is_file()}
    found = [f"{path} is not part of {version}" for path in sorted(present - recorded)]
    module = importlib.import_module("pypdf")
    if module.__version__ != version:
        found.append(f"imports {module.__version__}, expected {version}")
    if Path(module.__file__).resolve() != (site / "pypdf" / "__init__.py").resolve():
        found.append(f"imported from {module.__file__}, expected {site}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    found = problems(Path(argv[1]), Path(argv[2]).read_text(encoding="utf-8"))
    for problem in found:
        print(f"pypdf pin: {problem}", file=sys.stderr)
    if found:
        return 1
    print(f"pypdf pin ok: {sys.modules['pypdf'].__version__} from {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
