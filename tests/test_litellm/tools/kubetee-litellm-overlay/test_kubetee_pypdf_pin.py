# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""The image's pypdf (pypdf_pin/) and every LiteLLM code path that imports it.

The overlay installs a later pypdf than the base ships, so these tests run the
base's own code on the pinned release: the token counter
(litellm_core_utils/token_counter.py) and the RAG text extraction
(rag/ingestion/file_parsers/pdf_parser.py). kubetee-overlay-tests.sh installs the
pin for them. The expected numbers were taken with pypdf 6.21.4, on the 1.112.9 base.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import re
import subprocess
import sys
from pathlib import Path

import pypdf
import pytest

from litellm.litellm_core_utils.token_counter import _count_inline_pdf_tokens
from litellm.rag.ingestion.file_parsers import extract_text_from_pdf

REPO = Path(__file__).resolve().parents[4]
PIN = REPO / "tools" / "kubetee-litellm-overlay" / "pypdf_pin"
IMAGE = "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n0\nendstream"
FORM = "<< /Type /XObject /Subtype /Form /BBox [0 0 9 9] /Resources << /XObject << /X0 7 0 R >> >> /Length 6 >>\nstream\n/X0 Do\nendstream"


def pinned_version() -> str:
    lines = [line for line in (PIN / "requirements.txt").read_text().splitlines() if line and not line.startswith("#")]
    pin = re.fullmatch(r"pypdf==(\S+) --hash=sha256:[0-9a-f]{64}", " ".join(line.rstrip("\\").strip() for line in lines))
    assert pin, lines
    return pin[1]


def pdf(text: str = "", drawing: str = "", width: int = 612) -> bytes:
    """One page showing ``text``. Its XObjects: /X0 a form that draws an image, /X1 the image."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET {drawing}"
    bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Count 1 /Kids [ 4 0 R ] >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} 792] /Contents 5 0 R /Resources "
        "<< /Font << /F1 3 0 R >> /XObject << /X0 6 0 R /X1 7 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        FORM,
        IMAGE,
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(bodies, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(bodies) + 1
    return out + (
        f"xref\n0 {size}\n0000000000 65535 f \n{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF\n"
    ).encode()


def rewritten(raw: bytes, *, password: str | None = None) -> bytes:
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(raw)))
    for page in writer.pages:
        page.compress_content_streams()
    if password is not None:
        writer.encrypt(user_password=password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def tokens(raw: bytes, pricing: str) -> int | None:
    return _count_inline_pdf_tokens("data:application/pdf;base64," + base64.b64encode(raw).decode(), len, pricing)


def test_the_pinned_release_is_the_one_imported():
    assert pypdf.__version__ == pinned_version()


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(
    ("raw", "claude", "openai", "text"),
    [
        pytest.param(pdf("Revenue grew."), 1547, 26, "Revenue grew.", id="text"),
        pytest.param(rewritten(pdf("Revenue grew.")), 1547, 26, "Revenue grew.", id="compressed"),
        pytest.param(pdf(), 1534, 0, None, id="blank"),
        pytest.param(pdf("Revenue grew.", "/X1 Do"), 1548, 1548, "Revenue grew.\n", id="image"),
        pytest.param(pdf("Revenue grew.", "/X0 Do"), 1548, 1548, "Revenue grew.\n", id="image inside a form"),
        pytest.param(rewritten(pdf("Revenue grew."), password="reader"), None, None, None, id="password"),
        pytest.param(pdf("Revenue grew.")[:200], None, None, None, id="cut short"),
        pytest.param(bytes(range(256)) * 20, None, None, None, id="not a pdf"),
    ],
)
def test_the_base_reads_pdfs_as_it_does_with_its_own_pypdf(raw, claude, openai, text):
    assert (tokens(raw, "claude"), tokens(raw, "openai"), extract_text_from_pdf(raw)) == (claude, openai, text)


def test_the_page_size_is_read():
    assert tokens(pdf(width=300), "claude") < tokens(pdf(), "claude")


def check(site: Path) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-B", str(PIN / "check_install.py"), str(site), str(PIN / "requirements.txt")]
    return subprocess.run(command, capture_output=True, text=True, env={"PYTHONPATH": str(site)}, check=False)


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """A site-packages directory with a small package installed as the pinned pypdf."""
    version = pinned_version()
    record = tmp_path / f"pypdf-{version}.dist-info" / "RECORD"
    record.parent.mkdir()
    (tmp_path / "pypdf").mkdir()
    (tmp_path / "pypdf" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    record.write_text(f"pypdf/__init__.py,,\n{record.parent.name}/RECORD,,\n")
    return tmp_path


def test_the_build_check_accepts_the_pinned_install(site):
    result = check(site)
    assert result.returncode == 0 and pinned_version() in result.stdout, result.stderr


def _second_copy(site: Path) -> None:
    (site / "pypdf-6.21.4.dist-info").mkdir()


def _other_version(site: Path) -> None:
    (site / "pypdf" / "__init__.py").write_text('__version__ = "6.21.4"\n')


def _left_over(site: Path) -> None:
    (site / "pypdf" / "_old.py").write_text("")


def _absent(site: Path) -> None:
    (site / f"pypdf-{pinned_version()}.dist-info" / "RECORD").unlink()
    (site / f"pypdf-{pinned_version()}.dist-info").rmdir()


@pytest.mark.parametrize("damage", [_second_copy, _other_version, _left_over, _absent])
def test_the_build_check_refuses_any_other_install(site, damage):
    damage(site)
    result = check(site)
    assert result.returncode == 1 and "pypdf pin" in result.stderr, result.stdout


def test_the_build_check_refuses_a_copy_that_another_path_shadows(site, tmp_path_factory):
    shadow = tmp_path_factory.mktemp("shadow")
    (shadow / "pypdf.py").write_text(f'__version__ = "{pinned_version()}"\n')
    command = [sys.executable, "-B", str(PIN / "check_install.py"), str(site), str(PIN / "requirements.txt")]
    result = subprocess.run(command, capture_output=True, text=True, env={"PYTHONPATH": f"{shadow}:{site}"}, check=False)
    assert result.returncode == 1 and "imported from" in result.stderr


assert importlib.util.find_spec("PyPDF2") is None, "the extraction's PyPDF2 fallback would hide a pypdf failure"
