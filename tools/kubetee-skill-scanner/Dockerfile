ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv UV_CACHE_DIR=/opt/uv-cache UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY litellm/proxy/discovery_endpoints/skill_scanner_adapter/server.py /app/server.py
COPY litellm/proxy/discovery_endpoints/skill_scanner_adapter/server.py.lock /app/server.py.lock
RUN uv sync --no-config --preview-features build-dependency-hashes --script /app/server.py --locked --active --python /opt/venv/bin/python
RUN python - <<'PY'
import base64
import hashlib
import hmac
import urllib.request
from pathlib import Path

for ecosystem in ("PyPI", "npm"):
    with urllib.request.urlopen(
        f"https://osv-vulnerabilities.storage.googleapis.com/{ecosystem}/all.zip", timeout=300
    ) as response:
        content = response.read()
        supplied_hashes = ",".join(response.headers.get_all("x-goog-hash") or ())
        if not supplied_hashes:
            raise RuntimeError(f"Missing OSV snapshot hashes for {ecosystem}")
    hashes = dict(part.strip().split("=", 1) for part in supplied_hashes.split(","))
    expected = base64.b64decode(hashes["md5"], validate=True)
    actual = hashlib.md5(content, usedforsecurity=False).digest()
    if not hmac.compare_digest(actual, expected):
        raise RuntimeError(f"OSV snapshot transfer MD5 mismatch for {ecosystem}")
    destination = Path("/opt/osv") / ecosystem / "all.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    sha256 = hashlib.sha256(content).hexdigest()
    with Path("/opt/osv/SHA256SUMS").open("a") as evidence:
        evidence.write(f"{sha256}  {ecosystem}/all.zip\n")
    print(f"OSV transfer MD5 verified for {ecosystem}: {len(content)} bytes, md5={actual.hex()}, sha256={sha256}")
PY

RUN python - <<'PY'
import hashlib
from pathlib import Path

wheels = tuple(Path("/opt/uv-cache").rglob("skillspector-2.13.9-*.whl"))
if len(wheels) != 1:
    raise RuntimeError(f"Expected one SkillSpector wheel, found {wheels}")
wheel = wheels[0]
digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
evidence = Path("/opt/evidence")
evidence.mkdir(parents=True)
(evidence / "skillspector-wheel.sha256").write_text(f"{digest}  {wheel.name}\n")
print(f"Installed SkillSpector wheel SHA-256: {digest}")
PY

FROM ${PYTHON_IMAGE} AS runtime
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*
ARG OSV_DATE=unknown
LABEL org.opencontainers.image.source="https://github.com/KubeTEE-AI/litellm" \
      org.opencontainers.image.osv-snapshot-date="${OSV_DATE}"
ENV HOME=/tmp \
    TMPDIR=/tmp \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SKILLSPECTOR_OSV_DB_PATH=/opt/osv
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/osv /opt/osv
COPY --from=builder /opt/evidence /opt/evidence
RUN dpkg-query -W -f='${Package}=${Version}\n' > /opt/evidence/debian-packages.txt
COPY litellm/proxy/discovery_endpoints/skill_scanner_adapter/server.py /app/server.py
COPY tools/kubetee-skill-scanner/entrypoint.py /app/entrypoint.py
USER 10001:10001
EXPOSE 8443
ENTRYPOINT ["/opt/venv/bin/python", "/app/entrypoint.py"]
