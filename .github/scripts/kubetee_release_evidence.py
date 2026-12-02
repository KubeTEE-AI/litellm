#!/usr/bin/env python3
"""Release evidence for the LiteLLM overlay build workflow.

Two subcommands, both stdlib-only so the build workflow can run them on a bare
runner:

    kubetee_release_evidence.py next-tag --base-tag 1.110.2 \
        --org KubeTEE-AI --package litellm-database --token "$GHCR_TOKEN"
        Print the next ``<base_tag>-kubetee.<n>`` tag by scanning EVERY page of
        the GHCR package-versions API. The previous inline grep read only the
        first page (100 versions), so past that point the counter silently
        stalled and a publish re-issued a live tag. Any API or response-shape
        error exits non-zero instead of falling back to a guess: a wrong guess
        here re-tags a released image.

    kubetee_release_evidence.py manifest --output release-manifest.json ...
        Write the release manifest recorded next to the build evidence:
        source SHA, run URL, base tag/digest, resolved tag, image digest, the
        cosign bundle / provenance references, and a Trivy summary. With
        --published the signed-build evidence is required and a missing piece
        exits non-zero (fail closed); without it the cosign fields stay null
        and the manifest records what a validation build actually produced.

Usage
-----
    python3 kubetee_release_evidence.py next-tag --base-tag B --org O --package P
    python3 kubetee_release_evidence.py manifest --output release-manifest.json ...

Failures print a ``::error::`` line to stderr (the workflow's failure signal)
and exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from typing import Any, Final, cast

SCHEMA_VERSION: Final = "kubetee-litellm-overlay-release-manifest/v1"
DEFAULT_API_BASE: Final = "https://api.github.com"
DEFAULT_PER_PAGE: Final = 100
DEFAULT_MAX_PAGES: Final = 20
MAX_TAG_COUNTER: Final = 10**9  # sanity bound; a "counter" beyond this is not ours


class ReleaseEvidenceError(Exception):
    """Raised when evidence cannot be resolved; callers must fail closed."""


# ---------------------------------------------------------------------------
# next-tag: paginated auto-increment
# ---------------------------------------------------------------------------

def counter_pattern(base_tag: str) -> re.Pattern[str]:
    """Exact-match pattern for our ``<base_tag>-kubetee.<n>`` release tags."""
    if not base_tag:
        raise ReleaseEvidenceError("base tag must be non-empty")
    return re.compile(re.escape(base_tag) + r"-kubetee\.([0-9]+)\Z")


def counters_in_versions(versions: Iterable[Any], base_tag: str) -> list[int]:
    """Extract release counters from one page of GHCR package-version objects."""
    pattern = counter_pattern(base_tag)
    counters: list[int] = []
    for version in versions:
        if not isinstance(version, dict):
            raise ReleaseEvidenceError(f"package version entry is not an object: {version!r}")
        tags = ((version.get("metadata") or {}).get("container") or {}).get("tags") or []
        if not isinstance(tags, list):
            raise ReleaseEvidenceError(f"package version tags are not a list: {tags!r}")
        for tag in tags:
            match = pattern.fullmatch(str(tag))
            if match is not None:
                counter = int(match.group(1))
                if counter > MAX_TAG_COUNTER:
                    raise ReleaseEvidenceError(f"implausible release counter in tag {tag!r}")
                counters.append(counter)
    return counters


def fetch_counters_across_pages(
    fetch_page: Callable[[int, int], Any],
    base_tag: str,
    *,
    per_page: int = DEFAULT_PER_PAGE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[int]:
    """Walk every page of package versions and collect release counters.

    Stops at the first empty page. If ``max_pages`` is exhausted without one,
    raises instead of guessing: the whole point of the scan is that the next
    counter is above every counter ever issued.
    """
    counters: list[int] = []
    for page in range(1, max_pages + 1):
        versions = fetch_page(page, per_page)
        if not versions:
            return counters
        counters.extend(counters_in_versions(versions, base_tag))
    raise ReleaseEvidenceError(
        f"no empty page within {max_pages} pages of package versions; refusing to guess the next tag"
    )


def next_tag(base_tag: str, counters: Iterable[int]) -> str:
    counters = list(counters)
    return f"{base_tag}-kubetee.{(max(counters) if counters else 0) + 1}"


def _fetch_versions_page(url: str, token: str | None) -> Any:
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ReleaseEvidenceError(f"package versions request failed for {url}: {error}") from error
    if not isinstance(payload, list):
        raise ReleaseEvidenceError(f"package versions response is not a list: {payload!r}")
    return payload


def resolve_next_tag(
    *,
    base_tag: str,
    org: str,
    package: str,
    token: str | None,
    api_base: str = DEFAULT_API_BASE,
    per_page: int = DEFAULT_PER_PAGE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> str:
    encoded = urllib.parse.quote(package, safe="")

    def fetch_page(page: int, page_size: int) -> Any:
        return _fetch_versions_page(
            f"{api_base}/orgs/{org}/packages/container/{encoded}/versions?per_page={page_size}&page={page}",
            token,
        )

    counters = fetch_counters_across_pages(fetch_page, base_tag, per_page=per_page, max_pages=max_pages)
    return next_tag(base_tag, counters)


# ---------------------------------------------------------------------------
# manifest: release-manifest.json
# ---------------------------------------------------------------------------

def trivy_summary(report: dict[str, Any]) -> dict[str, Any]:
    findings: dict[str, int] = {}
    targets: list[str] = []
    for result in report.get("Results") or []:
        if not isinstance(result, dict):
            continue
        target = result.get("Target")
        if target:
            targets.append(str(target))
        for vulnerability in result.get("Vulnerabilities") or []:
            if not isinstance(vulnerability, dict):
                raise ReleaseEvidenceError(f"trivy vulnerability entry is not an object: {vulnerability!r}")
            severity = str(vulnerability.get("Severity") or "UNKNOWN").upper()
            findings[severity] = findings.get(severity, 0) + 1
    return {
        "artifactName": report.get("ArtifactName"),
        "targetsScanned": targets,
        "findingsBySeverity": dict(sorted(findings.items())),
        "totalFindings": sum(findings.values()),
    }


def _evidence_file(path: str | None) -> str | None:
    """Record an evidence file by its artifact basename, or null when absent."""
    return path.rsplit("/", 1)[-1] if path else None


def build_manifest(
    *,
    repository: str | None,
    source_sha: str | None,
    ref: str | None,
    event_name: str | None,
    run_url: str | None,
    base_tag: str | None,
    base_digest: str | None,
    tag: str | None,
    image_repo: str | None,
    image_digest: str | None,
    published: bool,
    cosign_bundle: str | None,
    cosign_verification: str | None,
    provenance: str | None,
    provenance_verification: str | None,
    provenance_type: str,
    certificate_identity: str | None,
    certificate_oidc_issuer: str | None,
    trivy_report: str | None,
    trivy: dict[str, Any] | None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    cosign = {
        "signedImage": f"{image_repo}@{image_digest}" if published and image_repo and image_digest else None,
        "signatureBundle": _evidence_file(cosign_bundle),
        "signatureVerification": _evidence_file(cosign_verification),
        "provenancePredicate": _evidence_file(provenance),
        "provenancePredicateType": provenance_type,
        "provenanceVerification": _evidence_file(provenance_verification),
        "certificateIdentity": certificate_identity,
        "certificateOidcIssuer": certificate_oidc_issuer,
    }
    manifest: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "generatedAt": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "published": published,
        "source": {"repository": repository, "sha": source_sha, "ref": ref, "eventName": event_name},
        "run": {"url": run_url},
        "base": {"tag": base_tag, "digest": base_digest},
        "image": {"reference": image_repo, "tag": tag, "digest": image_digest},
        "cosign": cosign,
        "trivy": {"report": _evidence_file(trivy_report) if trivy is not None else None, "summary": trivy},
    }
    expected = {
        "source.sha": source_sha,
        "run.url": run_url,
        "base.tag": base_tag,
        "base.digest": base_digest,
        "image.tag": tag,
        "image.digest": image_digest,
        "trivy.summary": trivy,
    }
    if published:
        expected.update(
            {
                "cosign.signatureBundle": cosign["signatureBundle"],
                "cosign.signatureVerification": cosign["signatureVerification"],
                "cosign.provenancePredicate": cosign["provenancePredicate"],
                "cosign.provenanceVerification": cosign["provenanceVerification"],
            }
        )
    missing = [name for name, value in expected.items() if value in (None, "")]
    manifest["missing"] = missing
    manifest["complete"] = not missing
    return manifest


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReleaseEvidenceError(f"{name} is not an object")
    return cast(dict[str, Any], value)


def staging_dispatch_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    """Translate one completed, signed release record into a staging request."""
    source = _object(manifest.get("source"), "release source")
    image = _object(manifest.get("image"), "release image")
    cosign = _object(manifest.get("cosign"), "cosign evidence")
    run = _object(manifest.get("run"), "release run")
    if manifest.get("schemaVersion") != SCHEMA_VERSION:
        raise ReleaseEvidenceError("staging candidate has an unknown manifest schema")
    if (
        manifest.get("published") is not True
        or manifest.get("complete") is not True
        or manifest.get("missing")
        or source.get("ref") != "refs/heads/kubetee-prod"
        or source.get("eventName") != "push"
    ):
        raise ReleaseEvidenceError("only a complete signed release from kubetee-prod may enter staging")
    if cosign.get("signedImage") != f"{image.get('reference')}@{image.get('digest')}":
        raise ReleaseEvidenceError("signed release image does not match the candidate")
    fields = {"image_tag": image.get("tag"), "image_digest": image.get("digest"), "source_run": run.get("url")}
    if not all(isinstance(value, str) and value for value in fields.values()):
        raise ReleaseEvidenceError("signed release record is missing candidate identity")
    return {"event_type": "litellm-staging-candidate", "client_payload": fields}


def _read_trivy_report(path: str | None) -> tuple[dict[str, Any] | None, list[str]]:
    """Return (summary, errors); a missing report is not itself an error here."""
    if not path:
        return None, []
    try:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
    except FileNotFoundError:
        return None, []
    except (OSError, ValueError) as error:
        return None, [f"trivy report {path} unreadable: {error}"]
    if not isinstance(report, dict):
        return None, [f"trivy report {path} is not an object: {report!r}"]
    return trivy_summary(report), []


def _manifest_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kubetee_release_evidence.py manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repository")
    parser.add_argument("--source-sha")
    parser.add_argument("--ref")
    parser.add_argument("--event-name")
    parser.add_argument("--run-url")
    parser.add_argument("--base-tag")
    parser.add_argument("--base-digest")
    parser.add_argument("--tag")
    parser.add_argument("--image-repo")
    parser.add_argument("--image-digest")
    parser.add_argument("--published", action="store_true", help="signed build: cosign evidence is required")
    parser.add_argument("--cosign-bundle")
    parser.add_argument("--cosign-verification")
    parser.add_argument("--provenance")
    parser.add_argument("--provenance-verification")
    parser.add_argument("--provenance-type", default="slsaprovenance")
    parser.add_argument("--certificate-identity")
    parser.add_argument("--certificate-oidc-issuer")
    parser.add_argument("--trivy-report")
    return parser


def _staging_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kubetee_release_evidence.py staging-dispatch")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser


def _next_tag_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kubetee_release_evidence.py next-tag")
    parser.add_argument("--base-tag", required=True)
    parser.add_argument("--org", required=True)
    parser.add_argument("--package", required=True)
    parser.add_argument("--token")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--per-page", type=int, default=DEFAULT_PER_PAGE)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    return parser


def _truthy_files_present(published: bool, arguments: argparse.Namespace) -> list[str]:
    """Evidence files a signed build must have produced (fail closed)."""
    if not published:
        return []
    required = {
        "cosign.signatureBundle": arguments.cosign_bundle,
        "cosign.signatureVerification": arguments.cosign_verification,
        "cosign.provenancePredicate": arguments.provenance,
        "cosign.provenanceVerification": arguments.provenance_verification,
        "trivy.report": arguments.trivy_report,
    }
    return [name for name, path in required.items() if not path or not os.path.isfile(path)]


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    if not arguments:
        print(  # noqa: T201  # the ::error:: line to stderr is the workflow's failure signal
            "::error::kubetee_release_evidence.py requires a subcommand (next-tag|manifest)", file=sys.stderr
        )
        return 2
    command, rest = arguments[0], arguments[1:]
    try:
        if command == "next-tag":
            options = _next_tag_parser().parse_args(rest)
            tag = resolve_next_tag(
                base_tag=options.base_tag,
                org=options.org,
                package=options.package,
                token=options.token,
                api_base=options.api_base,
                per_page=options.per_page,
                max_pages=options.max_pages,
            )
            print(tag)  # noqa: T201  # stdout line is the resolved tag for $GITHUB_ENV
            return 0
        if command == "staging-dispatch":
            options = _staging_parser().parse_args(rest)
            try:
                with open(options.manifest, encoding="utf-8") as handle:
                    manifest_value = json.load(handle)
            except (OSError, ValueError) as error:
                raise ReleaseEvidenceError(f"staging manifest unreadable: {error}") from error
            manifest = _object(manifest_value, "staging manifest")
            payload = staging_dispatch_payload(manifest)
            with open(options.output, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
            print(f"staging candidate payload written to {options.output}")  # noqa: T201  # CI progress
            return 0
        if command == "manifest":
            options = _manifest_parser().parse_args(rest)
            trivy, errors = _read_trivy_report(options.trivy_report)
            missing_files = _truthy_files_present(options.published, options)
            manifest = build_manifest(
                repository=options.repository,
                source_sha=options.source_sha,
                ref=options.ref,
                event_name=options.event_name,
                run_url=options.run_url,
                base_tag=options.base_tag,
                base_digest=options.base_digest,
                tag=options.tag,
                image_repo=options.image_repo,
                image_digest=options.image_digest,
                published=options.published,
                cosign_bundle=options.cosign_bundle,
                cosign_verification=options.cosign_verification,
                provenance=options.provenance,
                provenance_verification=options.provenance_verification,
                provenance_type=options.provenance_type,
                certificate_identity=options.certificate_identity,
                certificate_oidc_issuer=options.certificate_oidc_issuer,
                trivy_report=options.trivy_report,
                trivy=trivy,
            )
            # A named evidence file that does not exist is missing evidence.
            if missing_files:
                manifest["missing"] = sorted(set(manifest["missing"]) | set(missing_files))
                manifest["complete"] = False
            with open(options.output, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\n")
            print(f"wrote {options.output}")  # noqa: T201  # CLI progress line
            for error in errors:
                print(f"::error::{error}", file=sys.stderr)  # noqa: T201  # workflow failure signal
            for name in missing_files:
                print(  # noqa: T201  # workflow failure signal
                    f"::error::signed build is missing required evidence: {name}", file=sys.stderr
                )
            fail_closed = bool(errors) or bool(options.published and (missing_files or manifest["missing"]))
            return 1 if fail_closed else 0
        print(f"::error::unknown subcommand {command!r}", file=sys.stderr)  # noqa: T201  # workflow failure signal
        return 2
    except ReleaseEvidenceError as error:
        print(f"::error::{error}", file=sys.stderr)  # noqa: T201  # workflow failure signal
        return 1


if __name__ == "__main__":
    sys.exit(main())
