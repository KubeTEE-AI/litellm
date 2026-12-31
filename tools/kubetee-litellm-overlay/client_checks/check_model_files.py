# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Check, as anyone, which model files a machine of Phala checked before its model server started.

Needs no key and sends no prompt: it reads one public session record of Phala's or RedPill's attested service, Intel's
public certificates and the public file list of Hugging Face. Not part of the image. It runs in it, with the overlay's
own verification code and the pinned quote library, from the root of this repository:

    docker run --rm -v "$PWD/tools/kubetee-litellm-overlay/client_checks:/check:ro" \\
      --entrypoint /app/.venv/bin/python <image of this release> \\
      /check/check_model_files.py <session id>

The session id is ``session_id`` in the envelope of ``X-KubeTEE-Backend-Evidence``, or in the event
``upstream.verified`` of a receipt. ``https://inference.phala.com/v1/aci/sessions`` lists the current ones; the service
keeps a record for a limited time. With ``--evidence <file>`` (``-``: standard input) it takes that envelope instead, as
JSON or as the header's text, and checks the session of every exchange in it. ``check_provider_evidence.py`` checks the
envelope's signature and receipt.

What it checks of a session:

1. the record served now hashes to the session id;
2. all that ``kubetee_model_files`` does, repeated here from that record: the machine's TDX quote up to Intel's root and
   for the TLS key the record names, the boot log, the measured start file, the way of a request for the record's host to
   the service that serves the model, and that this one starts only after a check script has compared every file it loads
   with a list in the same file. The files come from the machine's evidence. Which host and which model of the machine
   this is about is what the record says, signed by the provider's attested gateway through the receipt;
3. for the model and for each add-on and draft model: every line of that list against what Hugging Face publishes for the
   commit. A large file has its SHA-256 there; a small one is downloaded and hashed (``--no-downloads`` leaves those out,
   and then the result is not a pass);
4. with ``--evidence``: the envelope says of the files what came out here, and its receipt names the same model. An
   envelope from a header can be without ``model_files``, where that had no room: this is said, and no refusal.

What it does not show: that an answer was computed with those files: they were checked when the server started. It
does not look at a later change on the machine's disk, or at what the programs in its images do, those of its other
services too. Which host and which model it is about is the record's word, not the machine's: without a receipt that
names the session, it is only what the service published. The repository's name says whose files they are: a smaller
version of a model that somebody else made is that version.

Exit status: 0 verified, 1 refused, 2 could not be checked, which includes a record that does not state the files.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

import httpx

import kubetee_model_files as model_files
import kubetee_redpill_receipts as receipts

HUB: Final = "https://huggingface.co"
MAX_LIST_PAGES: Final = 20
MAX_LIST_BYTES: Final = 16 * 1024 * 1024
MAX_SMALL_FILE: Final = 32 * 1024 * 1024  # Hugging Face keeps files over 10 MB with their SHA-256


class Refused(Exception):
    """A check failed."""


class Unverified(Refused):
    """A check could not be made. Not a pass."""


async def _get(client: httpx.AsyncClient, url: str, limit: int) -> tuple[bytes, httpx.Response]:
    parts: Final[list[bytes]] = []
    async with client.stream("GET", url) as response:
        if response.status_code != 200:
            raise Unverified(f"{response.request.url.host} answered {response.status_code}")
        size = 0
        async for part in response.aiter_bytes():
            size += len(part)
            if size > limit:
                raise Unverified(f"{response.request.url.host} sent more than {limit} bytes")
            parts.append(part)
    return b"".join(parts), response


async def published(client: httpx.AsyncClient, repository: str, revision: str) -> dict[str, dict[str, Any]]:
    """The files of one commit on Hugging Face, by path."""
    url = f"{HUB}/api/models/{repository}/tree/{revision}?recursive=true"
    files: Final[dict[str, dict[str, Any]]] = {}
    for _ in range(MAX_LIST_PAGES):
        body, response = await _get(client, url, MAX_LIST_BYTES)
        files.update((entry["path"], entry) for entry in json.loads(body) if entry["type"] == "file")
        url = response.links.get("next", {}).get("url", "")
        if not url:
            return files
        if not url.startswith(f"{HUB}/api/"):
            break
    raise Unverified("the file list of Hugging Face has no end")


def expected(listed: str) -> dict[str, str]:
    """The SHA-256 of each path, from the list in the start file."""
    return {path: digest for digest, _, path in (line.partition("  ") for line in listed.splitlines())}


async def compare(client: httpx.AsyncClient, files: Mapping[str, Any], listed: str, downloads: bool) -> str:
    """Every line of one list against Hugging Face. Returns what was compared, in words."""
    repository, revision = files["repository"], files["revision"]
    there: Final = await published(client, repository, revision)
    wanted: Final = expected(listed)
    if missing := sorted(wanted.keys() - there.keys()):
        raise Refused(f"{repository} has no {missing[0]} at commit {revision}")
    small: Final = [path for path in wanted if "lfs" not in there[path]]
    for path in wanted.keys() - set(small):
        if there[path]["lfs"]["oid"] != wanted[path]:
            raise Refused(f"{path} has another SHA-256 in {repository} at commit {revision}")
    if small and not downloads:
        raise Unverified(f"{len(wanted) - len(small)} files are the published ones; {len(small)} small files were not "
                         "downloaded, so not compared")
    for path in small:
        content, _ = await _get(client, f"{HUB}/{repository}/resolve/{revision}/{quote(path)}", MAX_SMALL_FILE)
        if hashlib.sha256(content).hexdigest() != wanted[path]:
            raise Refused(f"{path} has another SHA-256 in {repository} at commit {revision}")
    others: Final = sorted(there.keys() - wanted.keys())
    return (f"all {len(wanted)} are the published ones ({len(wanted) - len(small)} by the SHA-256 Hugging Face states, "
            f"{len(small)} downloaded and hashed)"
            + (f"; the commit also has {', '.join(others[:8])}{' and more' if len(others) > 8 else ''}, not on the list"
               if others else ""))


async def check(session_id: str, host: str, client: httpx.AsyncClient, *, downloads: bool = True,
                said: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The checks of one session; ``said`` is the exchange of an envelope that names it."""
    if not re.fullmatch(r"[0-9a-f]{64}", session_id) or host not in receipts.HOSTS:
        raise Unverified("this is not the id of a session record of a host this program knows")
    try:
        status, body = await receipts.fetch_session(session_id, host)
    except httpx.HTTPError as error:
        raise Unverified(f"{host} could not be read ({type(error).__name__})") from error
    if status != 200:
        raise Unverified(f"{host} answered {status} for the session record; it is not served for ever")
    record: Final = receipts.check_session(session_id, body)
    if record.outcome != receipts.SESSION_MATCHES:
        raise (Refused if record.outcome == receipts.SESSION_MISMATCH else Unverified)(record.reason)
    found, lists = await model_files.read(body, time.time())
    if found["state"] != model_files.CHECKED:
        raise (Refused if found["state"] == model_files.NOT_VERIFIED else Unverified)(f"{found['state']}: {found['reason']}")
    if said is not None:
        _same_as_said(found, said)
    print(f"session {session_id}: the record served now has this hash")
    print(f"machine: TDX quote verified for the TLS key the record names; boot log replayed; start file "
          f"{found['compose_hash']} is the measured one")
    print(f"model {found['model']}: the server starts only after its files were checked")
    for name, files in [("model", found), *((each["as"], each) for each in found["also"])]:
        print(f"{name}: {files['repository']} at commit {files['revision']}, {files['files']} files, "
              f"list {files['list_sha256']}")
        try:
            print(f"  Hugging Face: {await compare(client, files, lists[files['list_sha256']], downloads)}")
        except (httpx.HTTPError, LookupError, TypeError, ValueError, AttributeError) as error:
            raise Unverified(f"Hugging Face's answer could not be read ({type(error).__name__})") from error
    return found


def _same_as_said(found: Mapping[str, Any], said: Mapping[str, Any]) -> None:
    stated: Final = said.get("model_files") or {}
    if stated.get("state") == model_files.CHECKED and stated != found:
        raise Refused("the gateway's envelope says something else of the files than the record")
    if stated.get("state") == model_files.NOT_VERIFIED:
        raise Refused("the gateway's envelope says that this evidence does not verify")
    receipt: Final = said.get("receipt")
    of_receipt: Final = model_files.for_receipt(dict(found), receipt) if receipt else found
    if of_receipt["state"] != model_files.CHECKED:
        raise Refused(of_receipt["reason"])
    if stated.get("state") != model_files.CHECKED:
        why: Final = "not stated" if "model_files" in said else "left out: the header had no room for it"
        print(f"the gateway's envelope has no result of its own ({stated.get('reason', why)})")


def envelope(text: str) -> dict[str, Any]:
    """The envelope of ``X-KubeTEE-Backend-Evidence``, from its JSON or from the header's text."""
    stripped: Final = text.strip()
    try:
        document: Final = receipts.parse_json(stripped.encode() if stripped.startswith("{") else
                                              base64.urlsafe_b64decode(stripped + "=" * (-len(stripped) % 4)))
        if document["kind"] != "aci-receipt/1" or not isinstance(document["exchanges"], list):
            raise ValueError("another kind")
    except (LookupError, TypeError, ValueError) as error:
        raise Unverified("this is not an evidence envelope of Phala or RedPill") from error
    return document


def sessions(arguments: argparse.Namespace) -> Iterable[tuple[str, str, Mapping[str, Any] | None]]:
    if arguments.session_id:
        return [(arguments.session_id, arguments.host, None)]
    text: Final = sys.stdin.read() if arguments.evidence == "-" else Path(arguments.evidence).read_text()
    named: Final = [(str(item["session_id"]), str(item["host"]), item) for item in envelope(text)["exchanges"]
                    if item.get("session_id")]
    if not named:
        raise Unverified("no exchange of this envelope names a session")
    return named


async def run(arguments: argparse.Namespace) -> int:
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=True, max_redirects=3) as client:
            for session_id, host, said in sessions(arguments):
                await check(session_id, host, client, downloads=not arguments.no_downloads, said=said)
    except Unverified as error:
        print("COULD NOT BE CHECKED:", error)
        return 2
    except Refused as error:
        print("REFUSED:", error)
        return 1
    except (httpx.HTTPError, OSError) as error:
        print("COULD NOT BE CHECKED:", type(error).__name__)
        return 2
    except (LookupError, TypeError, ValueError, AttributeError, receipts.Rejected) as error:
        print("COULD NOT BE CHECKED: the envelope has another form than this program knows:", type(error).__name__)
        return 2
    finally:
        await receipts.aclose()
    print("not shown: that an answer was computed with these files; they were checked when the server started")
    return 0


def main() -> int:
    parser: Final = argparse.ArgumentParser(description="Check which model files a machine of Phala checked at its start.")
    source: Final = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("session_id", nargs="?", help="64 hexadecimal characters")
    source.add_argument("--evidence", help="a file with the envelope of X-KubeTEE-Backend-Evidence, or - for standard input")
    parser.add_argument("--host", choices=receipts.HOSTS, default=receipts.PHALA_HOST,
                        help="the service that has the record of the session id")
    parser.add_argument("--no-downloads", action="store_true", help="do not download the small files to hash them")
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
