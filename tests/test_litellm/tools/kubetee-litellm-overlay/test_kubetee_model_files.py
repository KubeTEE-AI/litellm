# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Which model files a machine checked before its server started (kubetee_model_files), and the program for clients.

Two real session records of Phala's service (fixtures/phala_model_files: ``glm-5.3``, ``kimi-k3.1-pro``) go through every
step, with their real quotes and Intel's collateral of the day. They are smaller than what is served: the evidence is not
base64 there, and holds only the members a check reads. ``start_files.json`` has the other forms of start file that ran
that day, each cut to the four services on the way of a request and the files they get. Everything that is changed is
changed here.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import aci_support as support  # noqa: E402
from aci_support import PHALA, REDPILL  # noqa: E402

sys.path.insert(0, str(support.OVERLAY / "client_checks"))

import check_model_files as client  # noqa: E402
import kubetee_aci_evidence as aci  # noqa: E402
import kubetee_model_files as model_files  # noqa: E402
import kubetee_provider_evidence as provider  # noqa: E402
import kubetee_redpill_receipts as receipts  # noqa: E402
import test_kubetee_aci_evidence as calls  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
RECORDS = {name: json.loads((FIXTURES / f"phala_model_files/{name}.json").read_text())
           for name in ("glm-5.3", "kimi-k3.1-pro")}
FORMS = json.loads((FIXTURES / "phala_model_files/start_files.json").read_text())
INTEL = json.loads((FIXTURES / "phala_model_files/collateral.json").read_text())
AT = float(INTEL["at"])
REAL_CHECK_QUOTE = receipts.check_quote
GLM = {
    "state": "checked_at_start", "model": "z-ai/glm-5.3", "repository": "nvidia/GLM-5.3-NVFP4",
    "revision": "e3b8f9f2fad29727dfa95e766c5cac18ea1414bf", "files": 57,
    "list_sha256": "09b88f86b5c9a42a91ac2c664de125b025b373d6d1afbf0dfbee08dbfd2daadc",
    "compose_hash": "493697fa5d4bab6bb0c5adcc180ecc1b646a3e201a91a105a3eb837489a754c4",
    "also": [{"as": "add-on unc", "repository": "PhalaCloud/GLM-5.3-NVFP4-Uncensored-LoRA",
              "revision": "3b7a044bf47f4dc3f0d6488a959580a5830a28ec", "files": 2,
              "list_sha256": "a97438d8a9c12c0e324d3407576577eda070aa40ef78642a2aafe4b9425a8492"}]}
KIMI = {
    "state": "checked_at_start", "model": "moonshotai/kimi-k3.1-pro", "repository": "moonshotai/Kimi-K3.1-Pro",
    "revision": "6d0a0202956796543364d666ab19c6ad1a494ee1", "files": 108,
    "list_sha256": "f7984d1864d685441351adef32ea6e586ef2a925b9d2e432443409d63387eadc",
    "compose_hash": "28fcd1caf2c3288c055dcf495122e65b0250f133d694b71d86bbf258c62bedd3",
    "also": [{"as": "draft model", "repository": "RadixArk/Kimi-K3.1-Dflash2-Preview",
              "revision": "d0d8bc2e3c6d0a195d2e00a49017e71ca8d881f1", "files": 2,
              "list_sha256": "68c274bf39867b97dd5002a4f6e5d844543316412d755b05313916fb81222252"},
             {"as": "add-on unc", "repository": "PhalaCloud/Kimi-K3.1-Pro-Uncensored-LoRA",
              "revision": "c9f08ed0af722db3d997163932aaf0c9cc19cdb0", "files": 3,
              "list_sha256": "0507c64e04f6df8640902279c5f71f6916bb1b16f76ab5cbf79d5f4ed29f5e2b"}]}
OTHER = "0" * 64


@pytest.fixture(autouse=True)
def intel(monkeypatch):
    """No network: Intel's committed collateral, at the time it was fetched, under the default policy."""
    tq = pytest.importorskip("kubetee_tdx_quote")
    pytest.importorskip("dcap_qvl")
    monkeypatch.delenv(receipts.TCB_POLICY_ENV, raising=False)
    monkeypatch.delenv(tq.COLLATERAL_URL_ENV, raising=False)

    async def committed(_: bytes) -> str:
        return json.dumps(INTEL["collateral"])
    cache = tq.CollateralCache(fetch=committed, clock=lambda: AT)

    async def check_quote(raw: bytes, bound: bytes, _now: float, _collateral: Any = None) -> receipts.QuoteCheck:
        return await REAL_CHECK_QUOTE(raw, bound, AT, cache)
    monkeypatch.setattr(receipts, "check_quote", check_quote)
    for host in receipts.HOSTS:
        model_files.records(host).clear()


def record(name: str) -> dict[str, Any]:
    return copy.deepcopy(RECORDS[name])


def as_served(document: dict[str, Any]) -> dict[str, Any]:
    """The record with its evidence as the service serves it."""
    held = json.dumps(document["evidence"]).encode()
    return {**document, "evidence": {"digest": "sha256:" + support.sha256(held),
                                     "data": "data:application/json;base64," + base64.b64encode(held).decode()}}


def body_of(document: dict[str, Any]) -> bytes:
    return json.dumps(as_served(document)).encode()


def session_id(document: dict[str, Any]) -> str:
    return support.sha256(receipts.jcs(as_served(document)))


async def read(document: dict[str, Any]) -> dict[str, Any]:
    body = body_of(document)
    assert receipts.check_session(session_id(document), body).outcome == receipts.SESSION_MATCHES
    return (await model_files.read(body, AT))[0]


def tcb(document: dict[str, Any]) -> dict[str, Any]:
    return document["evidence"]["info"]["tcb_info"]


# --- the real records -----------------------------------------------------------------------------------------

@pytest.mark.parametrize(("name", "expected"), [("glm-5.3", GLM), ("kimi-k3.1-pro", KIMI)])
async def test_a_real_record_says_which_files_its_machine_checked(name, expected):
    document = record(name)
    found, lists = await model_files.read(body_of(document), AT)
    assert found == expected
    parts = [found, *found["also"]]
    assert set(lists) == {part["list_sha256"] for part in parts}
    for part in parts:
        listed = lists[part["list_sha256"]]
        assert support.sha256(listed.encode()) == part["list_sha256"] and len(listed.splitlines()) == part["files"]


async def test_the_record_of_an_add_on_names_the_same_files():
    document = record("glm-5.3")
    document["claims"]["extra"]["canonical_model_id"] = "z-ai/glm-5.3:unc"
    assert await read(document) == {**GLM, "model": "z-ai/glm-5.3:unc"}
    document["claims"]["extra"]["canonical_model_id"] = "z-ai/glm-5.3:other"
    assert await read(document) == {"state": "not_stated", "reason": "the server does not load the add-on of this model"}


def flipped(text: str, at: int) -> str:
    return text[:at] + ("0" if text[at] != "0" else "1") + text[at + 1:]


def change_start_file(document: dict[str, Any], old: str, new: str) -> None:
    assert old in tcb(document)["app_compose"]
    tcb(document)["app_compose"] = tcb(document)["app_compose"].replace(old, new, 1)


def change_event(document: dict[str, Any], name: str, **changes: Any) -> None:
    next(event for event in tcb(document)["event_log"] if event["event"] == name).update(changes)


def rebound(document: dict[str, Any]) -> None:
    """A start file and a log that agree with each other, and not with the quote."""
    change_start_file(document, "GLM", "GLN")
    payload = support.sha256(tcb(document)["app_compose"].encode())
    event = next(event for event in tcb(document)["event_log"] if event["event"] == "compose-hash")
    event.update(event_payload=payload, digest=hashlib.sha384(
        event["event_type"].to_bytes(4, "little") + b":compose-hash:" + bytes.fromhex(payload)).hexdigest())


@pytest.mark.parametrize("change", [
    pytest.param(lambda it: it["evidence"].update(intel_quote=flipped(it["evidence"]["intel_quote"], 1200)), id="quote"),
    pytest.param(lambda it: it["evidence"].update(intel_quote=it["evidence"]["intel_quote"][:4000]), id="cut quote"),
    pytest.param(lambda it: it["evidence"].update(request_nonce=OTHER), id="nonce"),
    pytest.param(lambda it: it["evidence"].update(signing_address="0x" + "11" * 20), id="signing address"),
    pytest.param(lambda it: it["channel_binding"][0].update(spki_sha256=OTHER), id="TLS key"),
    pytest.param(lambda it: it["channel_binding"][0].update(type="another"), id="a key of another kind"),
    pytest.param(lambda it: it["channel_binding"].append(it["channel_binding"][0]), id="two TLS keys"),
    pytest.param(lambda it: change_start_file(it, "GLM", "GLN"), id="start file"),
    pytest.param(lambda it: change_start_file(it, "  model-00001", "  model-10001"), id="list"),
    pytest.param(rebound, id="start file and log"),
    pytest.param(lambda it: change_event(it, "os-image-hash", event_payload=OTHER), id="event"),
    pytest.param(lambda it: tcb(it).update(event_log=[]), id="no log"),
    pytest.param(lambda it: tcb(it)["event_log"].reverse(), id="order of the log"),
    pytest.param(lambda it: it["evidence"].pop("vm_config"), id="no OS image"),
])
async def test_evidence_that_was_changed_does_not_verify(change):
    document = record("glm-5.3")
    change(document)
    found = await read(document)
    assert (found["state"], set(found)) == ("evidence_not_verified", {"state", "reason"})


async def test_a_quote_whose_tcb_the_policy_refuses_is_not_verified(monkeypatch):
    async def refused(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_TCB_REFUSED, "OutOfDate")
    monkeypatch.setattr(receipts, "check_quote", refused)
    assert (await read(record("glm-5.3")))["state"] == "evidence_not_verified"


async def test_without_intels_collateral_nothing_is_said(monkeypatch):
    async def unchecked(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_UNCHECKED, "no collateral")
    monkeypatch.setattr(receipts, "check_quote", unchecked)
    assert await read(record("glm-5.3")) == {"state": "not_checked", "reason": "the quote could not be checked now"}


async def test_a_system_that_is_not_known_proves_nothing_of_the_start_file(monkeypatch):
    monkeypatch.setattr(model_files, "OS_IMAGES", frozenset({OTHER}))
    assert await read(record("glm-5.3")) == {
        "state": "not_stated", "reason": "the machine's system is not one this gateway knows"}


@pytest.mark.parametrize("path", sorted((FIXTURES / "phala_aci/sessions").glob("*.json")), ids=lambda path: path.stem[:8])
async def test_the_real_record_of_another_upstream_says_nothing_of_the_files(path):
    body = path.read_bytes()
    assert json.loads(body)["verifier_id"] != model_files.VERIFIER
    assert (await model_files.read(body, AT))[0]["state"] == "not_in_record"


ODD = [None, True, 7, 1.5, "x", "", [], {}, [None], {"x": None}, "\ud800"]


@pytest.mark.parametrize("path", [
    (), ("verifier_id",), ("channel_binding",), ("channel_binding", 0), ("channel_binding", 0, "origin"),
    ("channel_binding", 0, "spki_sha256"), ("claims",), ("claims", "extra"), ("claims", "extra", "canonical_model_id"),
    ("evidence",), ("evidence", "data"), ("evidence", "intel_quote"), ("evidence", "request_nonce"),
    ("evidence", "signing_address"), ("evidence", "vm_config"), ("evidence", "info"), ("evidence", "info", "tcb_info"),
    ("evidence", "info", "tcb_info", "app_compose"), ("evidence", "info", "tcb_info", "event_log"),
    ("evidence", "info", "tcb_info", "event_log", 0)], ids=lambda path: ".".join(map(str, path)) or "record")
async def test_unusual_types_in_a_record_are_a_result_and_never_an_error(path):
    for value in ODD:
        document: Any = record("glm-5.3")
        if path[:2] == ("evidence", "data"):
            document = as_served(document)
        elif path[:1] == ("evidence",) and len(path) > 1:
            _put(document, path, value)
            document = as_served(document)
            path_left: tuple[Any, ...] = ()
        else:
            document = as_served(document)
        if path[:1] != ("evidence",) or path in {("evidence",), ("evidence", "data")}:
            path_left = path
        document = _put(document, path_left, value) if path_left or not path else document
        found, _ = await model_files.read(json.dumps(document).encode(), AT)
        assert found["state"] in {"not_stated", "evidence_not_verified", "not_in_record"}, (value, found)
        assert set(found) == {"state", "reason"}


def _put(document: Any, path: tuple[Any, ...], value: Any) -> Any:
    if not path:
        return value
    place = document
    for step in path[:-1]:
        place = place[step]
    place[path[-1]] = value
    return document


@pytest.mark.parametrize("body", [b"", b"{", b"\xff", b"[" * 100_000, b'{"verifier_id":1,"verifier_id":2}', b"NaN"])
async def test_a_record_that_is_not_json_is_a_result(body):
    assert (await model_files.read(body, AT))[0]["state"] == "evidence_not_verified"


# --- the start file: as if a machine had measured it ------------------------------------------------------------

@pytest.fixture
def measured(monkeypatch):
    """``read`` for a machine whose quote is good and whose measured start file is the given one."""
    async def good(*_: Any) -> receipts.QuoteCheck:
        return receipts.QuoteCheck(receipts.QUOTE_VERIFIED, "TCB UpToDate", {"rtmr3": OTHER})
    monkeypatch.setattr(receipts, "check_quote", good)

    async def ask(app_compose: Any, host: str, model: str) -> dict[str, Any]:
        monkeypatch.setattr(model_files, "_measured", lambda *_: (app_compose, next(iter(model_files.OS_IMAGES))))
        document = record("glm-5.3")
        document["channel_binding"][0]["origin"] = f"https://{host}"
        document["claims"]["extra"]["canonical_model_id"] = model
        return await read(document)
    return ask


class StartFile:
    """A start file taken apart, to change it."""

    def __init__(self, name: str) -> None:
        if name in RECORDS:
            self.host = record(name)["channel_binding"][0]["origin"].removeprefix("https://")
            self.model = record(name)["claims"]["extra"]["canonical_model_id"]
            self.app = json.loads(tcb(record(name))["app_compose"])
            self.compose = yaml.safe_load(self.app.pop("docker_compose_file"))
        else:
            form = copy.deepcopy(FORMS[name])
            self.host, self.model, self.app, self.compose = form["host"], name, form["app"], form["compose"]
        services = self.compose["services"]
        self.ingress = next(service for service in services.values() if "ports" in service)
        self.proxy = next(service for service in services.values() if service["image"].startswith("haproxy:"))
        self.front = next(service for service in services.values() if (service.get("environment") or {}).get(
            "TLS_CERT_PATH") == f"/evidences/cert-{self.host}.pem")
        self.name = self.front["environment"]["UPSTREAM"].split("/")[2].split(":")[0]
        self.server = services[self.name]

    @property
    def services(self) -> dict[str, Any]:
        return self.compose["services"]

    @property
    def script(self) -> str:
        return self.server["entrypoint"][2]

    @script.setter
    def script(self, text: str) -> None:
        self.server["entrypoint"][2] = text

    def replace(self, old: str, new: str) -> None:
        assert self.script.count(old) >= 1, old
        self.script = self.script.replace(old, new, 1)

    def source(self, target: str, service: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.compose["configs"][next(config["source"] for config in (service or self.server)["configs"]
                                            if config["target"] == target)]

    def proxied(self, old: str, new: str) -> None:
        """Another line in the proxy's settings."""
        held = self.source(PROXY_SETTINGS, self.proxy)
        assert old in held["content"], old
        held["content"] = held["content"].replace(old, new, 1)

    def text(self) -> str:
        return json.dumps({**self.app, "docker_compose_file": yaml.safe_dump(self.compose, sort_keys=False, width=10_000)})


PROXY_SETTINGS = "/usr/local/etc/haproxy/haproxy.cfg"


@pytest.mark.parametrize(("name", "repository", "files", "also"), [
    ("glm-5.3", "nvidia/GLM-5.3-NVFP4", 57, ["add-on unc"]),
    ("kimi-k3.1-pro", "moonshotai/Kimi-K3.1-Pro", 108, ["draft model", "add-on unc"]),
    ("qwen/qwen4-35b-a3b", "RadixArk/Qwen4-35B-A3B-NVFP4", 36, ["add-on unc-r3-b718109a"]),
    ("google/gemma-4-31b-it", "nvidia/Gemma-4-31B-IT-NVFP4", 12, []),
    ("qwen/qwen3-embedding-8b", "Qwen/Qwen3-Embedding-8B", 14, []),
    ("deepseek/deepseek-v4.1-flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1214", 85, ["add-on unc"]),
    ("ath-maas/ovisocr3", "ATH-MaaS/OvisOCR3", None, []),
    ("qwen/qwen-2.5-7b-instruct", "RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic", None, []),
])
async def test_each_form_that_ran_that_day_is_known(measured, name, repository, files, also):
    start = StartFile(name)
    found = await measured(start.text(), start.host, start.model)
    assert found["state"] == "checked_at_start", found
    assert (found["repository"], [each["as"] for each in found["also"]]) == (repository, also)
    assert files is None or found["files"] == files


async def test_a_server_whose_start_file_does_not_name_its_model_is_not_stated(measured):
    start = StartFile("kev-latest")
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"


def swap_check_and_server(start: StartFile) -> None:
    checks, _, server = start.script.rstrip("\n").rpartition(" && ")
    start.script = f"{server} && {checks}"


def checks_of(start: StartFile) -> list[str]:
    return [step for step in start.script.replace("\n", " && ").split(" && ") if step.startswith("sh /etc/weights/check.sh")]


def first_check(start: StartFile) -> str:
    return checks_of(start)[0]


def snapshots(start: StartFile) -> list[str]:
    return [step.split(" ")[3] for step in checks_of(start)]


def lists(start: StartFile) -> list[str]:
    return [step.split(" ")[2] for step in checks_of(start)]


def option(start: StartFile, name: str, value: str) -> None:
    start.server["command"][start.server["command"].index(name) + 1] = value


def rename(start: StartFile, repository: str) -> None:
    """The same start with another folder for the model, everywhere."""
    old = snapshots(start)[0].split("/")[2]
    start.script = start.script.replace(old, repository)
    start.server["command"] = [word.replace(old, repository) for word in start.server["command"]]


def second_server(start: StartFile, **changes: Any) -> None:
    start.services["another"] = {**copy.deepcopy(start.server), "container_name": "another", **changes}


def add_service(start: StartFile, **service: Any) -> None:
    start.services["another"] = {"image": f"x@sha256:{OTHER}", "networks": ["serving-private"], **service}


def renamed(start: StartFile, name: str) -> None:
    """The model's server as a service of another name, with all that goes there."""
    start.services[name] = start.services.pop(start.name)
    start.server.pop("container_name")
    start.front["environment"]["UPSTREAM"] = f"http://{name}:30000"
    start.proxied(f"{start.name}:30000", f"{name}:30000")


def healthcheck(*words: str) -> dict[str, Any]:
    return {"test": ["CMD", "curl", "--fail", "--silent", "--max-time", "10", *words], "interval": "30s"}


RELOAD = ("-H", "Authorization: Bearer k", "-d", '{"model_path":"/root/.cache/other"}',
          "http://127.0.0.1:30000/update_weights_from_disk")


STARTS: dict[str, Any] = {
    "|| true": lambda it: it.replace(first_check(it), first_check(it) + " || true"),
    "|| true at the end": lambda it: it.replace(" && exec", " || true && exec"),
    "; for &&": lambda it: it.replace(" && ", " ; "),
    "& for &&": lambda it: it.replace(" && ", " & "),
    "a new line for &&": lambda it: it.replace(" && ", "\n"),
    "check after exec": swap_check_and_server,
    "no check": lambda it: setattr(it, "script", 'exec "$$@"'),
    "the check in a comment": lambda it: setattr(it, "script", f'# {first_check(it)} && exec "$$@"\nexec "$$@"'),
    "exec in front": lambda it: setattr(it, "script", f'exec "$$@"\n{it.script}'),
    "set +e in front": lambda it: setattr(it, "script", f"set +e\n{it.script}"),
    "a function named sh": lambda it: setattr(it, "script", f"sh() {{ :; }}\n{it.script}"),
    "a command behind": lambda it: setattr(it, "script", it.script.rstrip("\n") + " extra"),
    "one snapshot with two lists": lambda it: it.replace(
        first_check(it), f"{first_check(it)} && {first_check(it).replace(*lists(it)[:2])}"),
    "a third argument": lambda it: it.replace(first_check(it), first_check(it) + " --structure-only"),
    "a list alone": lambda it: it.replace(first_check(it), first_check(it).rsplit(" ", 1)[0]),
    "another script": lambda it: it.replace("/etc/weights/check.sh", "/etc/weights/ok.sh"),
    "a list that is not in the file": lambda it: it.replace(first_check(it).split(" ")[2], "/etc/weights/none.sha256"),
    "a list outside of the folder": lambda it: it.replace(first_check(it).split(" ")[2], "/hub/list.sha256"),
    "a short commit": lambda it: it.replace(snapshots(it)[0], snapshots(it)[0][:-1]),
    "a branch for a commit": lambda it: it.replace(snapshots(it)[0], snapshots(it)[0].rsplit("/", 1)[0] + "/main"),
    "another commit is checked": lambda it: it.replace(snapshots(it)[0], flipped(snapshots(it)[0], len(snapshots(it)[0]) - 1)),
    "a snapshot that names no owner": lambda it: rename(it, "models--GLM-5.3"),
    "a snapshot that names an empty owner": lambda it: rename(it, "models----GLM-5.3"),
    "a snapshot that names two owners": lambda it: rename(it, "models--a--b--GLM-5.3"),
    "an unmeasured value": lambda it: it.replace(first_check(it), "$TOKEN" + first_check(it)),
    "sh -c": lambda it: it.server["entrypoint"].__setitem__(1, "-c"),
    "another shell": lambda it: it.server["entrypoint"].__setitem__(0, "/hub/sh"),
    "words behind the script's name": lambda it: it.server["entrypoint"].append("python"),
    "an entrypoint in one line": lambda it: it.server.update(entrypoint="sh -ec 'exec sglang serve'"),
    "a command in one line": lambda it: it.server.update(command=" ".join(it.server["command"])),
    "no entrypoint": lambda it: it.server.pop("entrypoint"),
}
LOADS: dict[str, Any] = {
    "another commit is loaded": lambda it: option(it, "--model-path", flipped(snapshots(it)[0], len(snapshots(it)[0]) - 1)),
    "a folder that is not checked": lambda it: option(it, "--model-path", "/root/.cache/model"),
    "a folder above the snapshot": lambda it: option(it, "--model-path", snapshots(it)[0] + "/../other"),
    "a name on the hub": lambda it: option(it, "--model-path", "zai-org/GLM-5.3"),
    "a second path": lambda it: it.server["command"].extend(["--model-path", snapshots(it)[0]]),
    "a second path with =": lambda it: it.server["command"].append(f"--model-path={snapshots(it)[0]}"),
    "two folders in one option": lambda it: it.server["command"].insert(
        it.server["command"].index("--model-path") + 2, snapshots(it)[1]),
    "a folder as SGLang does not take it": lambda it: (
        it.server["command"].remove("--model-path"), it.server["command"].remove(snapshots(it)[0]),
        it.server["command"].insert(2, snapshots(it)[0])),
    "no path": lambda it: it.server["command"].remove("--model-path"),
    "an add-on that is not checked": lambda it: option(it, "--lora-paths", "unc=/root/.cache/add-on"),
    "an add-on of another commit": lambda it: option(
        it, "--lora-paths", "unc=" + flipped(snapshots(it)[1], len(snapshots(it)[1]) - 1)),
    "a second add-on that is not checked": lambda it: it.server["command"].insert(
        it.server["command"].index("--lora-paths") + 2, "more=/root/.cache/add-on"),
    "a draft model that is not checked": lambda it: it.server["command"].extend(
        ["--speculative-draft-model-path", "/root/.cache/draft"]),
    "a tokenizer from elsewhere": lambda it: it.server["command"].extend(["--tokenizer-path", "other/tokenizer"]),
    "an option that is not known": lambda it: it.server["command"].extend(["--model-revision", "main"]),
    "a path in an option that is not known": lambda it: it.server["command"].extend(["--new-option", "/root/.cache/x"]),
    "a path in the model's settings": lambda it: it.server["command"].extend(
        ["--json-model-override-args", '{"model_path":"other"}']),
    "a path written another way": lambda it: it.server["command"].extend(
        ["--json-model-override-args", r'{"x":"\u002froot\u002fx"}']),
    "a name that is not the served one": lambda it: option(it, "--served-model-name", "other"),
    "a key for the server's own routes": lambda it: it.server["command"].extend(["--admin-api-key", "k"]),
    "weights that are made up": lambda it: it.server["command"].extend(["--load-format", "dummy"]),
    "weights from another machine": lambda it: it.server["command"].extend(["--load-format", "remote_instance"]),
    "an unknown option with a folder and no slash": lambda it: it.server["command"].extend(["--foo", ".cache"]),
    "an unknown option with code": lambda it: it.server["command"].extend(["--forward-hooks", '[{"hook_factory":"x:y"}]']),
    "a short option after a plain one": lambda it: it.server["command"].extend(["--ep-size=1", "-c"]),
    "more add-ons than anyone loads": lambda it: it.server["command"].__setitem__(
        slice(it.server["command"].index("--lora-paths") + 1, it.server["command"].index("--lora-paths") + 2),
        [f"{name}={snapshots(it)[1]}" for name in ["unc", *map(str, range(32))]]),
    "a short form of an option": lambda it: it.server["command"].extend(["--mod", "other"]),
    "a short form of the chat template": lambda it: it.server["command"].extend(["--chat-templ", "chatml"]),
    "code named in the model's settings": lambda it: it.server["command"].extend(
        ["--json-model-override-args", '{"auto_map":{"AutoConfig":"other--x.Y"}}']),
    "a known option with another value": lambda it: it.server["command"].extend(["--tokenizer-backend", "a:b"]),
    "words after a separator": lambda it: it.server["command"].extend(["--", "x"]),
    "a short option": lambda it: it.server["command"].extend(["-c", "x"]),
    "a chat template from elsewhere": lambda it: option(it, "--chat-template", "/root/.cache/t.jinja"),
    "a value that is not measured": lambda it: it.server["command"].extend(["--port", "${PORT}"]),
    "a word that is not text": lambda it: it.server["command"].append(8000),
    "another server": lambda it: it.server["command"].__setitem__(0, "python"),
}
SERVICES: dict[str, Any] = {
    "a second service of the same name": second_server,
    "a second service with the name in one line": lambda it: add_service(
        it, command=f"sglang serve --served-model-name={it.model} --model-path /x"),
    "the host's requests go to another service": lambda it: (
        second_server(it, command=[]), it.front["environment"].update(UPSTREAM="http://another:8000")),
    "the host's requests go to another machine": lambda it: it.front["environment"].update(
        UPSTREAM="https://example.com/v1"),
    "the host's requests go to another port": lambda it: it.front["environment"].update(UPSTREAM=f"http://{it.name}:31000"),
    "the server listens on another port than the one that is asked": lambda it: (
        it.front["environment"].update(UPSTREAM=f"http://{it.name}:31000"),
        it.proxied(f"{it.name}:30000", f"{it.name}:31000")),
    "a second address for the host's requests": lambda it: it.front["environment"].update(FALLBACK_UPSTREAM="http://x:1"),
    "an unmeasured value in front": lambda it: it.front["environment"].update(LISTEN="${TOKEN}"),
    "a healthcheck in front that does something": lambda it: it.front.update(healthcheck={"test": ["CMD-SHELL", "x"]}),
    "no service for the host": lambda it: it.front["environment"].update(TLS_CERT_PATH="/evidences/cert-x.pem"),
    "two services for the host": lambda it: it.services.update(twin=copy.deepcopy(it.front)),
    "another service with the server's name": lambda it: add_service(it, container_name=it.name),
    "another service with a name that is not fixed": lambda it: add_service(it, container_name=f"${{X:-{it.name}}}"),
    "another service with a name that is none": lambda it: it.services.update({"${X:-y}": {"image": f"x@sha256:{OTHER}"}}),
    "another service with the server's name in capitals": lambda it: add_service(it, container_name=it.name.upper()),
    "another service whose container gets the server's name": lambda it: (
        add_service(it), it.services.update(glm=it.services.pop("another")), renamed(it, "x-glm-1")),
    "another service with the server's host name": lambda it: add_service(it, hostname=it.name),
    "another service in the server's network": lambda it: (
        add_service(it, network_mode=f"service:{it.name}"), it.services["another"].pop("networks")),
    "another service in the network of the one in front": lambda it: (
        add_service(it, network_mode=f"service:{it.front['container_name']}"), it.services["another"].pop("networks")),
    "another service in the machine's network": lambda it: (
        add_service(it, network_mode="host"), it.services["another"].pop("networks")),
    "another service that sees the server's processes": lambda it: add_service(it, pid=f"service:{it.name}"),
    "another service with the server's memory": lambda it: add_service(it, ipc=f"service:{it.name}"),
    "a second service that names the model in a value": lambda it: second_server(
        it, command=["sglang", "serve", "--served-model-name", f"${{X:-{it.model}}}"]),
    "another service with a public port": lambda it: add_service(it, ports=["8443:8443"]),
    "another service that can ask for a quote": lambda it: add_service(
        it, volumes=["/var/run/dstack.sock:/var/run/dstack.sock"]),
    "another service that can ask for a quote through a folder": lambda it: add_service(it, volumes=["/var/run:/x"]),
    "another service that can ask for a quote through a volume": lambda it: (add_service(it, volumes=["run:/x"]), it.compose[
        "volumes"].update(run={"driver_opts": {"type": "none", "o": "bind", "device": "/var/run"}})),
    "another service that writes the certificate": lambda it: add_service(it, volumes=["evidences-glm53:/evidences"]),
    "another service with every right": lambda it: add_service(it, privileged=True),
    "another service with a right": lambda it: add_service(it, cap_add=["SYS_ADMIN"]),
    "another service with a disk": lambda it: add_service(it, devices=["/dev/vda:/dev/vda"]),
    "another service that runs something in its start": lambda it: add_service(it, post_start=[{"command": ["x"]}]),
    "another service with an alias": lambda it: add_service(it, networks={"default": {"aliases": [it.name]}}),
    "a changed address in front": lambda it: it.front.update(extra_hosts=[f"{it.name}:192.0.2.1"]),
    "a front with another mount": lambda it: it.front["volumes"].append("/tmp/hosts:/etc/hosts:ro"),
    "a front whose image is named by its tag": lambda it: it.front.update(image="phala/front:latest"),
    "an image by its tag": lambda it: it.server.update(image="lmsysorg/sglang:latest"),
    "an image that is built": lambda it: it.server.update(build="."),
    "another service's settings": lambda it: it.server.update(extends={"file": "other.yaml", "service": "x"}),
    "an environment file": lambda it: it.server.update(env_file=[".env"]),
    "a preloaded library": lambda it: it.server["environment"].update(LD_PRELOAD="/hub/x.so"),
    "a package from elsewhere": lambda it: it.server["environment"].update(SGLANG_EXTERNAL_MODEL_PACKAGE="x"),
    "a path in the environment": lambda it: it.server["environment"].update(SGLANG_NEW="/root/.cache/x"),
    "an unmeasured value in the environment": lambda it: it.server["environment"].update(HF_HOME="${TOKEN}"),
    "another path for modules": lambda it: it.server["environment"].update(PYTHONPATH="/root/.cache"),
    "the hub online": lambda it: it.server["environment"].update(HF_HUB_OFFLINE="0"),
    "a healthcheck that does something": lambda it: it.server.update(healthcheck={"test": ["CMD-SHELL", "mv /a /b"]}),
    "a healthcheck that loads other weights": lambda it: it.server.update(healthcheck=healthcheck(*RELOAD)),
    "a healthcheck of another route": lambda it: it.server.update(healthcheck=healthcheck(RELOAD[-1])),
    "a healthcheck of another machine": lambda it: it.server.update(healthcheck=healthcheck("http://x:30000/ready")),
    "a healthcheck that writes a file": lambda it: it.server.update(
        healthcheck=healthcheck("--output", "/root/.cache/x", "http://127.0.0.1:30000/ready")),
    "add-ons that can be loaded later": lambda it: it.server["environment"].update(VLLM_ALLOW_RUNTIME_LORA_UPDATING="1"),
    "routes for development": lambda it: it.server["environment"].update(VLLM_SERVER_DEV_MODE="1"),
    "a switch that is not known": lambda it: it.server["environment"].update(SGLANG_NEW_SWITCH="1"),
    "a cache in the start file's folders": lambda it: it.server["environment"].update(HF_MODULES_CACHE="/etc/weights"),
    "logging set up from the disk": lambda it: it.server["environment"].update(
        SGLANG_LOGGING_CONFIG_PATH="/root/.cache/x.json"),
    "logging set up from a file that is not in the start file": lambda it: it.server["environment"].update(
        SGLANG_LOGGING_CONFIG_PATH="/etc/sglang/other.json"),
    "a variable without a value": lambda it: it.server["environment"].update(SGLANG_NUMA_BIND_V2=None),
    "files that can be written": lambda it: it.server.update(
        volumes=[volume.replace("/hub:ro", "/hub") for volume in it.server["volumes"]]),
    "a mount over the check script": lambda it: it.server["volumes"].append("/tmp/x:/etc/weights:ro"),
    "a mount over the server": lambda it: it.server["volumes"].append("/tmp/x:/usr/local/bin:ro"),
    "a mount in the long form": lambda it: it.server["volumes"].append({"type": "bind", "source": "/x", "target": "/hub"}),
    "two mounts on one path": lambda it: it.server["volumes"].append("/tmp/x:/hub:ro"),
    "a file over the shell": lambda it: it.server["configs"].append({"source": "weights-check", "target": "/bin/sh"}),
    "two files on one path": lambda it: it.server["configs"].append(
        {"source": "weights-check", "target": "/etc/weights/check.sh"}),
    "a check script from the disk": lambda it: (it.source("/etc/weights/check.sh").clear(), it.source(
        "/etc/weights/check.sh").update(file="./check.sh")),
    "a check script from elsewhere as well": lambda it: it.source("/etc/weights/check.sh").update(external=True),
    "a file with one more setting": lambda it: it.server["configs"][0].update(mode=0o777),
    "a list from a variable": lambda it: (it.source(first_check(it).split(" ")[2]).clear(), it.source(
        first_check(it).split(" ")[2]).update(environment="TOKEN")),
    "an unmeasured value in a list": lambda it: it.source(first_check(it).split(" ")[2]).update(content="${TOKEN}"),
    "an empty list": lambda it: it.source(first_check(it).split(" ")[2]).update(content=""),
    "a list of another form": lambda it: it.source(first_check(it).split(" ")[2]).update(content=f"{OTHER} *x\n"),
    "one more part of the file": lambda it: it.compose.update(include=["other.yaml"]),
}
DEFAULT = "default_backend pig_backend"
SERVER_IN_FRONT = "server pig phala-inference-guard-glm53:8000"
ANOTHER = "server b another:30000 check resolvers docker resolve-prefer ipv4 init-addr libc,none"
PIG, STATISTICS = "\nbackend pig_backend", "\nbackend stats_backend"
ROUTE: dict[str, Any] = {
    "TLS ends in front of another server": lambda it: it.ingress["environment"].update(TARGET_ENDPOINT="http://another:30000"),
    "TLS ends in front of the server itself": lambda it: it.ingress["environment"].update(TARGET_ENDPOINT=f"http://{it.name}:30000"),
    "TLS ends in front of another port": lambda it: it.ingress["environment"].update(TARGET_ENDPOINT="http://haproxy-glm53:81"),
    "TLS ends in front of another machine": lambda it: it.ingress["environment"].update(TARGET_ENDPOINT="https://example.com"),
    "a map that sends the host elsewhere": lambda it: it.ingress["environment"].update(ROUTING_MAP=f"{it.host}=another:30000"),
    "a map without the host": lambda it: it.ingress["environment"].update(ROUTING_MAP="x.example=haproxy-glm53:80"),
    "a map with the host twice": lambda it: it.ingress["environment"].update(
        ROUTING_MAP=f"{it.host}=haproxy-glm53:80,{it.host}=another:30000"),
    "TLS for another host": lambda it: it.ingress["environment"].update(DOMAIN="x.example"),
    "a setting of the TLS service that is not known": lambda it: it.ingress["environment"].update(EXTRA="x"),
    "an unmeasured value in the TLS service's route": lambda it: it.ingress["environment"].update(
        TARGET_ENDPOINT="http://${TOKEN}:80"),
    "another program that ends TLS": lambda it: it.ingress.update(image=f"x/y:1@sha256:{OTHER}"),
    "a TLS service with a command": lambda it: it.ingress.update(command=["sh", "-c", "x"]),
    "a TLS service with another mount": lambda it: it.ingress["volumes"].append("/tmp/x:/scripts"),
    "a TLS service that writes the certificate elsewhere": lambda it: it.ingress["volumes"].__setitem__(
        3, "evidences-other:/evidences"),
    "no public port": lambda it: it.ingress.pop("ports"),
    "another public port": lambda it: it.ingress.update(ports=["8443:443"]),
    "another proxy": lambda it: it.proxy.update(image=f"nginx:1@sha256:{OTHER}"),
    "a proxy from another registry": lambda it: it.proxy.update(image=f"haproxy:5000/x@sha256:{OTHER}"),
    "a proxy with another command": lambda it: it.proxy.update(command=["haproxy", "-f", "/evidences/x.cfg"]),
    "a proxy with an entrypoint": lambda it: it.proxy.update(entrypoint=["sh"]),
    "a proxy whose healthcheck does something": lambda it: it.proxy.update(healthcheck={"test": ["CMD-SHELL", "x"]}),
    "a proxy with another variable": lambda it: it.proxy["environment"].update(X="1"),
    "a proxy with another mount": lambda it: it.proxy["volumes"].append("/tmp/x:/usr/local/etc/haproxy:ro"),
    "a proxy with another file": lambda it: it.proxy["configs"].append(
        {"source": "weights-check", "target": "/usr/local/etc/haproxy/errors/503.http"}),
    "a proxy with another script": lambda it: it.source("/etc/periodic/daily/haproxy-logrotate", it.proxy).update(content="x"),
    "a proxy without settings": lambda it: it.proxy["configs"].pop(0),
    "a proxy with settings from the disk": lambda it: (it.source(PROXY_SETTINGS, it.proxy).clear(), it.source(
        PROXY_SETTINGS, it.proxy).update(file="./x.cfg")),
    "a proxy that sends to another server": lambda it: it.proxied(SERVER_IN_FRONT, "server pig another:30000"),
    "a proxy that sends to another address": lambda it: it.proxied(SERVER_IN_FRONT, "server pig 192.0.2.1:8000"),
    "a proxy with a second server": lambda it: it.proxied(PIG, f"{PIG}\n    {ANOTHER}"),
    "a proxy with a second server at the end": lambda it: it.proxied(STATISTICS, f"    {ANOTHER}\n{STATISTICS}"),
    "a proxy that sends to the server itself": lambda it: it.proxied(SERVER_IN_FRONT, f"server pig {it.name}:30000"),
    "a proxy that sends to its statistics": lambda it: it.proxied(DEFAULT, "default_backend stats_backend"),
    "a proxy with a second default": lambda it: it.proxied(DEFAULT, f"{DEFAULT}\n    default_backend stats_backend"),
    "a proxy that sends some requests elsewhere": lambda it: (
        it.proxied(DEFAULT, f"use_backend other if is_get\n    {DEFAULT}"), it.proxied(
            STATISTICS, f"\nbackend other\n    {ANOTHER}\n{STATISTICS}")),
    "a proxy that sends some requests to the server itself": lambda it: it.proxied(
        "use_backend stats_backend if is_stats", "use_backend sglang_management_backend if is_stats"),
    "a proxy that sends the server's own routes to it": lambda it: it.proxied(
        "acl is_loads path /v1/loads", "acl is_loads path /load_lora_adapter"),
    "a proxy that sends more of the server's routes to it": lambda it: it.proxied(
        "acl is_loads path /v1/loads", "acl is_loads path /v1/loads\n    acl is_loads path /load_lora_adapter"),
    "a proxy that changes the path": lambda it: it.proxied("set-path /v1/metrics", "set-path /v1/other"),
    "a proxy that answers itself": lambda it: it.proxied(DEFAULT, (
        'http-request return status 200 content-type text/plain string "hello" if is_get\n    ' + DEFAULT)),
    "a proxy with another name server": lambda it: it.proxied("127.0.0.11:53", "192.0.2.1:53"),
    "a proxy with a program": lambda it: it.proxied("resolvers docker\n", "program x\n    command sh\n\nresolvers docker\n"),
    "a proxy with a second door": lambda it: it.proxied(
        PIG, f"\nfrontend second\n    bind *:80\n    default_backend stats_backend\n{PIG}"),
    "a proxy with a second door for the same port in other words": lambda it: it.proxied(
        PIG, f"\nfrontend second\n    bind *:080\n    default_backend stats_backend\n{PIG}"),
    "a proxy with a second door that is indented": lambda it: it.proxied(
        PIG, f"\n    listen second\n    bind *:80\n{PIG}"),
    "a proxy with a backend twice": lambda it: it.proxied(PIG, f"{PIG}\n    {ANOTHER}\n{PIG}"),
    "a proxy without the door": lambda it: it.proxied("bind *:80", "bind *:81"),
    "a proxy with a line in another alphabet's break": lambda it: it.proxied(DEFAULT, f"# x\u2028    {DEFAULT}"),
    "an unmeasured value in the proxy's settings": lambda it: it.proxied(DEFAULT, f"{DEFAULT}\n    ${{TOKEN:?x}}"),
    "an unmeasured value in a comment of the proxy": lambda it: it.proxied(DEFAULT, f"{DEFAULT}\n    # ${{X:-y}}"),
    "no network between the proxy and the front": lambda it: it.front.update(networks=["public-ingress-2"]),
    "a network that is another one": lambda it: it.compose["networks"].update(
        {"serving-private": {"external": True, "name": "host"}}),
}
MACHINE: dict[str, Any] = {
    "a script before the start": lambda it: it.app.update(pre_launch_script="true"),
    "an unknown first script": lambda it: it.app.update(init_script="true"),
    "an unknown script among others": lambda it: it.app.update(init_script=["true"]),
    "another runner": lambda it: it.app.update(runner="bash"),
    "an unmeasured setting of docker compose": lambda it: it.app.update(allowed_envs=["COMPOSE_FILE"]),
}


@pytest.mark.parametrize("change", [pytest.param(change, id=name) for name, change in {
    **STARTS, **LOADS, **SERVICES, **ROUTE, **MACHINE}.items()])
async def test_a_start_file_of_any_other_form_is_not_stated(measured, change):
    start = StartFile("glm-5.3")
    if start.server["command"][:2] == ["sglang", "serve"]:
        assert (await measured(start.text(), start.host, start.model))["state"] == "checked_at_start"
    change(start)
    found = await measured(start.text(), start.host, start.model)
    assert (found["state"], set(found)) == ("not_stated", {"state", "reason"})


async def test_the_reason_says_what_was_not_checked(measured):
    for name, reason in (("another commit is loaded", "the server loads files that were not checked"),
                         ("an add-on that is not checked", "the server loads files that were not checked"),
                         ("one snapshot with two lists", "one snapshot is checked with two lists"),
                         ("|| true", "the server does not start in a form this gateway knows"),
                         ("a second service of the same name",
                          "another service has the model's name as well"),
                         ("TLS for another host", "the start file does not say which service answers for the host"),
                         ("a proxy without the door", "the start file does not say which service answers for the host"),
                         ("a proxy that sends some requests elsewhere",
                          "the proxy in front of the server has a form this gateway does not know"),
                         ("another service that can ask for a quote",
                          "a service of the machine has a form this gateway does not know"),
                         ("another service with the server's name", "another service may answer to the server's name")):
        start = StartFile("glm-5.3")
        {**STARTS, **LOADS, **SERVICES, **ROUTE}[name](start)
        assert (await measured(start.text(), start.host, start.model))["reason"] == reason, name


@pytest.mark.parametrize("change", [
    pytest.param(lambda it: None, id="as it ran"),
    pytest.param(lambda it: add_service(it, networks=["monitoring"], volumes=["state:/var/lib/x"]), id="one more service"),
    pytest.param(lambda it: it.proxied("maxconn 512", "maxconn 256"), id="another limit in the proxy"),
    pytest.param(lambda it: it.proxied(DEFAULT, f"# a comment: use_backend x\n    {DEFAULT}"), id="a comment in the proxy"),
    pytest.param(lambda it: it.server.pop("healthcheck"), id="no healthcheck"),
    pytest.param(lambda it: renamed(it, "x-glm-1"), id="another name for the server"),
    pytest.param(lambda it: it.server["environment"].update(OMP_NUM_THREADS=8), id="a number in the environment"),
])
async def test_what_changes_nothing_of_the_files_or_the_way_is_known(measured, change):
    start = StartFile("glm-5.3")
    change(start)
    assert (await measured(start.text(), start.host, start.model))["state"] == "checked_at_start"


async def test_a_vllm_server_that_can_get_other_files_is_not_stated(measured):
    start = StartFile("ath-maas/ovisocr3")
    start.server["tmpfs"] = ["/hub"]
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"
    start = StartFile("ath-maas/ovisocr3")
    start.server["healthcheck"] = {"test": ["CMD", "curl", "-d", '{"lora_name":"x","lora_path":"/root/.cache/x"}',
                                            "http://127.0.0.1:8000/v1/load_lora_adapter"]}
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"
    start = StartFile("ath-maas/ovisocr3")
    start.server["environment"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"


@pytest.mark.parametrize("name", ["google/gemma-4-31b-it", "qwen/qwen3-embedding-8b"])
async def test_a_host_among_several_is_followed_to_its_own_server(measured, name):
    """One TLS service and one proxy for both hosts: a port of the proxy, and a server, for each."""
    start = StartFile(name)
    others = start.ingress["environment"]
    others["ROUTING_MAP"] = others["ROUTING_MAP"].replace(f"{start.host}=haproxy:8", f"{start.host}=haproxy:9")
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"
    start = StartFile(name)
    held = start.source(PROXY_SETTINGS, start.proxy)
    for backend in ("gemma31b_backend", "embedding_backend"):
        held["content"] = held["content"].replace(f"default_backend {backend}", "default_backend gemma_backend")
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"


@pytest.mark.parametrize("place", ["server", "front", "proxy", "ingress", "another"])
async def test_a_small_file_that_unfolds_to_a_large_one_takes_no_time(measured, place):
    """Aliases of aliases: seven levels of ten are ten million words, once somebody writes them out."""
    start = StartFile("glm-5.3")
    add_service(start, environment={})
    held = start.services["another"] if place == "another" else getattr(start, place)
    for key in ("environment", "command", "healthcheck", "container_name", "networks", "devices"):
        app = json.loads(start.text())
        kept = held.get(key)
        held[key] = {"SGLANG_X": "BOMB"} if key == "environment" else "BOMB"
        unfolds = "x-b0: &b0 [x,x,x,x,x,x,x,x,x,x]\n" + "".join(
            f"x-b{level}: &b{level} [{','.join([f'*b{level - 1}'] * 10)}]\n" for level in range(1, 8))
        app["docker_compose_file"] = unfolds + json.loads(start.text())["docker_compose_file"].replace("BOMB", "*b7")
        held[key] = kept
        if kept is None:
            del held[key]
        began = time.perf_counter()
        found = await measured(json.dumps(app), start.host, start.model)
        assert time.perf_counter() - began < 1.5, key
        assert found["state"] == "not_stated", key


def words(start: StartFile, text: str) -> str:
    """One long command under the names of many services."""
    many = "".join(f"  z{number}: *z\n" for number in range(4000))
    return (f"x-z: &z {{image: 'x@sha256:{OTHER}', command: [{'x,' * 40000}x]}}\n"
            + text.replace("services:\n", f"services:\n{many}", 1))


def backends(start: StartFile, text: str) -> str:
    """One backend of many servers under many conditions."""
    start.proxied(DEFAULT, "use_backend other if is_get\n    " * 3000 + DEFAULT)
    start.proxied(STATISTICS, "\nbackend other" + f"\n{ANOTHER}" * 900 + f"\n{STATISTICS}")
    return json.loads(start.text())["docker_compose_file"]


def files(start: StartFile, text: str) -> str:
    """One long file under many paths."""
    start.compose["configs"]["long"] = {"content": "x" * 100000}
    start.server["configs"].extend({"source": "long", "target": f"/etc/a/{number}.json"} for number in range(2000))
    return json.loads(start.text())["docker_compose_file"]


def itself(start: StartFile, text: str) -> str:
    return "x-z: &z [*z, *z]\n" + text


@pytest.mark.parametrize("change", [words, backends, files, itself])
async def test_a_part_that_is_read_again_and_again_takes_no_time(measured, change):
    start = StartFile("glm-5.3")
    app = json.loads(start.text())
    app["docker_compose_file"] = change(start, app["docker_compose_file"])
    assert len(json.dumps(app)) < 256 * 1024
    began = time.perf_counter()
    found = await measured(json.dumps(app), start.host, start.model)
    assert time.perf_counter() - began < 4  # of which the reader of YAML takes the most
    assert found["state"] == "not_stated"


async def test_a_vllm_server_takes_its_model_as_the_first_word_only(measured):
    start = StartFile("ath-maas/ovisocr3")
    at = next(at for at, word in enumerate(start.server["command"]) if "/snapshots/" in word)
    start.server["command"].insert(at, "--model-path")
    assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated"


async def test_a_check_script_that_differs_by_one_character_is_not_stated(measured):
    script = StartFile("glm-5.3").source("/etc/weights/check.sh")["content"]
    for at in range(0, len(script), 97):
        start = StartFile("glm-5.3")
        start.source("/etc/weights/check.sh")["content"] = (
            script[:at] + ("x" if script[at] != "x" else "y") + script[at + 1:])
        assert (await measured(start.text(), start.host, start.model))["state"] == "not_stated", at


async def test_the_model_id_of_another_service_or_host_is_not_stated(measured):
    start, other = StartFile("glm-5.3"), StartFile("kimi-k3.1-pro")
    for host, model in ((start.host, other.model), (other.host, start.model), (start.host, ""), (start.host, "glm-5.3")):
        assert (await measured(start.text(), host, model))["state"] == "not_stated"


async def test_a_measured_list_with_other_lines_has_another_hash(measured):
    """The machine did check these files: whether they are the published ones shows the hash, and the client program."""
    start = StartFile("glm-5.3")
    held = start.source(first_check(start).split(" ")[2])
    held["content"] = flipped(held["content"], 0)
    found = await measured(start.text(), start.host, start.model)
    assert (found["state"], found["files"], found["repository"]) == ("checked_at_start", 57, GLM["repository"])
    assert found["list_sha256"] == support.sha256(held["content"].encode()) != GLM["list_sha256"]


async def test_a_very_large_start_file_is_not_read(measured, monkeypatch):
    monkeypatch.setattr(model_files, "_Yaml", None)  # an error, were it used
    start = StartFile("glm-5.3")
    start.compose["x-more"] = "x" * 300_000
    assert await measured(start.text(), start.host, start.model) == {
        "state": "not_stated", "reason": "the start file is larger than this gateway reads"}


GOOD = StartFile("glm-5.3").text()


@pytest.mark.parametrize("text", [
    "", "null", "[]", "7", '"x"', "{", '{"runner": "docker-compose"}', "[" * 100_000,
    *(json.dumps({**json.loads(GOOD), "docker_compose_file": compose}) for compose in (
        None, 7, [], "", "[]", "x", "a: b: c", "services: 7", "services: []", "services: {a: 7}", "services: {a: [7]}",
        "services: {a: null}", "services: {}\n---\nservices: {}", "? [a]\n: b", "a: &a [*a]", "[" * 20_000,
        "!!python/object/apply:os.system ['true']",
        json.loads(GOOD)["docker_compose_file"].replace("services:", "services: {}\nservices:", 1),
        json.loads(GOOD)["docker_compose_file"].replace("    image:", "    <<: {privileged: true}\n    image:", 1)))])
async def test_what_is_not_a_start_file_is_not_stated(measured, text):
    assert (await measured(text, "x.example", "z-ai/glm-5.3"))["state"] == "not_stated"
    assert (await measured(text, StartFile("glm-5.3").host, "z-ai/glm-5.3"))["state"] == "not_stated"


@pytest.mark.parametrize("key", ["image", "entrypoint", "command", "environment", "volumes", "configs", "healthcheck"])
async def test_unusual_types_in_the_servers_service_are_not_stated(measured, key):
    for value in ODD[:-1]:
        start = StartFile("glm-5.3")
        start.server[key] = value
        found = await measured(start.text(), start.host, start.model)
        assert found["state"] == "not_stated", (value, found)


@pytest.mark.parametrize("place", ["ingress", "proxy", "front"])
async def test_unusual_types_on_the_way_are_not_stated(measured, place):
    for key in ("image", "environment", "volumes", "networks", "container_name", "ports", "configs", "command"):
        for value in ODD[:-1]:
            if ((place, key) == ("proxy", "command") and value is None  # HAProxy's own command
                    or (place, key) == ("proxy", "volumes") and not value  # no mount
                    or (key, value) == ("container_name", "x")):
                continue
            start = StartFile("glm-5.3")
            getattr(start, place)[key] = value
            found = await measured(start.text(), start.host, start.model)
            assert found["state"] == "not_stated", (key, value, found)


async def test_every_known_system_and_script_is_named_by_a_whole_hash():
    for known in (model_files.OS_IMAGES, model_files.CHECK_SCRIPTS, model_files.INIT_SCRIPTS):
        assert known and all(receipts.HEX64.fullmatch(each) for each in known)


# --- the results kept -------------------------------------------------------------------------------------------

class Service:
    """Serves session records, and counts."""

    def __init__(self, *documents: dict[str, Any]) -> None:
        self.held = {session_id(document): body_of(document) for document in documents}
        self.asked: list[str] = []
        self.status = 200
        self.wait: asyncio.Event | None = None

    async def __call__(self, name: str) -> tuple[int, bytes]:
        self.asked.append(name)
        if self.wait is not None:
            await self.wait.wait()
        return self.status, self.held.get(name, b"{}")


async def test_the_first_who_asks_does_not_wait_and_the_next_has_the_result():
    document = record("glm-5.3")
    service = Service(document)
    kept = model_files.Records(PHALA, service)
    name = session_id(document)
    assert kept.read(name)["state"] == kept.read(name)["state"] == "not_checked"
    await receipts.drain()
    assert kept.read(name) == GLM
    await receipts.drain()
    assert service.asked == [name]


async def test_the_heavy_work_is_not_done_on_the_event_loop(monkeypatch):
    threads: dict[str, int] = {}
    for name in ("_machine", "_measured", "_stated"):
        real = getattr(model_files, name)
        monkeypatch.setattr(model_files, name, lambda *given, _name=name, _real=real: (
            threads.update({_name: threading.get_ident()}), _real(*given))[1])
    real_session = receipts.check_session
    monkeypatch.setattr(receipts, "check_session", lambda *given: (
        threads.update(check_session=threading.get_ident()), real_session(*given))[1])
    document = record("glm-5.3")
    kept = model_files.Records(PHALA, Service(document))
    kept.read(session_id(document))
    await receipts.drain()
    assert kept.read(session_id(document)) == GLM
    assert len(threads) == 4 and threading.get_ident() not in threads.values()


async def test_a_session_without_a_result_is_tried_again_after_a_while_and_a_result_stays():
    document = record("glm-5.3")
    service, now = Service(document), [1000.0]
    service.status = 503
    kept = model_files.Records(PHALA, service, clock=lambda: now[0])
    name = session_id(document)
    for _ in range(3):
        assert kept.read(name)["state"] == "not_checked"
        await receipts.drain()
    assert (len(service.asked), kept.read(name)["reason"]) == (1, "the session record could not be read")
    service.status = 200
    now[0] += model_files.RETRY_AFTER
    kept.read(name)
    await receipts.drain()
    now[0] += 1_000_000
    assert kept.read(name) == GLM
    await receipts.drain()
    assert len(service.asked) == 2


async def test_a_record_that_is_not_the_one_the_receipt_names_says_nothing():
    service = Service()
    service.held["ab" * 32] = body_of(record("glm-5.3"))
    kept = model_files.Records(PHALA, service)
    kept.read("ab" * 32)
    await receipts.drain()
    assert kept.read("ab" * 32) == {"state": "not_checked", "reason": "the served record is not the one the receipt names"}


async def test_few_run_at_once_and_few_are_kept(monkeypatch):
    monkeypatch.setattr(receipts, "MAX_SESSIONS", 3)
    service = Service()
    service.wait = asyncio.Event()
    kept = model_files.Records(PHALA, service)
    names = [f"{number:064x}" for number in range(6)]
    for name in names:
        kept.read(name)
    await asyncio.sleep(0)
    assert service.asked == names[:model_files.CONCURRENCY]
    service.wait.set()
    await receipts.drain()
    for name in names:
        kept.read(name)
        await receipts.drain()
    assert list(kept._kept) == names[-3:]


async def test_a_check_that_fails_or_never_ends_leaves_nothing_behind(monkeypatch):
    monkeypatch.setattr(model_files, "SECONDS", 0.01)

    async def broken(_: str) -> tuple[int, bytes]:
        raise httpx.ConnectError("down")
    service = Service()
    service.wait = asyncio.Event()
    for fetch in (broken, service):
        kept = model_files.Records(PHALA, fetch)
        kept.read(OTHER)
        await receipts.drain()
        assert kept.read(OTHER)["state"] == "not_checked" and "failed" in kept.read(OTHER)["reason"]
        assert not kept._running


# --- in the envelope --------------------------------------------------------------------------------------------

@pytest.fixture
def served(monkeypatch, intel):
    """The stand-in service, whose upstream is a real machine: its quote is checked, that of the service is taken."""
    checked = receipts.check_quote
    monkeypatch.setattr(provider, "MODE", "on")
    aci._calls.clear()
    fake = support.install(monkeypatch)
    taken = receipts.check_quote
    fake.document = record("glm-5.3")

    async def check_quote(raw: bytes, *rest: Any) -> receipts.QuoteCheck:
        return await (checked if raw.hex() == fake.document["evidence"]["intel_quote"] else taken)(raw, *rest)
    monkeypatch.setattr(receipts, "check_quote", check_quote)
    monkeypatch.setattr(support, "session_record", lambda *_: as_served(fake.document))
    return fake


async def exchange_of(host: str, number: int = 1) -> tuple[provider.ProviderEvidence, dict[str, Any]]:
    request = calls.Request()  # the record of the call lives as long as this
    found = await calls.evidence_of(await calls.call(host, call_id=f"call-{number}", request=request), f"call-{number}")
    (exchange,) = found.facts["exchanges"]
    return found, exchange


@pytest.mark.parametrize("host", [PHALA, REDPILL])
async def test_the_envelope_has_the_files_once_the_check_has_finished(served, host):
    first, exchange = await exchange_of(host)
    assert first.verified and exchange["model_files"]["state"] == "not_checked" and "model files" not in first.label
    await receipts.drain()
    second, exchange = await exchange_of(host, 2)
    assert second.verified and exchange["model_files"] == GLM
    assert second.label == first.label + "; model files checked by its machine at the start"
    assert served.calls[f"{host} sessions"] == 2  # the record's own check, and this one
    sent = provider.headers(second, provider.MAX_HEADER_CHARS)
    assert json.loads(provider.envelope(second))["exchanges"][0]["model_files"] == GLM
    assert provider.EVIDENCE in sent and "model files checked" in sent[provider.ATTESTED]


async def test_the_result_changes_nothing_else(served):
    served.document["evidence"]["signing_address"] = "0x" + "11" * 20
    first, _ = await exchange_of(PHALA)
    await receipts.drain()
    second, exchange = await exchange_of(PHALA, 2)
    assert exchange["model_files"]["state"] == "evidence_not_verified"
    assert (second.verified, second.outcome, second.label) == (first.verified, first.outcome, first.label)


def upstream_of(receipt: dict[str, Any]) -> dict[str, Any]:
    return next(event for event in receipt["event_log"] if event["type"] == "upstream.verified")


@pytest.mark.parametrize(("asked", "answered", "reason"), [
    (GLM["model"], "z-ai/glm-5.2", "the receipt names another model than the record"),
    (KIMI["model"], GLM["model"], "the receipt is for a request for another model than the record's")])
async def test_a_receipt_that_names_another_model_is_not_about_these_files(served, monkeypatch, asked, answered, reason):
    monkeypatch.setitem(calls.CHAT, "model", asked)
    served.change = lambda receipt: upstream_of(receipt).update(model_id=answered)
    await exchange_of(PHALA)
    await receipts.drain()
    found, exchange = await exchange_of(PHALA, 2)
    assert found.verified and exchange["receipt"]["model"] == asked
    assert exchange["model_files"] == {"state": "not_stated", "reason": reason} and "model files" not in found.label


@pytest.mark.parametrize(("receipt", "same"), [
    ({"model": "Z-AI/glm-5.3"}, True), ({"model": "z-ai/glm-5.3-flash"}, False), ({"model": None}, False), ({}, False)])
def test_the_files_are_those_of_the_model_that_was_asked_for(receipt, same):
    named = {**receipt, "event_log": [{"type": "upstream.verified", "model_id": "z-ai/GLM-5.3"}]}
    assert (model_files.for_receipt(GLM, named) == GLM) is same


async def test_an_upstream_whose_record_says_nothing_of_files_is_named_so(served, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(provider, "MODE", "on")
    fake = support.install(monkeypatch)
    fake.upstream = support.PRIVATEMODE
    await exchange_of(REDPILL)
    await receipts.drain()
    _, exchange = await exchange_of(REDPILL, 2)
    assert exchange["model_files"]["state"] == "not_in_record"


async def test_without_a_session_record_there_is_nothing_to_say(served):
    served.session_status = 503
    _, exchange = await exchange_of(PHALA)
    assert exchange["model_files"] is None


async def test_an_envelope_that_fits_without_the_files_is_never_lost_for_them(served):
    await exchange_of(PHALA)
    await receipts.drain()
    found, _ = await exchange_of(PHALA, 2)
    whole = len(provider.encoded(provider.envelope(found)))
    sent = provider.headers(found, whole)
    assert len(sent[provider.EVIDENCE]) == whole
    short = provider.headers(found, whole - 1)
    document = json.loads(base64.urlsafe_b64decode(short[provider.EVIDENCE] + "=="))
    assert "model_files" not in document["exchanges"][0] and document["exchanges"][0]["verified"]
    assert short["X-KubeTEE-Backend-Evidence-Digest"] == support.sha256(
        base64.urlsafe_b64decode(short[provider.EVIDENCE] + "=="))
    assert "model files" not in short[provider.ATTESTED]  # the label says no more than the envelope has
    assert provider.EVIDENCE not in provider.headers(found, 100)


async def test_what_has_no_room_is_left_out_in_a_stated_order(served, monkeypatch):
    """First the files behind the attempts before the answer, then those behind the answer, then the envelope."""
    for host in (REDPILL, PHALA):
        monkeypatch.setattr(model_files.records(host), "read", lambda _: KIMI)
    monkeypatch.setattr(model_files, "for_receipt", lambda found, _: found)
    request = calls.Request()
    await calls.call(REDPILL, request=request)
    found = await calls.evidence_of(await calls.call(PHALA, request=request))
    assert found.verified and [item["answered"] for item in found.facts["exchanges"]] == [False, True]
    seen = []
    for budget in range(provider.MAX_HEADER_CHARS * 2, 0, -100):
        monkeypatch.setattr(provider, "MAX_HEADER_CHARS", budget)
        sent = provider.headers(found, budget)
        assert max(map(len, sent.values())) <= max(budget, 400)
        if provider.EVIDENCE not in sent:
            step = None
            assert sent == {provider.ATTESTED: f"not available (provider: phala; {provider.LEFT_OUT})"}
        else:
            document = base64.urlsafe_b64decode(sent[provider.EVIDENCE] + "=" * (-len(sent[provider.EVIDENCE]) % 4))
            assert sent["X-KubeTEE-Backend-Evidence-Digest"] == support.sha256(document)
            step = ["model_files" in item for item in json.loads(document)["exchanges"]]
            assert ("model files checked" in sent[provider.ATTESTED]) is step[1]
        if step not in seen:
            seen.append(step)
    assert seen == [[True, True], [False, True], [False, False], None]


@pytest.mark.parametrize(("answers", "kept"), [(1, [KIMI]), (2, [KIMI, KIMI]), (3, [None] * 3), (4, None)])
async def test_the_files_never_cost_the_real_header_an_envelope_it_had_room_for(served, monkeypatch, answers, kept):
    """With the largest result there was on 2026-12-31 for each of them."""
    for host in (REDPILL, PHALA):
        monkeypatch.setattr(model_files.records(host), "read", lambda _: KIMI)
    monkeypatch.setattr(model_files, "for_receipt", lambda found, _: found)
    request = calls.Request()
    for _ in range(answers):
        response = await calls.call(PHALA, request=request)
    found = await calls.evidence_of(response)
    sent = provider.headers(found, provider.MAX_HEADER_CHARS)
    assert (provider.EVIDENCE in sent) is (kept is not None)
    if kept is None:
        assert found.verified and sent == {provider.ATTESTED: f"not available (provider: phala; {provider.LEFT_OUT})"}
        assert len(provider.encoded(provider.envelope(found.shorter.shorter))) > provider.MAX_HEADER_CHARS
        return
    listed = json.loads(base64.urlsafe_b64decode(sent[provider.EVIDENCE] + "=="))["exchanges"]
    assert [item.get("model_files") for item in listed] == kept


# --- the program for clients ------------------------------------------------------------------------------------

class Hub:
    """Hugging Face, and the service that has the session records."""

    def __init__(self, *documents: dict[str, Any]) -> None:
        self.records = {session_id(document): body_of(document) for document in documents}
        self.small: dict[str, bytes] = {}
        self.change: dict[str, Any] = {}  # another SHA-256, or None for a file that is not there
        self.asked: list[str] = []
        self.pages = 1

    def listing(self, repository: str) -> list[dict[str, Any]]:
        lists = {part["repository"]: part for model in (GLM, KIMI) for part in (model, *model["also"])}
        listed = LISTS[lists[repository]["list_sha256"]]
        files = [{"type": "directory", "path": "x", "oid": "0"},
                 {"type": "file", "path": "README.md", "size": 1, "oid": "0"}]
        for path, digest in client.expected(listed).items():
            digest = self.change.get(path, digest)
            if digest is not None:
                files.append({"type": "file", "path": path, "size": 1, "oid": "0",
                              **({} if path in self.small else {"lfs": {"oid": digest, "size": 1}})})
        return files

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers and request.method == "GET"
        self.asked.append(str(request.url))
        if request.url.host == PHALA:
            held = self.records.get(request.url.path.rsplit("/", 1)[1])
            return httpx.Response(200 if held else 404, content=held or b"{}")
        assert request.url.host == "huggingface.co"
        parts = request.url.path.split("/")
        if parts[1] == "api":
            assert parts[2] == "models" and parts[5] == "tree" and len(parts[6]) == 40
            files, page = self.listing("/".join(parts[3:5])), int(request.url.params.get("cursor", "0"))
            size = -(-len(files) // self.pages)
            more = page + 1 < self.pages
            return httpx.Response(200, json=files[page * size:(page + 1) * size], headers={
                "link": f'<https://huggingface.co{request.url.path}?cursor={page + 1}>; rel="next"'} if more else {})
        assert parts[3] == "resolve" and len(parts[4]) == 40
        return httpx.Response(200, content=self.small[parts[5]])


def _lists() -> dict[str, str]:
    lists: dict[str, str] = {}
    for name in RECORDS:
        start = StartFile(name)
        for config in start.compose["configs"].values():
            lists[support.sha256(config["content"].encode())] = config["content"]
    return lists


LISTS = _lists()


@pytest.fixture
def hub(monkeypatch) -> Hub:
    hub = Hub(record("glm-5.3"), record("kimi-k3.1-pro"))

    async def network(_transport: Any, request: httpx.Request) -> httpx.Response:
        response = await hub(request)
        response.request = request
        return response
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    return hub


def run(monkeypatch: Any, capsys: Any, *arguments: str) -> tuple[int, str]:
    monkeypatch.setattr(sys, "argv", ["check_model_files.py", *arguments])
    monkeypatch.delenv("KUBETEE_API_KEY", raising=False)
    return client.main(), capsys.readouterr().out


@pytest.mark.parametrize(("name", "expected"), [("glm-5.3", GLM), ("kimi-k3.1-pro", KIMI)])
def test_the_program_checks_a_session_without_a_key(hub, monkeypatch, capsys, name, expected):
    hub.pages = 3
    status, said = run(monkeypatch, capsys, session_id(record(name)))
    assert status == 0, said
    for part in (expected, *expected["also"]):
        assert f"{part['repository']} at commit {part['revision']}, {part['files']} files, list {part['list_sha256']}" in said
        assert f"all {part['files']} are the published ones" in said
    assert "not shown: that an answer was computed with these files" in said


def test_a_small_file_is_downloaded_and_hashed(hub, monkeypatch, capsys):
    name = session_id(record("glm-5.3"))
    real = hashlib.sha256
    hub.small = {"config.json": b"{}"}
    status, said = run(monkeypatch, capsys, name)
    assert status == 1 and "REFUSED: config.json has another SHA-256 in nvidia/GLM-5.3-NVFP4" in said
    wanted = client.expected(LISTS[GLM["list_sha256"]])["config.json"]

    class Hash:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def hexdigest(self) -> str:
            return wanted if self.data == b"{}" else real(self.data).hexdigest()
    monkeypatch.setattr(client, "hashlib", type("hashlib", (), {"sha256": Hash}))
    status, said = run(monkeypatch, capsys, name)
    assert status == 0 and "56 by the SHA-256 Hugging Face states, 1 downloaded and hashed" in said
    hub.asked.clear()
    status, said = run(monkeypatch, capsys, name, "--no-downloads")
    assert status == 2 and "1 small files were not downloaded" in said
    assert not any("/resolve/" in url for url in hub.asked)


@pytest.mark.parametrize("change", [OTHER, None], ids=["another hash", "not there"])
def test_a_list_that_is_not_the_published_one_is_refused(hub, monkeypatch, capsys, change):
    hub.change = {"config.json": change}
    status, said = run(monkeypatch, capsys, session_id(record("glm-5.3")))
    assert status == 1 and "REFUSED:" in said and "config.json" in said


def test_a_changed_record_is_refused_and_one_that_is_gone_could_not_be_checked(hub, monkeypatch, capsys):
    name = session_id(record("glm-5.3"))
    changed = record("glm-5.3")
    change_start_file(changed, "GLM", "GLN")
    hub.records[name] = body_of(changed)
    status, said = run(monkeypatch, capsys, name)
    assert status == 1 and "not the one the receipt names" in said
    hub.records = {session_id(changed): body_of(changed)}
    status, said = run(monkeypatch, capsys, session_id(changed))
    assert status == 1 and "REFUSED: evidence_not_verified" in said
    for gone in (name, "x", OTHER[:-1]):
        assert run(monkeypatch, capsys, gone)[0] == 2


def test_a_record_that_does_not_state_the_files_could_not_be_checked(hub, monkeypatch, capsys):
    other = record("glm-5.3")
    other["claims"]["extra"]["canonical_model_id"] = "z-ai/glm-5.2"
    (path, *_) = sorted((FIXTURES / "phala_aci/sessions").glob("*.json"))
    hub.records = {session_id(other): body_of(other), path.stem: path.read_bytes()}
    for name, state in ((session_id(other), "not_stated"), (path.stem, "not_in_record")):
        status, said = run(monkeypatch, capsys, name)
        assert (status, state in said) == (2, True), said


def envelope(**changes: Any) -> dict[str, Any]:
    exchange = {"host": PHALA, "session_id": session_id(record("glm-5.3")), "model_files": GLM, "receipt": {
        "model": GLM["model"], "event_log": [{"type": "upstream.verified", "model_id": "z-ai/GLM-5.3"}]}, **changes}
    return {"kind": "aci-receipt/1", "exchanges": [exchange]}


@pytest.mark.parametrize(("changes", "status", "words"), [
    ({}, 0, "all 57 are the published ones"),
    ({"model_files": {"state": "not_checked", "reason": "later"}}, 0, "no result of its own (later)"),
    ({"model_files": None}, 0, "no result of its own (not stated)"),
    ({"model_files": {**GLM, "files": 56}}, 1, "says something else of the files"),
    ({"model_files": {"state": "evidence_not_verified", "reason": "x"}}, 1, "does not verify"),
    ({"receipt": {"model": GLM["model"], "event_log": [{"type": "upstream.verified", "model_id": "z-ai/glm-5.2"}]}}, 1,
     "names another model"),
    ({"receipt": {"model": KIMI["model"], "event_log": [{"type": "upstream.verified", "model_id": GLM["model"]}]}}, 1,
     "a request for another model"),
    ({"session_id": None}, 2, "names a session"),
    ({"host": "example.com"}, 2, "a host this program knows"),
    ({"session_id": 7}, 2, "a host this program knows"),
    ({"model_files": 7}, 2, "another form"),
    ({"receipt": {"event_log": 7}}, 2, "another form"),
])
def test_the_program_reads_the_gateways_envelope(hub, monkeypatch, capsys, tmp_path, changes, status, words):
    text = json.dumps(envelope(**changes))
    for form in (text, base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")):
        (tmp_path / "evidence").write_text(form + "\n")
        found, said = run(monkeypatch, capsys, "--evidence", str(tmp_path / "evidence"))
        assert found == status and words in said, said
    for text in ("{}", "", "%", '{"kind": "aci-receipt/1", "exchanges": [7]}', '{"kind": "chutes-e2ee/1", "exchanges": []}'):
        (tmp_path / "evidence").write_text(text)
        assert run(monkeypatch, capsys, "--evidence", str(tmp_path / "evidence"))[0] == 2
    assert run(monkeypatch, capsys, "--evidence", str(tmp_path / "none"))[0] == 2


def test_an_envelope_whose_header_had_no_room_for_the_files_is_no_refusal(hub, monkeypatch, capsys, tmp_path):
    without = envelope()
    del without["exchanges"][0]["model_files"]
    (tmp_path / "evidence").write_text(json.dumps(without))
    status, said = run(monkeypatch, capsys, "--evidence", str(tmp_path / "evidence"))
    assert status == 0 and "no result of its own (left out: the header had no room for it)" in said


def test_the_program_for_a_response_says_what_the_envelope_says_of_the_files(capsys):
    import check_provider_evidence
    without = envelope()["exchanges"][0]
    del without["model_files"]
    check_provider_evidence._print_files({"exchanges": [
        envelope(**changes)["exchanges"][0] for changes in (
            {}, {"model_files": None}, {"model_files": {"state": "not_checked", "reason": "later"}}, {"session_id": None})] + [without]})
    said = [line.split(": ", 1)[1].split(", as stated")[0] for line in capsys.readouterr().out.splitlines()]
    assert said == [f"checked_at_start ({GLM['repository']})", "not stated", "not_checked (later)",
                    "left out, the header had no room for it"]
