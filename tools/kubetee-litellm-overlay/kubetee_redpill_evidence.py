# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Whether the evidence RedPill's gateway serves with its TDX quote agrees with the quote and with itself.

``check`` takes the ``attestation`` object of ``GET /v1/aci/attestation`` and the registers of its quote, which
``kubetee_tdx_quote`` has verified. The gateway runs on dstack; the formulas are dstack's at tag ``mkosi-os-v0.6.7``
(commit cff41d01d247e0815e1bb81d591cd942e1150d78) and were run against RedPill's documents of 2026-12-17 and
2026-12-24. It checks that:

1. Event log: replaying it gives RTMR0 to RTMR3 of the quote, and each RTMR3 event's digest is that of its name and
   payload. What the next points read are RTMR3 events before ``system-ready``: after it, the application itself
   can add events.
2. Workload: SHA-256 of the served ``app_compose`` is the ``compose-hash`` event. The gateway's own statement of its
   commit and source (``source_provenance``) equals what that measured compose file pins.
3. OS image: the ``os-image-hash`` event is the SHA-256 of the served checksum file, which lists the served TDX
   measurement, from which MRTD, RTMR1 and RTMR2 of the quote follow. So the image hash describes the firmware,
   kernel, command line and initrd the hardware measured; it is not only the guest's word.
4. MRCONFIGID: it commits to the measured compose hash (format 1), or to the measured app id, compose hash, KMS and
   instance id (format 3).
5. Keys: the receipt key has a custody record, and the two signatures of every record (at least two different ones)
   lead, for the measured app id, to one KMS root key.

What it does NOT say: which workload this is. Nothing here is compared with a value RedPill published, so anyone
with a TDX machine can produce evidence that agrees with itself, for any code and any app id, under a KMS root of
their own. ``kubetee_redpill_release`` makes that comparison with what ``check`` returns. Also open, and stated as such:

- RTMR0 is only replayed: it depends on the machine's shape, which the image measurement does not cover.
- The custody signatures cover the KMS-derived key (``kms_public_key``). That the receipt key was derived from the
  same secret is the gateway's statement. The KMS root is recovered from the signatures, not compared with anything.
- The checks need no secret and no network; they prove nothing about code the measured compose fetches later.

``Contradiction`` means two parts of the evidence cannot both be true. ``Incomplete`` means a part is missing, has a
form this module does not know, or a library is absent: no statement about the evidence. A contradiction found
anywhere wins over a missing part.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import re
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

RUNTIME_EVENT_TYPE: Final = 0x08000001
READY_EVENT: Final = "system-ready"
MEASUREMENT_FILE: Final = "measurement.tdx.cbor"
MEASUREMENT_VERSION: Final = 4
MAX_EVENTS: Final = 4_096
MAX_KEYS: Final = 16  # each record costs two public key recoveries, a few milliseconds each
MAX_DEPTH: Final = 8
MAX_COMPOSE_CHARS: Final = 256 * 1024  # RedPill's was 20 KB on 2026-12-24
# RTMR1 after the kernel's own hash, and what OVMF appends to the command line it measures into RTMR2.
_BOOT_EVENTS: Final = (b"Calling EFI Application from Boot Option", bytes(4), b"Exit Boot Services Invocation",
                       b"Exit Boot Services Returned with Success")
_INITRD_SUFFIX: Final = " initrd=initrd"
_COMMIT: Final = re.compile(r"\bPRIVATE_AI_GATEWAY_REPO_COMMIT=([0-9a-f]{40})\b")
_SOURCE: Final = re.compile(r"\bPRIVATE_AI_GATEWAY_SOURCE_SHA256=([0-9a-f]{64})\b")
# Blanks of one line only: \s would also cross line ends, and then N blank lines cost N squared, with the GIL held.
_IMAGE: Final = re.compile(r"^[ \t]*image:[ \t]*[\"']?([^\s\"'#]+)", re.MULTILINE)


class Contradiction(Exception):
    """Two parts of the evidence cannot both be true. The text is fixed, never evidence content."""


class Incomplete(Exception):
    """The evidence could not be checked. The text is fixed, never evidence content."""


@dataclass(frozen=True)
class Workload:
    """What consistent evidence says is running. Public values; ``kubetee_redpill_release`` compares them."""

    app_id: str
    compose_hash: str
    os_image_hash: str
    kms_root: str
    commit: str
    kms_ca: str  # the KMS's CA public key, as the measured event log names it
    images: frozenset[str]  # every image the measured compose file names

    def describe(self) -> str:
        return (f"app {self.app_id}, compose {self.compose_hash}, commit {self.commit}, OS image "
                f"{self.os_image_hash}, KMS root {self.kms_root}")


def _sha384(data: bytes) -> bytes:
    return hashlib.sha384(data).digest()


def _extend(digests: list[bytes]) -> str:
    register = bytes(48)
    for digest in digests:
        register = _sha384(register + digest)
    return register.hex()


def _same(what: str, left: object, right: object) -> None:
    if left != right:
        raise Contradiction(what)


def _object(value: object) -> dict[str, Any]:
    """An object, or the JSON text of one: dstack nests JSON as text."""
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise TypeError("not an object")
    return parsed


# --- 1. event log -------------------------------------------------------------------------------------------------

def _runtime_digests(name: str, payload: bytes) -> tuple[bytes, bytes]:
    """The digest of a dstack runtime event in its two formats: plain bytes, and canonical JSON."""
    plain = struct.pack("<I", RUNTIME_EVENT_TYPE) + b":" + name.encode() + b":" + payload
    canonical = json.dumps({"name": name, "payload": payload.hex(), "type": RUNTIME_EVENT_TYPE},
                           ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return _sha384(plain), _sha384(canonical)


def _measured_events(evidence: Mapping[str, Any], registers: Mapping[str, str]) -> dict[str, bytes]:
    """The payloads of the RTMR3 events before ``system-ready``, once the whole log replays to the quote."""
    log = evidence["event_log"]
    log = json.loads(log) if isinstance(log, str) else log
    if not isinstance(log, list) or not 0 < len(log) <= MAX_EVENTS:
        raise Incomplete("event log is missing or too long")
    digests: dict[int, list[bytes]] = {0: [], 1: [], 2: [], 3: []}
    events: dict[str, bytes] = {}
    ready = False
    for entry in log:
        digest = bytes.fromhex(entry["digest"])
        digests[entry["imr"]].append(digest)
        if entry["imr"] != 3:
            continue
        name, payload = entry["event"], bytes.fromhex(entry["event_payload"])
        if entry["event_type"] != RUNTIME_EVENT_TYPE:
            raise Incomplete("RTMR3 holds an event of an unknown type")
        plain, canonical = _runtime_digests(name, payload)
        # The plain format joins name and payload with ":", so a name that holds one could be read two ways.
        if digest != canonical and (digest != plain or ":" in name):
            raise Contradiction("an RTMR3 event's digest is not that of its name and payload")
        if ready:
            continue
        if name in events:
            raise Contradiction("the measured event log states one event twice")
        ready = name == READY_EVENT
        events[name] = payload
    for index, extended in digests.items():
        _same(f"the event log does not replay to RTMR{index} of the quote", _extend(extended), registers[f"rtmr{index}"])
    if not ready:
        raise Incomplete("the event log has no system-ready event")
    return events


# --- 2. workload --------------------------------------------------------------------------------------------------

def _pinned(pattern: re.Pattern[str], compose: str) -> str:
    found = set(pattern.findall(compose))
    if len(found) != 1:
        raise Incomplete("the compose file does not pin one gateway commit and source")
    return found.pop()


def _compose(attestation: Mapping[str, Any], evidence: Mapping[str, Any], events: Mapping[str, bytes]) -> tuple[str, frozenset[str]]:
    """The commit the measured compose file pins, and the images it names."""
    text = evidence["app_compose"]
    if not isinstance(text, str):
        raise Incomplete("app_compose is not text")
    if len(text) > MAX_COMPOSE_CHARS:
        raise Incomplete("app_compose is larger than this gateway reads")
    _same("app_compose is not the measured compose file", hashlib.sha256(text.encode()).digest(), events["compose-hash"])
    file = _object(text)["docker_compose_file"]
    commit, source = _pinned(_COMMIT, file), _pinned(_SOURCE, file)
    stated = attestation["source_provenance"]
    _same("source_provenance names another commit than the measured compose file", stated["repo_commit"], commit)
    _same("source_provenance names another source than the measured compose file",
          stated["image_provenance"]["source_sha256"], source)
    return commit, frozenset(_IMAGE.findall(file))


# --- 3. OS image --------------------------------------------------------------------------------------------------

def _cbor(data: bytes, at: int = 0, depth: int = 0) -> tuple[Any, int]:
    """One CBOR item with the types dstack's measurement uses: integer, bytes, text, array, map, true, false, null."""
    if depth > MAX_DEPTH:
        raise ValueError("CBOR nested too deeply")
    major, low = data[at] >> 5, data[at] & 0x1F
    at += 1
    if major == 7:
        return {20: False, 21: True, 22: None}[low], at
    if low < 24:
        value = low
    elif low < 28:
        size = 1 << (low - 24)
        if at + size > len(data):
            raise ValueError("CBOR ends early")
        value, at = int.from_bytes(data[at:at + size], "big"), at + size
    else:
        raise ValueError("CBOR length form not supported")
    if major == 0:
        return value, at
    if value > len(data) - at:
        raise ValueError("CBOR ends early")
    if major in (2, 3):
        raw = data[at:at + value]
        return (raw if major == 2 else raw.decode()), at + value
    if major == 4:
        items = []
        for _ in range(value):
            item, at = _cbor(data, at, depth + 1)
            items.append(item)
        return items, at
    if major == 5:
        result: dict[Any, Any] = {}
        for _ in range(value):
            key, at = _cbor(data, at, depth + 1)
            if not isinstance(key, str) or key in result:
                raise ValueError("CBOR map key repeated or not text")
            result[key], at = _cbor(data, at, depth + 1)
        return result, at
    raise ValueError("CBOR type not supported")


def _os_image(evidence: Mapping[str, Any], events: Mapping[str, bytes], registers: Mapping[str, str]) -> str:
    config = _object(evidence["vm_config"])
    image_hash = events["os-image-hash"]
    _same("vm_config names another OS image than the measured one", config["os_image_hash"], image_hash.hex())
    if config.get("tdx_measurement") is None:
        raise Incomplete("the evidence carries no measurement of its OS image")
    material = _object(config["tdx_measurement"])
    checksums = base64.b64decode(material["checksum_file"], validate=True)
    measurement = base64.b64decode(material["measurement"], validate=True)
    _same("the checksum file is not that of the measured OS image", hashlib.sha256(checksums).digest(), image_hash)
    lines = [line.split() for line in checksums.decode().splitlines()]
    listed = [line[0] for line in lines if len(line) == 2 and line[1].lstrip("*") == MEASUREMENT_FILE]
    if len(listed) != 1:
        raise Incomplete("the checksum file does not list one TDX measurement")
    _same("the TDX measurement is not the one of the OS image", hashlib.sha256(measurement).hexdigest(), listed[0])
    document, end = _cbor(measurement)
    if end != len(measurement) or document["version"] != MEASUREMENT_VERSION:
        raise Incomplete("the TDX measurement has an unknown version")
    image, firmware = document["image"], document["tdvf"]["mrtd"]
    # The host adds the firmware's pages in one pass or two; the image lists the MRTD of both.
    if registers["mrtd"] not in (firmware["single_pass"].hex(), firmware["two_pass"].hex()):
        raise Contradiction("MRTD is not that of the OS image's firmware")
    kernel = [image["kernel_authenticode"], *map(_sha384, _BOOT_EVENTS)]
    _same("RTMR1 is not that of the OS image's kernel", _extend(kernel), registers["rtmr1"])
    line = _sha384((image["cmdline"] + _INITRD_SUFFIX + "\0").encode("utf-16-le"))
    _same("RTMR2 is not that of the OS image's command line and initrd", _extend([line, image["initrd_sha384"]]),
          registers["rtmr2"])
    return image_hash.hex()


# --- 4. MRCONFIGID ------------------------------------------------------------------------------------------------

def _config_id(events: Mapping[str, bytes], registers: Mapping[str, str]) -> None:
    provider = _object(events["key-provider"].decode())
    served = bytes.fromhex(registers["mrconfigid"])
    if served[0] == 1:
        _same("MRCONFIGID commits to another compose file", served, b"\x01" + events["compose-hash"] + bytes(15))
        return
    if served[0] != 3:
        raise Incomplete("MRCONFIGID has a format this gateway does not check")
    document: dict[str, Any] = {
        "version": 3, "app_id": events["app-id"].hex(), "compose_hash": events["compose-hash"].hex(),
        "key_provider": provider["name"], "key_provider_id": provider["id"], "instance_id": events["instance-id"].hex(),
    }
    # The document itself is not served. These members are optional in it, and their values are known.
    optional: list[tuple[str, Any]] = [("init_script_hashes", [])]
    if "gpu-policy-hash" in events:
        optional.append(("gpu_policy_hash", events["gpu-policy-hash"].hex()))
    if "app-epoch" in events:
        optional.append(("app_epoch", int.from_bytes(events["app-epoch"], "big")))
    for chosen in range(1 << len(optional)):
        members = document | {name: value for bit, (name, value) in enumerate(optional) if chosen >> bit & 1}
        text = json.dumps(members, separators=(",", ":"), sort_keys=True).encode()
        if served == b"\x03" + hashlib.sha256(b"dstack-mr-config-v3:\0" + text).digest() + bytes(15):
            return
    # Another member may be set (init script hashes are not in the event log), so this is no contradiction.
    raise Incomplete("MRCONFIGID commits to a document this gateway cannot rebuild")


# --- 5. key custody -----------------------------------------------------------------------------------------------

def _libraries() -> tuple[Any, Any, Any, tuple[type[Exception], ...]]:
    """Keccak-256 and secp256k1 recovery: pycryptodome and eth-keys, in the image with the Gamma SDK's pins."""
    from Crypto.Hash import keccak
    from eth_keys import KeyAPI
    from eth_keys.backends.native import NativeECCBackend
    from eth_keys.exceptions import BadSignature, ValidationError
    return keccak, KeyAPI, NativeECCBackend, (BadSignature, ValidationError)


def assert_library() -> None:
    """Raise unless the custody libraries are importable (enforce at gateway start)."""
    try:
        _libraries()
    except ImportError as error:
        raise RuntimeError(f"RedPill evidence check: {error.name} is not installed") from None


@functools.lru_cache(maxsize=64)  # the records stay the same for as long as the gateway's guest runs
def _recover(message: bytes, signature: bytes) -> bytes:
    """The compressed secp256k1 key that signed Keccak-256 of ``message``."""
    keccak, api, backend, invalid = _libraries()
    if len(signature) != 65:
        raise ValueError("signature is not 65 bytes")
    recovery = signature[64] - 27 if signature[64] >= 27 else signature[64]
    digest = keccak.new(digest_bits=256, data=message).digest()
    # The backend is named: eth-keys would otherwise take one from the environment.
    keys = api(backend)
    try:
        key = keys.ecdsa_recover(digest, keys.Signature(signature[:64] + bytes([recovery])))
    except invalid:
        raise Contradiction("a custody signature is not a valid one") from None
    return key.to_compressed_bytes()


def _compressed(key: bytes) -> bytes:
    if len(key) == 33 and key[0] in (2, 3):
        return key
    if len(key) == 65 and key[0] == 4:
        return bytes([2 + (key[64] & 1)]) + key[1:33]
    raise ValueError("not a secp256k1 public key")


def _custody(attestation: Mapping[str, Any], evidence: Mapping[str, Any],
             events: Mapping[str, bytes]) -> tuple[str, str]:
    """The KMS root key every custody record leads to, and the KMS's CA key the event log names."""
    provider = _object(events["key-provider"].decode())
    custody = evidence["key_custody"]
    if custody["provider"] != "dstack-kms":
        raise Incomplete("the keys are not held by a dstack KMS")
    _same("key custody names a KMS the measured event log does not", provider["name"], "kms")
    records = custody["keys"]
    if not isinstance(records, list) or not 0 < len(records) <= MAX_KEYS:
        raise Incomplete("key custody has no records or too many")
    held = {record["public_key"] for record in records if record["role"] == "receipt"}
    for key in attestation["workload_keyset"]["receipt_signing_keys"]:
        if key["public_key"] not in held:
            raise Contradiction("a receipt key of the keyset has no custody record")
    # Any well-formed signature recovers some key: only different records that lead to one root say anything.
    if len({(record["purpose"], record["kms_public_key"]) for record in records}) < 2:
        raise Incomplete("one custody record alone cannot be checked")
    roots = set()
    for record in records:
        derived = _compressed(bytes.fromhex(record["kms_public_key"]))
        if str(record["algo"]).startswith("secp256k1"):
            _same("a custody record's key is not the KMS-derived one", _compressed(bytes.fromhex(record["public_key"])), derived)
        by_app, by_root = (bytes.fromhex(signature) for signature in record["signature_chain"])
        try:
            app_key = _recover(f"{record['purpose']}:{derived.hex()}".encode(), by_app)
            roots.add(_recover(b"dstack-kms-issued:" + events["app-id"] + app_key, by_root))
        except ImportError:
            raise Incomplete("the key custody library is not installed") from None
    if len(roots) != 1:
        raise Contradiction("the custody records lead to different KMS root keys")
    return roots.pop().hex(), str(provider["id"])


# --- the whole ----------------------------------------------------------------------------------------------------

def check(attestation: Mapping[str, Any], registers: Mapping[str, str]) -> Workload:
    """What the evidence says is running, if it agrees with the verified quote's registers and with itself.

    Raises ``Contradiction`` or ``Incomplete``, nothing else.
    """
    missing: list[Incomplete] = []

    def run(what: str, step: Callable[[], Any]) -> Any:
        try:
            return step()
        except Contradiction:
            raise
        except Incomplete as reason:
            missing.append(reason)
        except Exception:  # noqa: BLE001 -- not a verdict: a member is absent or has another form, or a library failed
            missing.append(Incomplete(f"{what} is missing or malformed"))
        return None

    evidence = run("evidence", lambda: _object(attestation["evidence"]))
    events = None if evidence is None else run("event log", lambda: _measured_events(evidence, registers))
    if evidence is None or events is None:
        raise missing[0]
    compose = run("compose file", lambda: _compose(attestation, evidence, events))
    image = run("OS image measurement", lambda: _os_image(evidence, events, registers))
    run("MRCONFIGID", lambda: _config_id(events, registers))
    kms = run("key custody", lambda: _custody(attestation, evidence, events))
    if missing:
        raise missing[0]
    return Workload(app_id=events["app-id"].hex(), compose_hash=events["compose-hash"].hex(), os_image_hash=image,
                    kms_root=kms[0], commit=compose[0], kms_ca=kms[1], images=compose[1])
