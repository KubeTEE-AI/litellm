# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Writes wire-vectors.json. Not a test and not run in CI: kept so the vectors can be made again.

Needs pqcrypto 0.4.0 (PQClean ML-KEM-768, the library Chutes' own client uses), kyber-py 1.2.0 and
cryptography 50.0.0. No Chutes code is run: the layout follows chutes-e2ee-transport src/chutes_e2ee/crypto.py
as read at commit 874061f0089b0024b0bd8e3baaeeebec215c1415. The KEM side of every vector is PQClean, so a test
that opens them with cryptography (OpenSSL) crosses two implementations. Keys are derived from fixed seeds so
the tests can rebuild them; kyber-py derives the expanded decapsulation key from a seed, which PQClean needs.

    python make_wire_vectors.py wire-vectors.json
"""
import base64
import gzip
import hashlib
import json
import os
import sys

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from kyber_py.ml_kem import ML_KEM_768
from pqcrypto.kem.ml_kem_768 import decrypt as pq_decaps
from pqcrypto.kem.ml_kem_768 import encrypt as pq_encaps


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def seed(label: str) -> bytes:
    return hashlib.sha256(f"{label} d".encode()).digest() + hashlib.sha256(f"{label} z".encode()).digest()


def keys(label: str) -> tuple[bytes, bytes, bytes]:
    value = seed(label)
    public = MLKEM768PrivateKey.from_seed_bytes(value).public_key().public_bytes_raw()
    ek, dk = ML_KEM_768.key_derive(value)
    assert ek == public and len(dk) == 2400, "seed-derived keys differ between cryptography and kyber-py"
    return value, public, dk


def derive(shared: bytes, ct: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=ct[:16], info=info).derive(shared)


def seal(public: bytes, info: bytes, plain: bytes) -> tuple[bytes, bytes, bytes]:
    ct, shared = pq_encaps(public)
    nonce = os.urandom(12)
    return ct, shared, ct + nonce + ChaCha20Poly1305(derive(shared, ct, info)).encrypt(nonce, plain, None)


instance_seed, instance_public, instance_dk = keys("kubetee chutes e2ee vector instance")
response_seed, response_public, response_dk = keys("kubetee chutes e2ee vector response")

# 1. A request blob to the seed-derived instance key, as a client on PQClean writes it.
payload = {"model": "vector/model-TEE", "messages": [{"role": "user", "content": "vector request"}],
           "temperature": 0.25, "stream": False}
sent = {**payload, "e2e_response_pk": b64(response_public)}
ct, shared, request_blob = seal(instance_public, b"e2e-req-v1", gzip.compress(json.dumps(sent).encode(), mtime=0))
assert pq_decaps(instance_dk, ct) == shared

# 2. A non-streamed answer to the seed-derived response key.
answer = json.dumps({"id": "chatcmpl-vector", "object": "chat.completion", "created": 1, "model": "vector/model-TEE",
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "vector answer"}}],
                     "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}).encode()
ct, shared, response_blob = seal(response_public, b"e2e-resp-v1", gzip.compress(answer, mtime=0))
assert pq_decaps(response_dk, ct) == shared

# 3. A stream to the same response key: e2e_init, then one sealed chunk per engine chunk.
engine = [
    'data: {"id":"s","object":"chat.completion.chunk","created":1,"model":"vector/model-TEE","choices":[{"index":0,"delta":{"role":"assistant","content":"vector"}}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n',
    'data: {"id":"s","object":"chat.completion.chunk","created":1,"model":"vector/model-TEE","choices":[{"index":0,"delta":{"content":" stream"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n',
    'data: {"id":"s","object":"chat.completion.chunk","created":1,"model":"vector/model-TEE","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n',
    "data: [DONE]",
    "\n\n",
]
init, shared = pq_encaps(response_public)
assert pq_decaps(response_dk, init) == shared
key = derive(shared, init, b"e2e-stream-v1")
chunks = []
for text in engine:
    nonce = os.urandom(12)
    chunks.append(b64(nonce + ChaCha20Poly1305(key).encrypt(nonce, text.encode(), None)))

with open(sys.argv[1], "w") as out:
    json.dump({
        "provenance": ("Synthetic wire vectors, generated 2026-12-17. Keys are ML-KEM-768 keys derived from the seeds "
                       "below (FIPS 203 d || z). Every blob was sealed with pqcrypto 0.4.0 (PQClean ML-KEM-768), the "
                       "library Chutes' own client uses, in the layout of chutes-e2ee-transport "
                       "src/chutes_e2ee/crypto.py at commit 874061f0089b0024b0bd8e3baaeeebec215c1415; HKDF-SHA256 and "
                       "ChaCha20-Poly1305 from cryptography 50.0.0. No Chutes code was run and no real key, request or "
                       "answer is in this file."),
        "instance_seed": instance_seed.hex(),
        "response_seed": response_seed.hex(),
        "request": {"blob": b64(request_blob), "payload": payload},
        "response": {"blob": b64(response_blob), "plain": answer.decode()},
        "stream": {"e2e_init": b64(init), "chunks": chunks, "plain": engine},
    }, out, indent=1)
