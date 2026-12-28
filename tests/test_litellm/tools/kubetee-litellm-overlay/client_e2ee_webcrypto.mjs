// SPDX-License-Identifier: PolyForm-Shield-1.0.0
// Copyright (c) 2026 KubeTEE AI LTD
//
// A kubetee-e2ee/1 client on WebCrypto alone (crypto.subtle, fetch, TextEncoder): nothing is imported.
// It is what a browser would run. The tests start it under Node, give it one JSON document on stdin and
// read one JSON document from stdout:
//
//   {"mode":"vectors", "vector": {...}}            reproduce the published test vector byte for byte
//   {"mode":"chat", "base": "http://...", "root": "<base64url Ed25519 key>", "apiKey": "...",
//    "requests": [{"payload": {...}, "headers": {...}, "path": "/v1/..."}]}     path: chat completions unless given
//                                                  full round trips against a gateway, keys learned on the way
//
// HPKE base mode (RFC 9180) with DHKEM(X25519, HKDF-SHA256), HKDF-SHA256 and AES-256-GCM is written out
// below from X25519, HMAC-SHA256 and AES-GCM. The Ed25519 "root" stands in for the hardware report and
// its certificate chain, which the tests cannot produce; a real client verifies the SEV-SNP report there.

const subtle = globalThis.crypto.subtle;
const enc = new TextEncoder();
const dec = new TextDecoder();

const VERSION = "kubetee-e2ee/1";
const SUITE = "hpke-base-x25519-hkdf-sha256-aes-256-gcm";
const CONTENT_TYPE = "application/kubetee-e2ee+json";
const PATH = "/v1/chat/completions";
const SPKI_PREFIX = hex("302a300506032b656e032100");
const PKCS8_PREFIX = hex("302e020100300506032b656e04220420");

// --- bytes -------------------------------------------------------------------------------------------

function hex(text) {
  return Uint8Array.from(text.match(/../g) ?? [], (pair) => parseInt(pair, 16));
}
function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}
function concat(...parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}
function b64u(bytes) {
  let text = "";
  for (const b of bytes) text += String.fromCharCode(b);
  return btoa(text).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
}
function unb64u(text) {
  const padded = text.replaceAll("-", "+").replaceAll("_", "/") + "=".repeat((4 - (text.length % 4)) % 4);
  return Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
}
function unb64(text) {
  return Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
}
function equal(a, b) {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}
function i2osp(value, length) {
  const out = new Uint8Array(length);
  for (let i = length - 1; i >= 0; i--) {
    out[i] = value % 256;
    value = Math.floor(value / 256);
  }
  return out;
}
class Refusal extends Error {}

// --- HKDF (RFC 5869) and HPKE base mode (RFC 9180) from WebCrypto primitives -----------------------------

async function hmac(key, data) {
  const imported = await subtle.importKey("raw", key, { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return new Uint8Array(await subtle.sign("HMAC", imported, data));
}
async function extract(salt, ikm) {
  return hmac(salt.length ? salt : new Uint8Array(32), ikm);
}
async function expand(prk, info, length) {
  let out = new Uint8Array(0);
  let block = new Uint8Array(0);
  for (let counter = 1; out.length < length; counter++) {
    block = await hmac(prk, concat(block, info, Uint8Array.of(counter)));
    out = concat(out, block);
  }
  return out.slice(0, length);
}
// The format's own derivations use WebCrypto's HKDF directly.
async function hkdf(ikm, salt, info, length) {
  const key = await subtle.importKey("raw", ikm, "HKDF", false, ["deriveBits"]);
  return new Uint8Array(await subtle.deriveBits({ name: "HKDF", hash: "SHA-256", salt, info }, key, length * 8));
}

const KEM_SUITE = concat(enc.encode("KEM"), i2osp(0x0020, 2));
const HPKE_SUITE = concat(enc.encode("HPKE"), i2osp(0x0020, 2), i2osp(0x0001, 2), i2osp(0x0002, 2));
const labeledExtract = (salt, label, ikm, suite) => extract(salt, concat(enc.encode("HPKE-v1"), suite, enc.encode(label), ikm));
const labeledExpand = (prk, label, info, length, suite) =>
  expand(prk, concat(i2osp(length, 2), enc.encode("HPKE-v1"), suite, enc.encode(label), info), length);

// enc || ciphertext of `plaintext` to the X25519 key `recipient` (32 raw bytes). `ephemeral` fixes the
// sender's private key and is for the test vector only.
async function hpkeSeal(recipient, info, plaintext, ephemeral) {
  const recipientKey = await subtle.importKey("raw", recipient, { name: "X25519" }, true, []);
  let senderPrivate;
  let senderPublic;
  if (ephemeral) {
    senderPrivate = await subtle.importKey("pkcs8", concat(PKCS8_PREFIX, ephemeral), { name: "X25519" }, true, ["deriveBits"]);
    const jwk = await subtle.exportKey("jwk", senderPrivate);
    senderPublic = unb64u(jwk.x);
  } else {
    const pair = await subtle.generateKey({ name: "X25519" }, true, ["deriveBits"]);
    senderPrivate = pair.privateKey;
    senderPublic = new Uint8Array(await subtle.exportKey("raw", pair.publicKey));
  }
  const dh = new Uint8Array(await subtle.deriveBits({ name: "X25519", public: recipientKey }, senderPrivate, 256));
  const eaePrk = await labeledExtract(new Uint8Array(0), "eae_prk", dh, KEM_SUITE);
  const sharedSecret = await labeledExpand(eaePrk, "shared_secret", concat(senderPublic, recipient), 32, KEM_SUITE);
  const context = concat(
    Uint8Array.of(0),
    await labeledExtract(new Uint8Array(0), "psk_id_hash", new Uint8Array(0), HPKE_SUITE),
    await labeledExtract(new Uint8Array(0), "info_hash", info, HPKE_SUITE),
  );
  const secret = await labeledExtract(sharedSecret, "secret", new Uint8Array(0), HPKE_SUITE);
  const key = await labeledExpand(secret, "key", context, 32, HPKE_SUITE);
  const nonce = await labeledExpand(secret, "base_nonce", context, 12, HPKE_SUITE);
  return concat(senderPublic, await aesGcm("encrypt", key, nonce, new Uint8Array(0), plaintext));
}

async function aesGcm(direction, key, iv, additionalData, data) {
  const imported = await subtle.importKey("raw", key, "AES-GCM", false, [direction]);
  try {
    return new Uint8Array(await subtle[direction]({ name: "AES-GCM", iv, additionalData, tagLength: 128 }, imported, data));
  } catch {
    throw new Refusal("a record does not decrypt");
  }
}

// --- the wire format -------------------------------------------------------------------------------------

function pad(content, block = 256) {
  const out = new Uint8Array(content.length + 1 + ((block - ((content.length + 1) % block)) % block));
  out.set(content);
  out[content.length] = 0x80;
  return out;
}
function unpad(padded) {
  let end = padded.length;
  while (end > 0 && padded[end - 1] === 0) end--;
  if (end === 0 || padded[end - 1] !== 0x80) throw new Refusal("a decrypted record is not padded as the format says");
  return padded.slice(0, end - 1);
}
async function kidOf(publicKey) {
  return toHex(new Uint8Array(await subtle.digest("SHA-256", concat(SPKI_PREFIX, publicKey))));
}

// keys: Map(key id -> 32 raw bytes). Returns the request document and the content key that opens the answer.
async function sealRequest(plaintext, keys, ts, fixed = {}) {
  const contentKey = fixed.contentKey ?? globalThis.crypto.getRandomValues(new Uint8Array(32));
  const recipients = [];
  for (const [kid, publicKey] of keys) {
    const wrapped = await hpkeSeal(publicKey, enc.encode(`${VERSION} key ${kid}`), contentKey, fixed.ephemeral?.[kid]);
    recipients.push({ kid, wk: b64u(wrapped) });
  }
  const zeroSalt = new Uint8Array(32);
  const key = await hkdf(contentKey, zeroSalt, enc.encode(`${VERSION} request key`), 32);
  const iv = await hkdf(contentKey, zeroSalt, enc.encode(`${VERSION} request iv`), 12);
  const aad = enc.encode(`${VERSION}\nrequest\nPOST\n${fixed.path ?? PATH}\n${ts}`);
  const ct = await aesGcm("encrypt", key, iv, aad, pad(plaintext));
  return { document: JSON.stringify({ v: VERSION, ts, recipients, ct: b64u(ct) }), contentKey };
}

class RecordOpener {
  static async create(contentKey, salt) {
    const opener = new RecordOpener();
    opener.key = await hkdf(contentKey, salt, enc.encode(`${VERSION} response key`), 32);
    opener.iv = await hkdf(contentKey, salt, enc.encode(`${VERSION} response iv`), 12);
    opener.seq = 0;
    opener.finished = false;
    return opener;
  }
  async open(record, final) {
    if (this.finished) throw new Refusal("a record follows the final one");
    const nonce = this.iv.slice();
    const counter = i2osp(this.seq, 12);
    for (let i = 0; i < 12; i++) nonce[i] ^= counter[i];
    const aad = enc.encode(`${VERSION}\nresponse\n${this.seq}\n${final ? "final" : "more"}`);
    const content = unpad(await aesGcm("decrypt", this.key, nonce, aad, record));
    this.seq += 1;
    this.finished = final;
    return content;
  }
}

async function openJson(document, contentKey) {
  if (document.v !== VERSION) throw new Refusal("the response is not kubetee-e2ee/1");
  const opener = await RecordOpener.create(contentKey, unb64u(document.salt));
  const meta = JSON.parse(dec.decode(await opener.open(unb64u(document.meta), false)));
  const body = await opener.open(unb64u(document.data), true);
  // The key id beside the records is a hint anyone on the path can change; the one in the meta record is authenticated.
  if (typeof meta.kid !== "string") throw new Refusal("the response does not name the key that opened the request");
  return { meta, body, kid: meta.kid };
}

// Reads the event stream as it arrives; `onContent` gets each decrypted piece at once.
async function openStream(response, contentKey, onContent) {
  const reader = response.body.getReader();
  let buffered = "";
  let opener = null;
  let meta = null;
  let kid = null;
  let events = 0;
  const parts = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (value) buffered += dec.decode(value, { stream: true });
    let cut;
    while ((cut = buffered.indexOf("\n\n")) >= 0) {
      const block = buffered.slice(0, cut);
      buffered = buffered.slice(cut + 2);
      if (!block.startsWith("data: ")) continue;
      const event = JSON.parse(block.slice(6));
      events += 1;
      if (event.t === "start") {
        if (opener || event.v !== VERSION) throw new Refusal("an encrypted stream has one kubetee-e2ee/1 start event");
        opener = await RecordOpener.create(contentKey, unb64u(event.salt));
        meta = JSON.parse(dec.decode(await opener.open(unb64u(event.meta), false)));
        if (typeof meta.kid !== "string") throw new Refusal("the response does not name the key that opened the request");
        kid = meta.kid;
      } else if (opener && (event.t === "data" || event.t === "end")) {
        const piece = await opener.open(unb64u(event.d), event.t === "end");
        parts.push(piece);
        onContent?.(piece);
      } else {
        throw new Refusal("an encrypted stream holds start, data and end events only");
      }
    }
    if (done) break;
  }
  if (!opener?.finished) throw new Refusal("the stream ended without its end event: it was cut");
  return { meta, body: concat(...parts), kid, events };
}

// --- the check of an attestation envelope -------------------------------------------------------------------

function jcs(value) {
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return "[" + value.map(jcs).join(",") + "]";
  if (value && typeof value === "object") {
    return "{" + Object.keys(value).sort().map((key) => JSON.stringify(key) + ":" + jcs(value[key])).join(",") + "}";
  }
  throw new Refusal("a keyset holds objects, arrays and strings only");
}
const framed = (bytes) => concat(i2osp(bytes.length, 8), bytes);

// Returns {kid, publicKey} of the E2EE key the envelope attests for this nonce, or throws.
async function verifyEnvelope(envelope, nonce, root, domain) {
  const keyset = envelope?.keyset;
  const bindings = envelope?.bindings;
  const evidence = envelope?.evidence;
  if (!keyset || !bindings || !evidence) throw new Refusal("the envelope is not complete");
  const statement = JSON.parse(bindings.report_data_statement);
  if (envelope.nonce !== nonce || statement.nonce !== nonce) throw new Refusal("the envelope is not bound to this client's nonce");
  const digest = "sha256:" + toHex(new Uint8Array(await subtle.digest("SHA-256", enc.encode(jcs(keyset)))));
  if (bindings.keyset_digest !== digest || statement.keyset_digest !== digest) {
    throw new Refusal("the keyset is not the one the report commits");
  }
  const tlsKey = keyset.phase6_key_attestation?.[0]?.pkix_pubkey_b64url;
  if (!tlsKey || !statement.context.endsWith("/" + digest) || statement.pkix_pubkey_b64url !== tlsKey) {
    throw new Refusal("the binding statement does not match the keyset");
  }
  const preimage = concat(
    enc.encode("kubetee.attestation.v2/ReportDataForKeyWithContext"),
    framed(unb64u(tlsKey)),
    framed(hex(nonce)),
    framed(enc.encode(statement.context)),
  );
  const reportData = concat(new Uint8Array(await subtle.digest("SHA-384", preimage)), new Uint8Array(16));
  if (!equal(reportData, unb64(evidence.quote_report_data))) {
    throw new Refusal("the report data is not the binding of this nonce and keyset");
  }
  // Stand-in for the whole hardware check of a real client: the report's signature and certificate chain,
  // the launch measurement, the guest policy and the init data digest in HOST_DATA.
  const rootKey = await subtle.importKey("raw", root, { name: "Ed25519" }, false, ["verify"]);
  if (!(await subtle.verify("Ed25519", rootKey, unb64(evidence.test_root_signature), reportData))) {
    throw new Refusal("the report is not signed by the hardware root");
  }
  if (keyset.e2ee_keys?.length !== 1) throw new Refusal("the keyset lists no client E2EE key");
  const entry = keyset.e2ee_keys[0];
  if (entry.purpose !== VERSION || entry.suite !== SUITE || entry.key_type !== "x25519") {
    throw new Refusal("the E2EE key is for another format or suite");
  }
  if (entry.domain !== domain) throw new Refusal("the E2EE key is listed for another gateway name");
  const spki = unb64u(entry.pkix_pubkey_b64url);
  const publicKey = spki.slice(SPKI_PREFIX.length);
  if (spki.length !== 44 || !equal(spki.slice(0, SPKI_PREFIX.length), SPKI_PREFIX) || (await kidOf(publicKey)) !== entry.spki_sha256) {
    throw new Refusal("the E2EE key does not match its key id");
  }
  return { kid: entry.spki_sha256, publicKey };
}

// --- the client flow ------------------------------------------------------------------------------------------

class Client {
  constructor(base, root, apiKey, domain) {
    this.base = base;
    this.root = root;
    this.domain = domain;
    this.apiKey = apiKey;
    this.keys = new Map();
  }
  nonce() {
    return toHex(globalThis.crypto.getRandomValues(new Uint8Array(32)));
  }
  async learn(envelope, nonce) {
    const { kid, publicKey } = await verifyEnvelope(envelope, nonce, this.root, this.domain);
    this.keys.delete(kid);
    this.keys.set(kid, publicKey);
    while (this.keys.size > 8) this.keys.delete(this.keys.keys().next().value);
    return kid;
  }
  async fetchKey() {
    const nonce = this.nonce();
    const response = await fetch(`${this.base}/v1/attestation?nonce=${nonce}&e2ee=1`);
    return this.learn(await response.json(), nonce);
  }
  async chat(payload, headers = {}, path = PATH) {
    const learned = [];
    if (this.keys.size === 0) learned.push(await this.fetchKey());
    const plaintext = enc.encode(JSON.stringify(payload));
    for (let attempt = 1; attempt <= 6; attempt++) {
      const nonce = this.nonce();
      const { document, contentKey } = await sealRequest(plaintext, this.keys, String(Math.floor(Date.now() / 1000)), { path });
      const response = await fetch(this.base + path, {
        method: "POST",
        headers: { "content-type": CONTENT_TYPE, authorization: `Bearer ${this.apiKey}`, "x-kubetee-e2ee-nonce": nonce, ...headers },
        body: document,
      });
      if (response.headers.get("x-kubetee-e2ee-error") === "kubetee_e2ee_key_unknown") {
        learned.push(await this.learn((await response.json()).attestation, nonce));
        continue;
      }
      if (response.headers.get("x-kubetee-e2ee") !== VERSION) {
        throw new Refusal(`the answer is not encrypted: HTTP ${response.status} ${(await response.text()).slice(0, 200)}`);
      }
      const stream = (response.headers.get("content-type") ?? "").startsWith("text/event-stream");
      const pieces = [];
      const opened = stream
        ? await openStream(response, contentKey, (piece) => pieces.push(piece.length))
        : await openJson(await response.json(), contentKey);
      if (!this.keys.has(opened.kid)) throw new Refusal("the answer names a key this request was not encrypted to");
      const used = this.keys.get(opened.kid);
      this.keys.delete(opened.kid);
      this.keys.set(opened.kid, used);
      return {
        attempts: attempt,
        learned,
        httpStatus: response.status,
        status: opened.meta.status,
        contentType: opened.meta.content_type,
        sealedHeaders: opened.meta.headers,
        body: dec.decode(opened.body),
        kid: opened.kid,
        pieces: pieces.length,
        clearProofHeaders: [...response.headers.keys()].filter((name) => name.startsWith("x-kubetee-proof")),
        modelGroup: response.headers.get("x-litellm-model-group"),
      };
    }
    throw new Refusal("no pod accepted the request");
  }
}

// --- entry ------------------------------------------------------------------------------------------------------

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

async function vectors(vector) {
  const publicKey = unb64u(vector.pod_public_key);
  const kid = await kidOf(publicKey);
  const { document } = await sealRequest(enc.encode(vector.request_plaintext), new Map([[kid, publicKey]]), vector.ts, {
    contentKey: hex(vector.content_key),
    ephemeral: { [kid]: hex(vector.ephemeral_private_key) },
  });
  const opened = await openJson(vector.response_document, hex(vector.content_key));
  const stream = await openStream(new Response(vector.response_stream), hex(vector.stream_content_key));
  return {
    kid,
    request_document: document,
    response_status: opened.meta.status,
    response_headers: opened.meta.headers,
    response_body: dec.decode(opened.body),
    stream_body: dec.decode(stream.body),
  };
}

const input = await readStdin();
let output;
try {
  if (input.mode === "vectors") {
    output = await vectors(input.vector);
  } else {
    const client = new Client(input.base, unb64u(input.root), input.apiKey, input.domain);
    const results = [];
    for (const request of input.requests) {
      try {
        results.push(await client.chat(request.payload, request.headers, request.path));
      } catch (error) {
        if (!(error instanceof Refusal)) throw error;
        results.push({ refused: error.message });
      }
    }
    output = { results, keys: [...client.keys.keys()] };
  }
} catch (error) {
  output = { failed: `${error.name}: ${error.message}` };
}
process.stdout.write(JSON.stringify(output));
