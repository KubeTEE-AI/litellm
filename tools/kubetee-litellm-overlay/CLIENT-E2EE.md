# Client-to-gateway encryption (`kubetee-e2ee/1`)

Module: `kubetee_client_e2ee.py`. Setting: `KUBETEE_CLIENT_E2EE=on` (unset or
`off`: the feature is not installed and nothing below applies).

## What this is, and what it is not

A client that connects to the gateway itself needs none of this. Its TLS
connection ends inside the gateway's TEE, on a key that the attestation binds.

This format is for an application that stands between its users and the
gateway: a server of its own that holds the API key and relays requests. That
server can read everything it relays. With `kubetee-e2ee/1` the user's client
(a browser, for example) encrypts the request to a key that exists only
inside the gateway's TEE, and gets the answer encrypted back. The application in
the middle relays ciphertext and adds its API key.

**This is client-to-gateway encryption.** The gateway decrypts the request
inside its TEE and handles it exactly like a plain request: authentication (an
API key or a btauth/1 signature), budgets, the content filter on models that
are not hosted in a TEE, usage and cost, the proof headers. It then sends the
plaintext on to the model provider, over the same connection and with the same
protection as for any other request. It is not encryption to the model, and
nothing in this document says anything about what the model provider can read.

## Summary

| | |
|---|---|
| Routes | seven JSON `POST` routes, non-streaming and streaming (see Routes) |
| Opt-in | `Content-Type: application/kubetee-e2ee+json` on the request |
| Gateway key | one X25519 key per gateway instance, made inside the guest at container start, listed in that instance's attestation |
| Key wrap | HPKE (RFC 9180) base mode: DHKEM(X25519, HKDF-SHA256) `0x0020`, HKDF-SHA256 `0x0001`, AES-256-GCM `0x0002` |
| Content | AES-256-GCM, keys from HKDF-SHA256 over a fresh 32-byte content key per request |
| Suite name | `hpke-base-x25519-hkdf-sha256-aes-256-gcm` |
| Browser | WebCrypto alone: `X25519`, `HKDF`, `HMAC` (SHA-256), `AES-GCM`. No library. |

A request that does not carry the content type is passed on untouched, with the
feature on or off.

Notation: `||` is concatenation. `b64url` is base64url without padding
(RFC 4648 section 5); the gateway refuses padding and the standard alphabet.
`hex` is lower case. `HKDF(ikm, salt, info, L)` is HKDF-SHA256 extract then
expand (RFC 5869). Text constants are ASCII without a terminator.

## Routes

| Route | Streams | Which model answered, in the meta record | Signed proof (`X-KubeTEE-Proof`) |
|---|---|---|---|
| `POST /v1/chat/completions` | yes | group and row | over the answer; on a stream, over the request |
| `POST /v1/responses` | yes, named events | group and row | none for the route itself; where the answer carries a model provider's own evidence, over `input` and `model` of the request |
| `POST /v1/messages` | yes, named events | group and row | as chat completions |
| `POST /v1/embeddings` | no | group and row | as `/v1/responses` |
| `POST /v1/decisions` | no | group and row | over the answers to the questions |
| `POST /v1/systemone` | no | group and row | over the answers to the questions |
| `POST /v1/images/generations` | yes, named events | row only | none |

"Group and row" are `x-litellm-model-group` and `x-litellm-model-id`. The wire
format is the same on every route; only the path in the associated data
differs. The body is what the route takes in a plain call, and the answer, its
events and its error form (`/v1/messages` has Anthropic's) are the plain ones,
encrypted.

- **One name for each route: the one in the table.** The path is part of what
  the client encrypts. The gateway also serves most of them under other names
  (`/chat/completions`, `/responses`, `/openai/v1/responses`,
  `/openai/deployments/<model>/embeddings`, and so on), for plain requests
  only: an encrypted request there is answered
  `415 kubetee_e2ee_unsupported_route`. A client library whose base address
  has no `/v1` needs it for encrypted requests.
- **A document is for one route.** Sent to another route in the table, it does
  not open (`kubetee_e2ee_decrypt_failed`).

### What a client can check on each route

On every route, an answer that opens as described under Response came from the
gateway instance whose key the client verified, for exactly this request on
this route, unaltered and complete. That does not depend on the proof. Beyond
that:

- **Which model.** The client compares the model group in the meta record with
  the model it asked for. `/v1/images/generations` names no group, encrypted or
  plain: there the client has the row id only, which it can compare with the
  row id of earlier answers but not with a model name. An error may name
  neither.
- **The proof** adds a statement signed with the gateway's key that a client
  can keep and show to someone else, and that names the backend. Chat
  completions, Messages and the two decision routes have one over the answer,
  or over the request when the answer is a stream. (`X-KubeTEE-Proof: 1` puts
  a digest of the request in it as well; a nonce in that header takes its
  place.) Embeddings and Responses have one only where the answer carries a
  model provider's evidence, and it covers `input` and `model` of the request,
  not the answer. In every other case the
  meta record has `x-kubetee-proof-error` in place of a proof, and the client
  has the encryption alone to go by.
- **Nowhere** does the encryption say what the model provider did with the
  request.

### Responses: only answers that are not kept

A provider of the Responses API keeps each answer unless the request says
`"store": false`. `GET /v1/responses/<id>` then gives the kept answer, and
`GET /v1/responses/<id>/input_items` the request, **in clear**, to the API key
that made it. In the case this format is for, that key belongs to the
application in the middle, which also finds the id in the usage records of its
key. It could read everything it relayed.

An encrypted request to `/v1/responses` must therefore be a JSON object with
`"store": false`, and without `"background": true` (an answer made in the
background is one that is fetched later). It must not have the members
`extra_body`, `kwargs` or `additional_drop_params` either, whatever is in them:
the gateway applies them after the others, so they can undo `"store": false`.
They are not part of the Responses API. Any other request is answered with HTTP 400
and nothing is sent to a model. This is an ordinary **encrypted** answer, not a
refusal of the encryption layer: the client can trust it, and finds in it

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "store", "code": "kubetee_e2ee_store"}}
```

The gateway does not add the member itself: it never changes what the client
encrypted. An answer that is not kept cannot be continued with
`previous_response_id`; the client sends the earlier items again in `input`.
Reading, deleting and cancelling a response (`GET`, `DELETE`,
`POST .../cancel`) have no encrypted form.

### Messages

- The gateway may answer `/v1/messages` through a provider's Responses API,
  and the provider may then keep the answer, as for a plain request. The API
  key cannot read it back: the gateway refuses the id (403). A client that
  wants nothing kept adds `"store": false` to the body here too; the gateway
  passes it on where the provider's API has it.
- Anthropic's clients can send the API key in `x-api-key`, which works here.
  Some of their calls add `?beta=true` to the URL: an encrypted request has no
  query string, and the `anthropic-beta` header does the same. That header is
  in clear, so the application in the middle can see it, set it and remove it.

### Images

- Ask for `"response_format": "b64_json"` where the model takes it. An answer
  with a `url` is encrypted too, but the image behind the URL is fetched from
  elsewhere, outside this encryption.
- The cost of an image in the clear headers tells the application in the
  middle about how many were made, or in what size and quality, where the price
  depends on that.

### What is not covered, and what it would need

**Image edits and other uploads** (`/v1/images/edits`, audio transcription,
files). These routes take `multipart/form-data`: several parts, some of them
binary, each with a name, a file name and a type. This format carries one JSON
body, in a document that is held and opened whole. A later version would need an
encrypted form of a multipart body (at the least the inner content type, bound
into the ciphertext), and for large files a sequence of request records, as
answers have.

**Video** (`/v1/videos`). A video is made by one request, asked about with
several `GET` requests and downloaded, as a large file, with another. A `GET`
has no body, so it has nothing to carry the content key in, and the status and the finished file would go through the application in the
middle in clear. A later version would need an encrypted form for a request
without a body (the document in a `POST` that names the inner method and path,
for example), and a download in records that never holds the whole file. When
this was written the one public video model of the gateway also ran outside a
TEE, so the gain would have been small.

**MCP** (`/mcp` and the servers' own paths). MCP is a session and not a
request: the client opens it with one call, gets a session id in a header,
keeps a stream open on a `GET`, and the server can send requests of its own.
The tools it calls are other services, which get their arguments in clear. A
later version would need a content key that lasts for a session, with record
numbers in both directions and protection against replay inside it, an
encrypted form of the `GET` stream, and the session id among the authenticated
data.

**Other routes** (`/v1/completions`, `/v1/rerank`, `/v1/audio/speech`,
`/v1/messages/count_tokens`, `/v1/responses/compact`, the Responses
WebSocket). The JSON routes among them would fit the format; each needs its own
check of what it keeps, what its headers say and how it fails before it is
added.

## Gateway keys

The gateway runs several instances behind one name. They share no key, and
there is no key that an operator or a key broker gives them: **each instance
makes its own X25519 key inside its guest when its container starts**, keeps it
in guest memory (the start stops unless the key file is on a memory file
system), and loses it when the container stops. A client therefore
holds a small set of keys, one per instance it has verified.

A key is identified by its **key id**: the SHA-256, in hex, of the key's DER
`SubjectPublicKeyInfo` (44 bytes: the 12 bytes `302a300506032b656e032100`
followed by the 32-byte public key).

### Getting a key: the attestation

```
GET /v1/attestation?nonce=<64 hex characters>&e2ee=1
```

The nonce is 32 random bytes the client makes for this call. The answer is the
gateway's attestation envelope (`kubetee.attestation.v2`), from whichever
instance received the call, with one entry in `keyset.e2ee_keys`:

```json
{
  "domain": "<the gateway's name>",
  "key_type": "x25519",
  "pkix_pubkey_b64url": "<b64url of the 44-byte SubjectPublicKeyInfo>",
  "purpose": "kubetee-e2ee/1",
  "spki_sha256": "<the key id>",
  "suite": "hpke-base-x25519-hkdf-sha256-aes-256-gcm"
}
```

Without `e2ee=1` the envelope is byte for byte what it is today (`e2ee_keys` is
empty), and so is its keyset digest.

### What a client must check before it encrypts to a key

The key is trustworthy only through the hardware report. This is the
verification of the attestation envelope that every client of the gateway does
(`kubetee-attestation-verifier` and the published reference values), **all of
it**, followed by one more step for the key. In this order:

1. The envelope's `nonce` is the nonce the client sent. `bindings.report_data_statement`
   is a string that holds JSON: parse it; its `nonce` is the same nonce.
2. `"sha256:" || hex(SHA-256(JCS(keyset)))` over the **served** `keyset` object
   (RFC 8785; the keyset holds objects, arrays and strings only) equals
   `bindings.keyset_digest` and the statement's `keyset_digest`, and the
   statement's `context` ends with `"/" || keyset_digest`.
3. The expected report data is
   `SHA-384("kubetee.attestation.v2/ReportDataForKeyWithContext" || F(tls_spki) || F(nonce) || F(context)) || 16 zero bytes`,
   where `F(x)` is the length of `x` as 8 big-endian bytes followed by `x`,
   `tls_spki` is the b64url-decoded `keyset.phase6_key_attestation[0].pkix_pubkey_b64url`
   (which equals the statement's `pkix_pubkey_b64url`), `nonce` is the 32 raw
   nonce bytes and `context` is the statement's `context`. It must equal the
   REPORT_DATA field **inside the hardware report** (`evidence.snp`);
   `evidence.quote_report_data` (standard base64) is a copy for convenience and
   proves nothing by itself.
4. The hardware report verifies, with every check the gateway's attestation
   requires and none left out:
   - its signature and the vendor certificate chain up to the vendor root;
   - the launch measurement and the guest policy, against the published
     reference values;
   - **the init data**: the digest of the served configuration document
     (`evidence.vm_config.initdata_toml`), recomputed from the served bytes,
     equals the HOST_DATA field of the report, and it is the document published
     for the gateway release. The init data is what fixes the container image
     and its settings. Without this check, a guest with the same firmware and
     kernel that runs another program would pass, and that program could hold
     the key.
5. Only now read `keyset.e2ee_keys`: exactly one entry, with `purpose`
   `kubetee-e2ee/1`, `key_type` `x25519`, the suite above,
   `spki_sha256 == hex(SHA-256(SubjectPublicKeyInfo))`, and **`domain` equal to
   the name of the gateway the client means to reach**. A browser cannot see
   the TLS key of its connection, so the name in the attested entry is what
   tells it that the key belongs to that gateway and not to another deployment
   whose reports also verify.

Steps 2 and 3 are what tie the key to the report: the key is inside the keyset,
the keyset digest is inside the context, and the context is inside the report
data that the hardware signs together with the client's own nonce. A key that
arrives any other way (a list on a web page, a field the application in the
middle adds, an envelope whose report does not verify) must not be used.

### Several instances, and instances that are replaced

A request names the key ids it is encrypted to. The instance that receives it
may hold none of them: it is another instance than the one that gave the key,
or the instance that gave the key was replaced. It then answers
`409 kubetee_e2ee_key_unknown` and decrypts nothing.

So that the client can go on without a second call, every encrypted request
carries a new nonce:

```
X-KubeTEE-E2EE-Nonce: <64 hex characters>
```

and the 409 answer of the instance holds **its own** attestation envelope,
bound to that nonce, with its key in `keyset.e2ee_keys`:

```json
{
  "error": {"message": "...", "type": "kubetee_e2ee_error", "param": null, "code": "kubetee_e2ee_key_unknown"},
  "attestation": { "...": "the envelope, as from GET /v1/attestation?nonce=<nonce>&e2ee=1" }
}
```

**What a client must check on a 409 before it adds the key.** The same as for
a first attestation, all of it; nothing is skipped because a request is already
under way, and the 409 status, its headers and its `error` member prove
nothing:

1. The envelope's `nonce`, and the `nonce` in its binding statement, are the
   nonce the client sent in `X-KubeTEE-E2EE-Nonce` **with that request**. The
   client makes a new nonce for every request it sends and accepts an envelope
   for that one only, so an envelope recorded earlier cannot be shown again.
2. The keyset digest over the served `keyset`, and the report data that binds
   the TLS key, the nonce and the keyset digest (steps 2 and 3 above).
3. The hardware report: its signature and the vendor certificate chain, the
   launch measurement and the guest policy against the published signed
   reference values, and the init data against HOST_DATA (step 4 above).
4. The key entry in the keyset that this report binds: exactly one, with the
   purpose, key type and suite of this format, a key id that is the hash of
   the key, and the `domain` of the gateway the client means to reach (step 5
   above).

Only then does the client add the key to its set and send the request again,
with a new content key and a new nonce, wrapped to every key it holds. A 409
whose envelope fails any of these checks is not a reason to try again: the
client adds nothing, stops, and reports that the answer did not verify. It
never encrypts to a key that reached it any other way.

With three instances a client reaches all of them after at most two such
answers; after that a request costs one round trip wherever it lands. When
instances are replaced, the client learns each new key the same way on the
first request that reaches it.

**A client limits how many keys it accepts for one request.** The application
in the middle chooses which instance, and so which answer, the client sees. It
cannot forge an envelope, but while there are more instances than the client
holds keys for (or while instances are being replaced) it can show one genuine
409 after another, and a client that follows them without limit never has its
request run. A client therefore accepts at most a fixed number of new keys for
one request (5 is enough for a gateway of three instances that is being
replaced meanwhile; the clients in this repository's tests send one request at
most 6 times) and then fails the call. The limit is per request, and separate
from the size of the key set below.

Without the nonce header (or when the instance cannot make its attestation) the
answer carries `attestation_error` in place of `attestation`; the client then
calls `GET /v1/attestation` itself.

A client should keep at most 16 keys (the gateway refuses a request with more
recipients) and drop the ones it has not seen answer for longest. The key id of
the instance that answered is in the meta record of the response (see
Response). The `kid` beside the records and the `X-KubeTEE-E2EE-Key-Id` header
repeat it for the application in the middle; they are not authenticated, and a
client does not act on them.

Nothing here is authenticated by the API key: the 409 answer and the
attestation route are answered before authentication, like
`GET /v1/attestation` today.

## Request

```
POST /v1/chat/completions
Authorization: Bearer <API key>                (in clear; usually added by the application in the middle)
Content-Type: application/kubetee-e2ee+json
X-KubeTEE-E2EE-Nonce: <64 hex characters>      (recommended)

{"v":"kubetee-e2ee/1","ts":"<time>","recipients":[{"kid":"<key id>","wk":"<b64url>"}],"ct":"<b64url>"}
```

The body is a JSON object with exactly these four members:

| Member | Value |
|---|---|
| `v` | the string `kubetee-e2ee/1` |
| `ts` | the client's time, Unix seconds, as a decimal string without sign or leading zero |
| `recipients` | 1 to 16 objects with exactly `kid` (64 hex characters, no key id twice) and `wk` (b64url of 80 bytes) |
| `ct` | b64url of the encrypted request |

**How the document is written.** The document is ASCII and has no backslash:
none of its strings needs a JSON escape sequence, so a client writes each
string as it is (`"kubetee-e2ee/1"`, not `"kubetee-e2ee\/1"`). No member name
is there twice. White space between the tokens and the order of the members
are free, as in any JSON. Everything in the document but the characters of
`ct` is at most 16 KiB (16,384 bytes); the largest document without white
space, with sixteen recipients, is about 3 KiB without its `ct`.
`JSON.stringify` and the JSON writers of the common languages write such a
document as they are. A writer that escapes `/` by default (PHP's
`json_encode`) needs its option that leaves slashes alone. A document that is
written otherwise is refused (`kubetee_e2ee_malformed`), whatever a JSON
parser would make of it.

The reason: a document of up to 1 MB is read before the API key is checked, so
the gateway bounds what reading one can cost before it parses anything. It
finds the strings of the document by their quotes, takes the ciphertext out,
and gives a JSON parser the remaining kilobytes only. A document of megabytes
that is not the format is refused after one pass over its bytes.

**The document may be as large as any other request to the gateway** (1 MB is
1,048,576 bytes here). It is a third larger than the JSON in it, and the size of
the document is what counts:

| The request has | Largest document | JSON in it, about |
|---|---|---|
| a usable API key | 512 MB | 384 MB |
| the headers of a btauth/1 signature, and no API key | 64 MB | 48 MB |
| neither | 1 MB | 0.75 MB |

A gateway with little memory may take less; its refusal names the limit. A model
provider can have a smaller limit of its own, on the JSON.

A document over 1 MB, or one with a `Content-Encoding`, is read only after the
API key in the headers was found usable, or when the request carries the
headers of a btauth/1 signature, and when the gateway has memory for it. That
check is in front of the encryption layer, the same for plain and encrypted
requests, and so are its refusals. They are plain answers without
`X-KubeTEE-E2EE-Error`: 401 (no usable key), 408 `request_timeout` (the document
did not arrive within 60 seconds, 12 for a signed request without a key), 413
`request_too_large`, and 503 with `Retry-After` (`gateway_busy`,
`key_check_unavailable`). The document was not opened, so it is not remembered
and can be sent again. For the client they are like any answer that is not
encrypted: a failed call.

A client that sends large documents should hold the keys of all instances first
(see Several instances, and instances that are replaced): the 409 of an
instance that holds none of the keys comes after the whole document was read,
and the next attempt uploads it again.

Send the document as it is, without `Content-Encoding`. What happens with one:
the gateway's HTTP layer, in front of this layer, undoes the encodings it
knows (`gzip`, `zstd`) and removes the header, so the document is read as if
it had been sent uncompressed (a document sent uncompressed under such a
header is read as it is). The size limit then applies to the decoded
document, and that HTTP layer has limits of its own on decoded size and
compression ratio, which it answers with a plain 413. Any other encoding, or
more than one, reaches this layer and is refused (`kubetee_e2ee_malformed`).

**The URL has no query string.** On some of these routes a query can name the
model, so the gateway refuses an encrypted request that has one
(`kubetee_e2ee_malformed`): nothing outside the ciphertext changes what the
request asks for. The model is read from the encrypted body.

To build it, the client:

1. Makes the plaintext `P`: the request as JSON in UTF-8, exactly what it
   would send in a plain call of this route (`model`, `messages` or `input`,
   `stream`, tools, and so on).
2. Makes a content key `K`: 32 new random bytes. **A new `K` for every request
   document**, a second attempt included. `K` is never sent in clear and never
   reused, because the request key and nonce below depend on `K` alone.
3. For every gateway key it holds, with key id `kid` and public key `pk`:
   `wk = enc || ct`, where `(enc, ct) = HPKE.SealBase(pkR = pk, info = "kubetee-e2ee/1 key " || kid, aad = "", pt = K)`.
   `enc` is 32 bytes, `ct` is 48 bytes (`K` and the tag). Each recipient gets
   its own HPKE encapsulation.
4. Derives, with `Z` = 32 zero bytes:
   - `request_key = HKDF(K, Z, "kubetee-e2ee/1 request key", 32)`
   - `request_iv = HKDF(K, Z, "kubetee-e2ee/1 request iv", 12)`
5. Pads `P` (see Padding) and encrypts:
   `ct = AES-256-GCM(request_key, nonce = request_iv, aad = A, pad(P))`, tag
   appended, with
   `A = "kubetee-e2ee/1\nrequest\nPOST\n" || path || "\n" || ts`, where `path`
   is the path of the route as in the table under Routes, for example
   `/v1/chat/completions`.

The method, the path and the time are bound into the ciphertext: a request
cannot be moved to another route, and its time cannot be changed.

Members of `recipients` the receiving instance does not hold are ignored; it
unwraps the one with its own key id.

### What the gateway does with it

It decrypts, and hands the application behind it a plain request: body `P`,
`Content-Type: application/json`, the matching `Content-Length`, and every
other request header as sent, except `Accept-Encoding` and the
`X-KubeTEE-E2EE*` headers, which are removed. From there on nothing differs
from a plain call. (On `/v1/responses` it looks at `store` and `background`
first; see Routes.)

## Response

The gateway chooses 32 random bytes per response, `salt`, and derives:

- `response_key = HKDF(K, salt, "kubetee-e2ee/1 response key", 32)`
- `response_iv = HKDF(K, salt, "kubetee-e2ee/1 response iv", 12)`

The response is a sequence of **records**, numbered from 0. Record `i`:

```
record_i = AES-256-GCM(response_key,
                       nonce = response_iv XOR (i as 12 big-endian bytes),
                       aad   = "kubetee-e2ee/1\nresponse\n" || i || "\n" || ("final" | "more"),
                       pad(content_i))            tag appended
```

`i` in the associated data is decimal without leading zeros. Exactly one record
is `final`, and it is the last. Because `K` is new per request and `salt` is
new per response, no key and nonce pair is ever used twice, and a response
opens only with the `K` of its own request.

Record 0 is the **meta** record, never final. Its content is JSON:

```json
{"status": 200, "content_type": "application/json", "headers": {"x-kubetee-proof-mode": "request-bound", "x-litellm-model-group": "example-model", "x-litellm-model-id": "example-row"}, "kid": "<key id>"}
```

`status` is the HTTP status, `content_type` the content type of the decrypted
body, `headers` the response headers that are not sent in clear (see What stays
in clear; names in lower case) together with a copy of `x-litellm-model-group`
and `x-litellm-model-id` (where the plain answer has them), which are also sent
in clear, and `kid` the key id of
the instance that opened the request. The client takes these from the meta
record, not from the HTTP response, and refuses an answer whose `kid` is not
one of the keys it wrapped this request to.

The records after it carry the body. Their contents, concatenated in order, are
exactly the bytes the gateway would have sent as the body of a plain answer.

Every answer of the application behind the encryption layer is encrypted this
way, errors included (a wrong API key, a budget that is used up, a refused
model, an error of the model provider). Such an answer has the real HTTP
status, and its body is the usual error JSON, encrypted.

A request signed with btauth/1 is handled like a plain signed request here
too. The signature covers the bytes on the wire, which are the request
document. When the gateway refuses the caller's key or its balance, a btauth/1
caller gets `402 {"error": "insufficient_balance"}` as for a plain request:
the HTTP status is 402, and the encrypted body is that JSON. A refusal of
btauth/1 itself (a signature that does not verify) comes before decryption and
is sent in clear.

An answer that the gateway encrypted to the client (client-to-gateway
encryption, which says nothing about the path from the gateway to the model
provider) carries the response headers `X-KubeTEE-E2EE: kubetee-e2ee/1` and
`X-KubeTEE-E2EE-Key-Id: <key id>`. They are set on every encrypted answer,
whichever model answered and wherever that model is hosted.

### Not streaming

```
HTTP/1.1 200
Content-Type: application/kubetee-e2ee+json
X-KubeTEE-E2EE: kubetee-e2ee/1

{"v":"kubetee-e2ee/1","kid":"<key id>","salt":"<b64url>","meta":"<b64url record 0>","data":"<b64url record 1>"}
```

Record 1 holds the whole body and is final. There is no limit on its size: an
answer with images or many embeddings is several megabytes, and a third larger
encrypted than plain. The gateway sends a large document in pieces, which a
client that reads the body to its end does not notice.

### Streaming

When the decrypted answer is an event stream, the encrypted answer is one too
(`Content-Type: text/event-stream`). Each event is one `data:` line with a JSON
object, followed by an empty line:

```
data: {"t":"start","v":"kubetee-e2ee/1","kid":"<key id>","salt":"<b64url>","meta":"<b64url record 0>"}

data: {"t":"data","d":"<b64url record 1>"}

data: {"t":"data","d":"<b64url record 2>"}

data: {"t":"end","d":"<b64url final record>"}
```

The first event is `start`. Each `data` event is the next record. The `end`
event is the final record; its content is empty. The contents of the records
after the meta record, concatenated, are the bytes of the plain event stream of
the route, which the client then reads as it reads a plain stream: `data: {...}`
chunks and `data: [DONE]` on chat completions, named events (`event:` and
`data:` lines) on Responses, Messages and images. A record boundary is not an
event boundary of the inner stream: the client decrypts each record as it
arrives and feeds the bytes to its stream reader. A large inner event, such as
one with an image, comes in several records.

### What a client must check on a response

- Every record opens with the next number, starting at 0; an event or member it
  does not expect, a record that does not open, or anything after the final
  record means the answer was altered: discard all of it.
- A stream that ends without its `end` event was cut: the client must treat the
  answer as incomplete, whatever the inner stream said so far.
- **Which model answered** is `x-litellm-model-group` in the `headers` of the
  meta record (and `x-litellm-model-id` names the instance of it). A client
  that cares compares it with the model it asked for. The `model` member of
  the body is not that: it keeps the name the request used even when a
  setting of the API key sent that name to another model (see What stays in
  clear). The same two headers in clear are for the application in the middle
  and are not authenticated. `/v1/images/generations` has the row id only (see
  Routes).
- Anything that is not an encrypted answer that opens is **not authenticated**:
  a refusal of the encryption layer (below), or an error from in front of it (a
  load balancer, a size limit, an unexpected failure answered as a plain 500).
  Anyone on the path can also make one up. A client treats it as a failed call
  and shows nothing from it as the gateway's answer.
- **A client never sends the request again in plain** because of such an
  answer. An application in the middle that could trigger a plain retry by
  forging `unsupported_version` would have the prompt.

### Padding

Every plaintext (the request, and every record content) is padded before
encryption: the content, then one byte `0x80`, then zero bytes up to the next
multiple of the block. The gateway uses a block of 256 bytes. To unpad, remove
the trailing zero bytes and then the `0x80`; a plaintext without the `0x80` is
refused. A client may pad its request to any block size (256 or more is
recommended).

Padding hides the exact length. It does not hide the size to within a block,
the number of stream events, or their timing.

## What stays in clear, and why

| In clear | Why |
|---|---|
| Method and path | the route decides what the gateway does; both are bound into the ciphertext |
| `Authorization` | the application in the middle adds it; the gateway authenticates and bills on it. The API key it names has settings of its own, kept in the gateway and applied as for a plain call: the models the key may call, its budget, guardrails attached to the key or its team, and **model aliases of the key or its team, which send the model name in the request to another model**. Whoever manages that key decides them. The client sees which model group answered in the meta record |
| Other request headers | they are not part of the request document; a client must not put secrets in them. The application in the middle can set them, and some change how the gateway handles the call (tags that choose among the instances of the named model, retries, timeouts, a team or an agent id that a call is attributed to). None of them changes the model or the content. `anthropic-beta` on `/v1/messages` is passed on to models of Anthropic, where it turns features on |
| The four members of the request document (version, time, key ids, sizes) | needed to choose the key and to refuse old requests |
| HTTP status | the application in the middle needs it to relay and retry; the client reads the status in the meta record |
| Response headers for routing and billing: `x-litellm-call-id`, `x-litellm-model-group`, `x-litellm-model-id`, `x-litellm-version`, `x-litellm-response-cost*`, `x-litellm-key-*`, `x-litellm-attempted-*`, the three `x-litellm-*-duration-ms`, `x-ratelimit-*`, `retry-after` | the application in the middle bills its users and retries with them. This list is closed: a response header that is not on it is encrypted |
| Timing, the padded sizes, the number of stream events | not hidden by any encryption of this kind |

| Encrypted | |
|---|---|
| The whole request body | model name, messages, tools, parameters |
| The whole response body, or every byte of the event stream | error bodies included |
| Every other response header | in the meta record. That includes the `X-KubeTEE-Proof*` headers: their digests are hashes of the plaintext request and response without a secret, so someone who can guess a text could confirm the guess from them |

The model group and the cost are in clear response headers, so the application
in the middle learns which model a request used and, from the input and output
cost and the public prices, its token counts. Padding does not hide what the
cost shows. The application needs both to bill.

## The signed proof (`X-KubeTEE-Proof`)

A client asks for the proof as on a plain call, with the `X-KubeTEE-Proof`
request header. The gateway computes it after decryption, on the plaintext:
its request digest covers the request `P` and its response digest the
plaintext answer, **exactly as for a plain call**, and it is signed the same
way. Which routes have a proof, and over what, is in the table under Routes.
The proof headers come back inside the meta record (`headers`), and a
proof event of a stream is inside the encrypted stream. The proof says nothing
about the encrypted form.

## Refusals of the encryption layer

These are the answers of the encryption layer itself. They are **not**
encrypted and not authenticated: they are sent before a content key is known,
or when it cannot be trusted. Each is JSON
`{"error": {"message", "type": "kubetee_e2ee_error", "param": null, "code"}}`
with a fixed text, the header `X-KubeTEE-E2EE-Error: <code>`, and never any
text from the request. A client reads `code` and ignores members it does not
know. These answers leave the gateway as the encryption layer made them,
whatever their size.

| Status | Code | When |
|---|---|---|
| 400 | `kubetee_e2ee_malformed` | the body is not a document as specified, the URL has a query string, or the request has a `Content-Encoding` that the gateway's HTTP layer did not undo |
| 400 | `kubetee_e2ee_unsupported_version` | `v` is another version, in a document that is otherwise written as this one (a document with a second fault may be answered `kubetee_e2ee_malformed`) |
| 415 | `kubetee_e2ee_unsupported_route` | the content type on another route or method |
| 413 | `kubetee_e2ee_too_large` | what is in the document holds more separate values (messages, objects, list entries) than the instance has memory for in one request, or the document is over 512 MB. The check in front of this layer refuses one of that size first, with a plain 413 (see Request) |
| 400 | `kubetee_e2ee_stale` | `ts` is more than 300 s from the gateway's time; the answer has `server_time` (see Replay before using it) |
| 409 | `kubetee_e2ee_key_unknown` | the instance holds none of the keys named; the answer has `attestation` or `attestation_error` |
| 400 | `kubetee_e2ee_decrypt_failed` | the wrapped key or the ciphertext does not open (wrong key, altered document, wrong route or time) |
| 400 | `kubetee_e2ee_replay` | the same request document was already received by this instance |
| 503 | `kubetee_e2ee_busy` | the document is from 256 KiB to 1 MB and the instance already holds as much of those as it takes at a time (see Limits), or the instance could not start the thread that opens it, or it has no memory free for what the opened document holds; the answer has `Retry-After: 1`. The document was not handled and is not remembered: the client sends the same document again, or a new one |

## Replay

A request is accepted when its `ts` is within 300 seconds of the gateway's
time, and once: the instance remembers an identifier of each request it
accepted (`HKDF(K, Z, "kubetee-e2ee/1 request id", 16)`) until its window has
passed, and refuses the same document again with `kubetee_e2ee_replay`.

The limits, stated plainly:

- **Who can replay.** The request document is not bound to an API key. A
  replay is an ordinary call under the `Authorization` header it is sent with,
  so it takes two things: a captured request document and a valid API key. In
  the case this format is made for, the party that has both is the holder of
  the `Authorization` header: the application in the middle, which relayed the
  document and adds the key (or someone who took both from it). Without a
  valid key a replay runs nothing: it is answered with an encrypted 401.
- **How often, and who pays.** The record is per gateway process. Inside the
  window a document runs at most once on each process: once as the original
  request, and at most once more on every other process (and on a process that
  restarted meanwhile). Each replay that runs is billed, and counted against
  the limits and the budget, of **the API key that sent it**, like any other
  call of that key.
- **What a replay gives.** The replayer cannot read the answer: it is
  encrypted under the original `K`, which the replayer does not have. But a
  replay that runs is a real call. The model is asked again, and the gateway
  makes **another genuine, billed answer under the same content key**, with a
  new `salt`. The client, which holds `K`, can open the answer to the original
  request and the answer to each replay alike, and nothing in the encryption
  tells them apart: each is the gateway's answer to exactly that request. A
  party that can replay can therefore choose which of these answers the client
  receives (models do not answer the same way twice), and it costs the sending
  key one more call each time.
- A document is remembered whatever its outcome, a refused API key included. A
  client that sends again, for any reason, builds a new document with a new
  `K`.
- The record is bounded (100,000 requests per process). Anyone can seal a
  document, so under a flood of them the oldest entries are dropped early, and
  a dropped request could run once more within its window.
- More than 300 seconds after its `ts`, a captured document is refused
  everywhere.
- `server_time` in a `stale` answer is not authenticated. A client whose clock
  is wrong may use it to tell the user, but a client that takes its `ts` from
  it lets whoever sent that answer choose the window in which the new document
  is valid. A client that does so anyway accepts a correction of a few minutes
  at most.

## Limits

- Client-to-gateway only. See the top of this document.
- The application in the middle still sees: that a request was made, when, its
  padded size, the HTTP status, the model group, the cost, and the shape of a
  stream in time.
- The application in the middle holds the API key and can make its own
  requests, refuse to relay, delay, replay within the limits above, or cut a
  stream (which the client detects). It cannot read a request or an answer, and
  it cannot change the content of a request or of an answer without the client
  noticing. It can set request headers, and through the settings of the API
  key it adds it can decide which model a model name leads to; the client sees
  the model group that answered in the meta record (see What stays in clear).
- A document of up to 1 MB is parsed and decrypted before the API key is
  checked, because the key travels beside it and the 409 answer must work
  without one. For a larger one the gateway has checked before it was read that
  the key exists, is not blocked and has not expired, or that the headers of a
  signature are there; the full check of the key comes after the opening too.
  What the opening can cost is bounded before anything is parsed: by the size
  limit, by the number of strings a document can have, and by the 16 KiB limit
  on everything but the ciphertext (see Request). A document that is not the
  format is refused after one pass over its bytes, without a JSON parser
  reading it. A document that is the format and carries a wrapped key for
  the instance costs what decoding and decrypting its ciphertext costs, with
  or without a valid API key: about 3 milliseconds of one processor for each
  MiB. The gateway then parses the JSON that was in it, also before the key
  is checked, exactly as it parses a plain request. The rule on `store` for
  `/v1/responses` (see Routes) reads the result of that parse and adds none of
  its own. JSON made to be slow is what costs most here: 11 MiB of empty
  objects or lists with a wrong key took 0.2 to 0.5 seconds to refuse in a
  test, plain or encrypted.
- A document of 256 KiB or more is opened in a worker thread, one at a time
  per gateway process; the others wait with their bodies in memory. What may
  wait is bounded in bytes. Documents of up to 1 MB, which may come without a
  key, are 16 MiB together at most, the one in the thread included. The next one
  is answered `503 kubetee_e2ee_busy`; when its `Content-Length` says its size,
  before it is read. A larger document waits on the memory that was reserved
  for it before it was read, 22 bytes for each byte of the document, of which
  the opening takes at most 2.8. Once it is open, what is in it decides how much
  stays reserved until the request is answered, by the rules for a plain request.
  When that is more and there is no room for it, the document is refused.
- The thread does not run beside the rest of the process: it shares one
  interpreter with the code that serves every other request, and gives it way
  between steps of a few milliseconds at most (one step, the copy that takes the
  padding off, is about 20 milliseconds at 512 MB). While a large document is
  opened, other requests on that process are therefore delayed by some
  milliseconds at a time, as behind any thread that computes, and other
  documents of 256 KiB or more wait for it: 128 MB take about 0.4 seconds to
  open, 512 MB about 1.5. LiteLLM then parses the JSON in one step, as for a
  plain request. A document under 256 KiB, which is every request without large
  inline files or long lists of texts, is opened in place in well under a
  millisecond.
- An answer is encrypted on the event loop. At 16 MiB that is about 3
  milliseconds in one step for the cipher; the encoding, which costs more, is
  done in pieces of 768 KiB of about a millisecond each, with a turn for other
  requests between them. An answer that is not a stream is held whole in
  memory while it is encrypted and sent.
- The limit of 16 MiB is on documents that are being opened or wait for it.
  Bodies of up to 1 MB that are still arriving are not counted, here as for a
  plain request; larger ones have their memory reserved. A body is held in
  pieces of 64 KiB or more however small the pieces it arrives in. A document
  that is refused is released before its refusal is answered, so a 409 that
  waits for the instance's attestation holds no document.
- X25519 is not post-quantum: someone who records traffic today and later has a
  large quantum computer could open it. The format leaves room for it: an
  instance can list a second key with another `suite`, and a client wraps to
  the keys whose suite it knows.
- A gateway key lives as long as one container. There is no key that opens
  traffic of an earlier container.

## Test vector

The vector is for `/v1/chat/completions`. On another route only the path in the
request associated data differs.

`tests/test_litellm/tools/kubetee-litellm-overlay/fixtures/client_e2ee/vector.json`
holds the complete vector, a stream included; the tests rebuild it, open it
with the gateway code, and have a WebCrypto client under Node reproduce the
request document byte for byte. Values are hex unless said otherwise. The
random values of a real exchange (the HPKE ephemeral key, `K`, `salt`) are
fixed here.

```
gateway private key        1a2fc600d74f01fb0e4c76c5eb97562be79f8dc54d4cc99db86a19879eef8982
gateway public key (b64url) tE8-SQSkLAEvPEsiTjrZjP1Nrvj7gDl-_BeEjvlphCU
key id                     a6ead5df60ed8b379a02f19c6696d6ccbd6db0ca71b5f9570f19ee6ff658a233

time (ts)                  1766620800
request plaintext P        {"model":"example-model","messages":[{"role":"user","content":"Hello"}]}
content key K              8968b5ded485b8b297d787bf66eeb60cedd72679c3669a748cce2c53e956b256
HPKE ephemeral private key 3b8e1cc1aff305e53ea223f6bf3d4260d1fc492a381672ec3e3e3f5805b2233b
HPKE info                  kubetee-e2ee/1 key a6ead5df60ed8b379a02f19c6696d6ccbd6db0ca71b5f9570f19ee6ff658a233
wk (b64url)                gN3Fa9KjOBOPGfqYinYhSJ1kFHeJGElJAIEBcuFKz1AN9W6nDR2pS0iVMwnFdmwIgA2Z1TMpXORfvRN93y_Uai0JeeDgUHSWYL1pcFm2O7s

request_key                9eb43c117d4d95c301c717b58084e82c2855bd74162dd21393ba655bb479b43e
request_iv                 5816ace3767af160b3613540
request id                 ac6d6cd1ac353a867e6523c6bf1b5761
request associated data    "kubetee-e2ee/1\nrequest\nPOST\n/v1/chat/completions\n1766620800"
```

Request document (the exact body):

```
{"v":"kubetee-e2ee/1","ts":"1766620800","recipients":[{"kid":"a6ead5df60ed8b379a02f19c6696d6ccbd6db0ca71b5f9570f19ee6ff658a233","wk":"gN3Fa9KjOBOPGfqYinYhSJ1kFHeJGElJAIEBcuFKz1AN9W6nDR2pS0iVMwnFdmwIgA2Z1TMpXORfvRN93y_Uai0JeeDgUHSWYL1pcFm2O7s"}],"ct":"9IVC-waDZVQwjSBbpV75PXDMkYknKSPn7nCmkvf1LlyT78b8JMi4e49nxF1_9kBYd8hnSMOuFPOHo8Jj-zXwB6Z8219LRMRqUjsfPj1nwkSKb6XI9oUVJ9PgeLvkwaJOLPLDrRpEu3e3GhIXlEa5owZtlAa7FMPBK5jOIr0ojfdz9idnSM54-wU7VvPEQrMeegjd7kqdd9xP7z5mlFbTOptS0M4Br3YTdWVV7iu2CZNZgq2qxD2Eeowfawx8FExZQlls--T0t6FvTa9AM5YYJjuI8c2X6UTTN2s2mO5PwzNsI6UEwtu9c2U2efc4AmqvQHAynSF2P7LNFVSVGwnxOEiLe0Jw4w3Gra-5f6vMqNM"}
```

Response to it, with `salt` chosen by the gateway:

```
salt                       071167a0080b6d918d3d5ccc3722c55a0acf765bdf0c4bd4f978474dd4345c0a
response_key               73952508221a6df09ba63e861e0815ddd64d90a2355f59f5a76ea78635b1994e
response_iv                98d0ff93e378507bec35c8ce
status (meta)              200
headers (meta)             {"x-kubetee-proof-mode":"request-bound","x-litellm-model-group":"example-model","x-litellm-model-id":"example-row"}
body                       {"id":"chatcmpl-vector","object":"chat.completion","model":"example-model","choices":[{"index":0,"message":{"role":"assistant","content":"Hello!"},"finish_reason":"stop"}]}
```

Response document (the exact body):

```
{"v":"kubetee-e2ee/1","kid":"a6ead5df60ed8b379a02f19c6696d6ccbd6db0ca71b5f9570f19ee6ff658a233","salt":"BxFnoAgLbZGNPVzMNyLFWgrPdlvfDEvU-XhHTdQ0XAo","meta":"j2AwCqMts3pG4cTDEgAXn5-j9wuQK84psfKA0EqjLuFrvhOMOBDMzlQ8Bd0kVRLvjE3Ve53pDp3UOAj6jNW4XesT_qpz9ezCx5wk7rRrugz52m8qnQsXVpVE3dZtcUZfGQHqnFmvdTb0bj8zF2g9_1K8iaJcj-6-qsuAmeQJimScW4UF_Rn6Ah7s27QJEyBF39btcGoViJZ9Def91Ji290g3324wxkuPNwSTBkIY_gIdYrZIkWywcTulPq5pDPhNNwLgZPnRt7mftVky5GT64jWsgUrBEUY76oAlzhSFHO0-I54bkdTgMHy8pEPeJsaES03zkCTk0G5s8nvFJJrzLtES8-odPO9r1dIErfmkm40","data":"0w4AuvEisLTM4BpvVjPbDqr8aY7qyp8RkMD9WcN3goVv-Kh-RiFFQTR-WUSeC2XWj9V3eynaurF3bQnsLw7MvL-YWaIIed93UKkszMwvbRFDTxPwZxOw89bJ_QovZw0P4hQiMTvakK8rCLtOKIMYd0gM4BJt1cDdvqgtJLUIFZmTmAWswO0282-u1486aoSEtDOtB9dVxKYhmKw-JvUCy6dWlC590wJ5zxUDccPABlxRxuhOvqxRpm3L4XOgbSfiQvzyq8PqkQDGARN2zv1oV2OjGZPrMNIrJJ5pJ8C8jvHAp1qIjhyx72dY-vpisGi_pm3BNhJjClDhSnspVDYWi2eM6iW3fVw4csAvDygKbxE"}
```

## Operation

- `KUBETEE_CLIENT_E2EE=on` turns the feature on; it is a measured setting like
  the others. Unset or `off`: no key is made, the middleware is not on the
  application, `e2ee=1` is ignored. Any other value stops the start, the empty
  value included: a deployment that keeps the feature off leaves the variable
  out (or sets `off`), it does not set it to nothing.
- The key file is `client-e2ee.key` in the TLS directory (`KUBETEE_TLS_DIR`,
  default `/etc/tls`), or the path in `KUBETEE_CLIENT_E2EE_KEY_FILE`: 32 bytes,
  mode 0600, made new at every container start by `kubetee-entrypoint.sh`. Its
  directory must be on a memory file system (`tmpfs` or `ramfs`). The
  entrypoint's key step and the start check read the container's mount table
  (`/proc/self/mountinfo`) and stop when the directory is on anything else, or
  when that cannot be determined. The gateway's pod declares its TLS directory
  as a memory volume; what the mount table of a confidential guest shows for
  that volume is settled by the first start with the feature on, which stops
  if it is not one of the two. The start also fails when the file cannot be
  written or read.
- At start the entrypoint checks that the middleware is on the application
  inside btauth/1 and the error text middleware (btauth/1 verifies its
  signature over the encrypted bytes; its mapping of a refused key or balance
  to `402 insufficient_balance` runs inside the encryption layer, on the
  plaintext answer), runs a self-test of the wire
  code, and prints `kubetee: client E2EE on, key <key id>` (or
  `kubetee: client E2EE off`).
- The instances need no path to each other for this, and no shared state.
- Logs: a refusal logs its code. No request, answer, key or nonce is logged.
