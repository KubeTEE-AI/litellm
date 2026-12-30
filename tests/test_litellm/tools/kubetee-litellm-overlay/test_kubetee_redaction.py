# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""LiteLLM's redaction gives the same text through kubetee_redaction.

The first part compares ``SteadyPattern`` with LiteLLM's own two patterns, text by text. The second does the same
for the three steps of kubetee_error_text that stand for a pattern. The last one runs the real proxy app with every
overlay hook under uvicorn on a loopback port: requests answered 401 and 400 and a request that failed at a backend
get the answers LiteLLM's own patterns give, and a refusal over the limit of kubetee_client_tls is shortened.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text as error_text  # noqa: E402
import kubetee_redaction as redaction  # noqa: E402
import litellm.litellm_core_utils.secret_redaction as litellm_redaction  # noqa: E402


def _own(pattern):
    """LiteLLM's own pattern, also in a process where the overlay is installed."""
    return pattern.original if isinstance(pattern, redaction.SteadyPattern) else pattern


SECRET = _own(litellm_redaction._SECRET_RE)
INTERNAL = _own(litellm_redaction._INTERNAL_DETAIL_RE)
STEADY_SECRET = redaction.SteadyPattern(SECRET, redaction.SECRET_OPENINGS)
STEADY_INTERNAL = redaction.SteadyPattern(INTERNAL, redaction.INTERNAL_OPENINGS)
PAIRS = {"secret": (STEADY_SECRET, SECRET), "internal": (STEADY_INTERNAL, INTERNAL)}
REDACTED = litellm_redaction.REDACTED

# Made-up key material: the lines between the two marks are letters, not a key.
BLOCK = (
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\nBKcwggSjAgEAAoIBAQC7\n"
    "-----END RSA PRIVATE KEY-----"
)
PLAIN_BLOCK = BLOCK.replace("RSA ", "")
SHAPES = [
    BLOCK,
    PLAIN_BLOCK,
    BLOCK.replace("RSA", "ENCRYPTED"),
    BLOCK.replace("RSA", "EC"),
    BLOCK.lower(),
    "private_key: '" + BLOCK + "'",
    'private_key="' + BLOCK + '"',
    '"private_key": "' + BLOCK.replace("\n", "\\n") + '"',
    "private_key=abcdef0123456789",
    "postgres://user:word@db.example.org:5432/name",
    "https://a:b@c",
    "redis://:word@host",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.",
    '{"type": "service_account", "project_id": "p", "private_key": "x"}',
    '{"a": {"b": 1}, "type" : "service_account", "c": {"d": 2}, "e": {}}',
    '{"type":"service_account","a":{"b":{"c":1}}}',
    "node-1.cluster.local",
    "a.b.c.internal",
    "db.corp-x",
    "x.private.y.lan",
    "Authorization: Bearer abcdefghijklmnop",
    "api_key='abcdefgh12345678'",
    "?key=abcdefgh1234&token=xyz",
    "password=hunter2",
    "aws_secret_access_key: abc/def+ghi",
    "sk-abcdefghijklmnopqrstuvwxyz0123456789",
    "10.0.0.7:8443",
    "/srv/app/file.py",
]
PARTS = [
    "-----BEGIN", " PRIVATE KEY-----", "PRIVATE KEY-----", "-----END", " RSA", " EC", "-----", "----", "-", " ", "\n",
    "\t", "MIIEvQIBADANBg", "private_key", "'", '"', ":", "=", "://", "@", ".", "eyJ", "eyj", "aaaaaaaaaa",
    "AbC_dEf-123", "a", "b", "{", "}", '"type"', '"service_account"', "service_account", "?", "&", "key=", "token",
    "password", "passwd", "_secret", "client_secret", "Bearer ", "sk-", "internal", ".local", ".corp", ".lan",
    ".intra", ".private", "10.", "1", "/", "\\", ",", ")", "]", ">", "é", "İ", "ſ", "K",
]  # fmt: skip


def _mixes(seed, count):
    """Short texts of the patterns' own parts, whole shapes, shapes cut in two with another inside, and few parts."""
    rng = random.Random(seed)
    for _ in range(count):
        kind = rng.random()
        if kind < 0.45:
            yield "".join(rng.choice(PARTS) for _ in range(rng.randint(1, 40)))[:260]
        elif kind < 0.75:
            yield "".join(
                rng.choice(SHAPES) if rng.random() < 0.3 else rng.choice(PARTS) for _ in range(rng.randint(1, 14))
            )[:520]
        elif kind < 0.9:
            shape = rng.choice(SHAPES)
            cut = rng.randint(0, len(shape))
            other = rng.choice(SHAPES)
            yield rng.choice(PARTS) + shape[:cut] + rng.choice(PARTS) + other[rng.randint(0, len(other)) :] + shape[cut:]
        else:
            few = [rng.choice(PARTS) for _ in range(rng.randint(1, 3))]
            yield "".join(rng.choice(few) for _ in range(rng.randint(1, 60)))[:260]


def _differences(pair, texts):
    steady, original = PAIRS[pair]
    return [text for text in texts if steady.sub(REDACTED, text) != original.sub(REDACTED, text)][:3]


KNOWN = [
    "",
    "nothing to replace here",
    BLOCK,
    f"before {BLOCK} between {PLAIN_BLOCK} after",
    BLOCK + BLOCK,
    # Broken blocks: no end, an end of another kind, an end before the beginning, a name with other characters.
    BLOCK[:60],
    BLOCK.replace("-----END RSA PRIVATE KEY-----", "-----END CERTIFICATE-----"),
    "-----END PRIVATE KEY----- -----BEGIN PRIVATE KEY-----",
    BLOCK.replace("BEGIN RSA", "BEGIN RSA2"),
    BLOCK.replace("-----END", "----END"),
    # Nested openings: the block runs from the first beginning to the first end.
    "-----BEGIN PRIVATE KEY----- -----BEGIN PRIVATE KEY----- x -----END PRIVATE KEY----- y -----END PRIVATE KEY-----",
    "-----BEGIN PRIVATE KEY-----PRIVATE KEY-----PRIVATE KEY----- x -----END PRIVATE KEY-----PRIVATE KEY-----",
    "-----BEGIN A PRIVATE KEY----- x -----END PRIVATE KEY-----END PRIVATE KEY-----",
    "private_key: -----BEGIN PRIVATE KEY----- without an end, then more",
    "private_key='" + BLOCK[:50],
    "https://://a:b@c://d@e",
    "x://" + "a" * 5000 + ":b@c",
    "x://a:" + "b" * 5000 + "@c",
    "x://a:" + "b" * 4096 + "@c",
    "eyJ" + "a" * 9 + ".b.c eyJ" + "a" * 10 + ".b.c eyJ" + "a" * 10 + "..c eyJ" + "a" * 10 + ".b",
    '{{"type":"service_account"} {"a":1,"type":"service_account"',
    '{"type":"service_account","a":{"b":1},"c":{',
    "a.internal.b a.internalx a-.local- .lan lan.lan x.LOCAL",
    *SHAPES,
]


@pytest.mark.parametrize("pair", sorted(PAIRS))
@pytest.mark.parametrize("text", KNOWN)
def test_the_text_litellm_gives_for_blocks_broken_blocks_and_nested_ones(pair, text):
    steady, original = PAIRS[pair]
    assert steady.sub(REDACTED, text) == original.sub(REDACTED, text)


END = "-----END PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        # The name of the opening line takes letters, blanks and dashes, so it can run over a closing line.
        (f"-----BEGIN PRIVATE KEY----- {END}\n{END}", REDACTED),
        (f"-----BEGIN PRIVATE KEY----- {END}\nabc\n{END} after", f"{REDACTED} after"),
        (f"-----BEGIN PRIVATE KEY-----{END} 1 {END} 2 {END}", f"{REDACTED} 2 {END}"),
        (f"-----BEGIN RSA PRIVATE KEY----- {END} {END}\nabc", f"{REDACTED}\nabc"),
        (f"-----BEGIN RSA PRIVATE KEY----- {END} {END[:-1]}\nabc", f"{REDACTED} {END[:-1]}\nabc"),
        (f"-----BEGIN PRIVATE KEY----- {END}", REDACTED),
        (f"private_key: -----BEGIN PRIVATE KEY----- {END}\n{END}", REDACTED),
    ],
)
def test_the_opening_line_of_a_key_block_is_as_long_as_it_can_be(text, cleaned):
    assert SECRET.sub(REDACTED, text) == cleaned
    assert STEADY_SECRET.sub(REDACTED, text) == cleaned


@pytest.mark.parametrize("pair", sorted(PAIRS))
@pytest.mark.parametrize("seed", range(8))
def test_the_text_litellm_gives_for_mixes_of_the_patterns_parts(pair, seed):
    assert _differences(pair, _mixes(seed, 6000)) == []


@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_the_text_litellm_gives_for_every_cut_of_every_shape(pair):
    """Each shape cut at every place, and each shape inside every other one."""
    texts = [shape[:cut] + " " + shape[cut:] for shape in SHAPES for cut in range(len(shape) + 1)]
    texts += [shape[cut:] + shape[:cut] for shape in SHAPES for cut in range(len(shape) + 1)]
    texts += [outer[: len(outer) // 2] + inner + outer[len(outer) // 2 :] for outer in SHAPES for inner in SHAPES]
    assert _differences(pair, texts) == []


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        (f"the key is {BLOCK}.", "MIIEvQIBADANBg"),
        (f"two: {BLOCK}; {PLAIN_BLOCK}", "BKcwggSjAgEAAoIBAQC7"),
        ("private_key: '" + BLOCK + "'", "MIIEvQIBADANBg"),
        ("private_key=abcdef0123456789 next", "abcdef0123456789"),
        ("postgres://user:hunter2word@db.example.org/name", "hunter2word"),
        ("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl end", "eyJzdWIiOiIxIn0"),
        ('{"type": "service_account", "private_key_id": "0123abcd"}', "0123abcd"),
    ],
)
def test_a_secret_that_was_replaced_is_still_replaced(text, gone):
    cleaned = STEADY_SECRET.sub(REDACTED, text)
    assert gone not in cleaned and REDACTED in cleaned
    assert cleaned == SECRET.sub(REDACTED, text)


def test_an_internal_host_name_is_still_replaced():
    cleaned = STEADY_INTERNAL.sub("X", "dial node-1.cluster.local failed")
    assert "cluster.local" not in cleaned
    assert cleaned == INTERNAL.sub("X", "dial node-1.cluster.local failed")


def test_other_uses_of_the_pattern_are_litellms_own():
    text = f"a {BLOCK} b {BLOCK} c"
    assert STEADY_SECRET.sub(REDACTED, text, 1) == SECRET.sub(REDACTED, text, 1)
    assert STEADY_SECRET.sub(lambda found: "<>", text) == SECRET.sub(lambda found: "<>", text)
    assert STEADY_SECRET.sub(r"\\", text) == SECRET.sub(r"\\", text)
    assert STEADY_SECRET.search(text).span() == SECRET.search(text).span()
    assert STEADY_SECRET.pattern == SECRET.pattern and STEADY_SECRET.flags == SECRET.flags


# --- installation ---------------------------------------------------------------------------------------


def _module(**changed):
    """A stand-in for LiteLLM's module with its real patterns and functions."""
    fields = {
        "_SECRET_RE": SECRET,
        "_INTERNAL_DETAIL_RE": INTERNAL,
        "python_redact_string": litellm_redaction.python_redact_string,
        "_python_redact_internal_details": litellm_redaction._python_redact_internal_details,
        "REDACTED": REDACTED,
    }
    return SimpleNamespace(**{**fields, **changed})


def test_install_replaces_both_patterns_once():
    module = _module()
    redaction.install(module)
    first = module._SECRET_RE
    assert isinstance(first, redaction.SteadyPattern) and isinstance(module._INTERNAL_DETAIL_RE, redaction.SteadyPattern)
    assert first.original is SECRET
    redaction.install(module)
    assert module._SECRET_RE is first


def _other_function(value: str) -> str:
    return SECRET.sub(REDACTED, value.strip())


@pytest.mark.parametrize(
    "changed",
    [
        {"_SECRET_RE": re.compile(SECRET.pattern + r"|new-[a-z]+", SECRET.flags)},
        {"_SECRET_RE": re.compile(SECRET.pattern.replace("PRIVATE KEY", "SECRET KEY"), SECRET.flags)},
        {"_INTERNAL_DETAIL_RE": re.compile(INTERNAL.pattern.replace("|lan|", "|lan|home|"), INTERNAL.flags)},
        {"_SECRET_RE": SECRET.pattern},
        {"python_redact_string": _other_function},
        {"_python_redact_internal_details": _other_function},
    ],
)
def test_install_refuses_a_litellm_with_another_text(changed):
    module = _module(**changed)
    with pytest.raises(RuntimeError, match="kubetee_redaction"):
        redaction.install(module)
    assert module._SECRET_RE is _module(**changed)._SECRET_RE


def test_install_refuses_alternatives_in_another_order():
    with pytest.raises(RuntimeError, match="another order"):
        redaction.SteadyPattern(SECRET, tuple(reversed(redaction.SECRET_OPENINGS)))
    swapped = (*redaction.SECRET_OPENINGS[1:], redaction.SECRET_OPENINGS[0])
    with pytest.raises(RuntimeError, match="another order"):
        redaction.SteadyPattern(SECRET, swapped)


@pytest.mark.parametrize("name", ["pem", "key", "url", "jwt", "account", "host"])
def test_install_compares_its_samples_with_litellms_pattern(monkeypatch, name):
    """An answer of this module that is not LiteLLM's is noticed on the samples, and nothing is replaced."""
    monkeypatch.setattr(redaction._Matcher, name, lambda self, at: -1)
    module = _module()
    with pytest.raises(RuntimeError, match="differs"):
        redaction.install(module)
    assert module._SECRET_RE is SECRET and module._INTERNAL_DETAIL_RE is INTERNAL


def test_install_refuses_other_flags():
    with pytest.raises(RuntimeError, match="flags"):
        redaction.SteadyPattern(re.compile(SECRET.pattern), redaction.SECRET_OPENINGS)


def test_the_pinned_text_does_not_depend_on_the_length_of_an_sk_key():
    longer = re.sub(r"sk-\[A-Za-z0-9\\-_\]\{\d+,\}", r"sk-[A-Za-z0-9\\-_]{40,}", SECRET.pattern)
    assert longer != SECRET.pattern
    assert redaction.fingerprint(longer) == redaction.fingerprint(SECRET.pattern) == redaction.SECRET_SHA256


def test_assert_installed_in_a_process_with_the_hooks():
    code = "import kubetee_redaction, litellm; kubetee_redaction.assert_installed(); print('installed')"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(OVERLAY), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0 and "installed" in done.stdout, done.stdout[-2000:] + done.stderr[-2000:]


def _installed(monkeypatch, **changed):
    """LiteLLM's module in this process with both patterns of this module, then ``changed``."""
    monkeypatch.setattr(litellm_redaction, "_SECRET_RE", STEADY_SECRET)
    monkeypatch.setattr(litellm_redaction, "_INTERNAL_DETAIL_RE", STEADY_INTERNAL)
    redaction.assert_installed()
    for name, value in changed.items():
        monkeypatch.setattr(litellm_redaction, name, value)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"_SECRET_RE": SECRET}, "_SECRET_RE is not installed"),
        ({"_INTERNAL_DETAIL_RE": INTERNAL}, "_INTERNAL_DETAIL_RE is not installed"),
        ({"_INTERNAL_DETAIL_RE": STEADY_SECRET}, "_INTERNAL_DETAIL_RE answers other alternatives"),
        ({"python_redact_string": _other_function}, "python_redact_string has another text"),
        ({"_python_redact_internal_details": _other_function}, "_python_redact_internal_details has another text"),
    ],
)
def test_assert_installed_fails_without_one_pattern_or_with_another_function(monkeypatch, changed, message):
    _installed(monkeypatch, **changed)
    with pytest.raises(RuntimeError, match=message):
        redaction.assert_installed()


# --- the steps of kubetee_error_text that stand for a pattern --------------------------------------------

TEXT_PARTS = [
    "Passed model=", "pre-call-checks=", "cooldown_list=[", "]", ",", " ", "\n", "a", "True", "False", ", ", "x,",
    "[", "(got ", ")", "'", '"', "got", "(", "word", "é", "_", "1", "Exception", " - ", "-", "Error code:", " 400",
    "400", "\t", "b c", "=", "OpenAIException - ", "Error code: 429 - ", "pre-call-checks=True, ", ", cooldown_list=[",
    "Passed model=a pre-call-checks=True, cooldown_list=[1]",
]  # fmt: skip
WAS_UPSTREAM_TEXT = re.compile(r"\w*Exception\s+-\s|\bError code:\s*\d{3}\s*-\s")


def _text_mixes(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        few = TEXT_PARTS if rng.random() < 0.6 else [rng.choice(TEXT_PARTS) for _ in range(rng.randint(2, 5))]
        yield "".join(rng.choice(few) for _ in range(rng.randint(1, 30)))


@pytest.mark.parametrize("seed", range(4))
def test_the_error_text_steps_give_what_their_patterns_gave(seed):
    replaced = found = 0
    for text in _text_mixes(seed, 40000):
        without = error_text._COOLDOWN.sub("", text)
        assert error_text._drop_cooldown(text) == without, text
        assert error_text._without_echo(text, " ") == error_text._ECHO.sub(" ", text), text
        assert error_text._without_echo(text, "") == error_text._ECHO.sub("", text), text
        was = WAS_UPSTREAM_TEXT.search(text)
        assert (error_text._UPSTREAM_TEXT.search(text) is None) == (was is None), text
        replaced += without != text
        found += was is not None
    assert replaced and found  # the mixes reach both


@pytest.mark.parametrize(
    ("text", "without"),
    [
        ("bad value (got 'a') and 'b'", "bad value  and "),
        ("closed (got 1) then open (got 'a' and \"b\" c", "closed  then open (got  and  c"),
        ("open (got 'a' b", "open (got  b"),
        ("open (got'a' (got 'b' it's", "open (got'a' (got  it's"),
        ("open (got (got 'a'", "open (got (got "),
        ("open (got \"a\"'b' 'c'", "open (got  "),
        ("open (got x'a' 'b'", "open (got x'a' "),
    ],
)
def test_quoted_values_after_an_opening_that_does_not_close(text, without):
    assert error_text._ECHO.sub("", text) == without
    assert error_text._without_echo(text, "") == without


def test_a_cooldown_note_is_dropped_as_before():
    note = "Passed model=made-up-1-tee. pre-call-checks=True, cooldown_list=[('row-1', {'x': 1})]"
    assert error_text._drop_cooldown(f"No deployments. {note} Try again.") == "No deployments.  Try again."
    two = f"{note}\n{note} end"
    assert error_text._drop_cooldown(two) == error_text._COOLDOWN.sub("", two) == "\n end"


# --- the real proxy under uvicorn -----------------------------------------------------------------------

_PROBE = textwrap.dedent(
    r"""
    import asyncio, json, os

    BLOCK = "-----BEGIN RSA PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END RSA PRIVATE KEY-----"
    MESSAGES = [{"role": "user", "content": "x"}]
    SMALL = {
        "a key block": "see " + BLOCK + " and postgres://user:hunter2word@db.example.org/name",
        "a broken key block": BLOCK[:70] + " then eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl at node-1.cluster.local",
        "a service account": 'the file {"type": "service_account" "id": "0123abcd"} was not read',
        "plain words": "made-up words with nothing to replace",
    }
    MODEL = "made-up-0-tee"
    GOOD = "sk-unit-good"
    CASES = {
        "401, fallbacks": (GOOD, lambda text: {"model": MODEL, "messages": MESSAGES, "fallbacks": ["http://" + text]}),
        "401, context_window_fallbacks": (
            GOOD, lambda text: {"model": MODEL, "messages": MESSAGES, "context_window_fallbacks": ["http://" + text]}),
        "400, model": (GOOD, lambda text: {"model": text, "messages": MESSAGES}),
        "400, fallbacks": (GOOD, lambda text: {"model": MODEL, "messages": MESSAGES, "fallbacks": [text]}),
        "400, context_window_fallbacks": (
            GOOD, lambda text: {"model": MODEL, "messages": MESSAGES, "context_window_fallbacks": [{MODEL: [text]}]}),
        "400, from the backend": (
            GOOD, lambda text: {"model": "made-up-echo-tee", "messages": [{"role": "user", "content": text}]}),
    }

    async def backend(reader, writer):
        "A made-up backend: it answers 400 and repeats the last message of the request in its error text."
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            size = next(int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length"))
            said = json.loads(await reader.readexactly(size))["messages"][-1]["content"]
            out = json.dumps({"error": {"message": "Invalid value: " + said, "type": "invalid_request_error"}}).encode()
            writer.write(b"HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: %d\r\n"
                         b"connection: close\r\n\r\n" % len(out) + out)
            await writer.drain()
        finally:
            writer.close()

    async def send(port, key, body):
        "One raw HTTP/1.1 request: (status, the answer)."
        head = "POST /v1/chat/completions HTTP/1.1\r\nhost: gateway\r\ncontent-type: application/json\r\n"
        head += f"authorization: Bearer {key}\r\ncontent-length: {len(body)}\r\n"
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(head.encode() + b"\r\n" + body)
            await writer.drain()
            status = (await reader.readline()).split(b" ")[1].decode()
            size = 0
            while (raw := (await reader.readline()).strip()):
                name, _, value = raw.partition(b":")
                if name.lower() == b"content-length":
                    size = int(value)
            answer = await reader.readexactly(size)
            return status, answer.decode()
        finally:
            writer.close()

    def shown(answer):
        "The answer without the id of its request."
        parsed = json.loads(answer)
        error = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(error, dict):
            error.pop("request_id", None)
        return parsed

    async def main():
        echo = await asyncio.start_server(backend, "127.0.0.1", 0)
        echo_port = echo.sockets[0].getsockname()[1]
        rows = f'''
      - model_name: {MODEL}
        litellm_params: {{model: openai/made-up-0, api_base: "http://127.0.0.1:9/v1", api_key: none, mock_response: "hello"}}
        model_info: {{id: "row-0", mode: chat}}
      - model_name: made-up-echo-tee
        litellm_params: {{model: openai/made-up-echo, api_base: "http://127.0.0.1:{echo_port}/v1", api_key: none}}
        model_info: {{id: "row-echo", mode: chat}}'''
        with open("config.yaml", "w") as config:
            config.write(f"model_list:{rows}\nrouter_settings: {{num_retries: 0}}\n"
                         "litellm_settings: {turn_off_message_logging: true}\ngeneral_settings: {master_key: sk-unit-redaction}\n")
        os.environ["CONFIG_FILE_PATH"] = os.path.abspath("config.yaml")
        import litellm.proxy.proxy_server as proxy_server
        import uvicorn
        import kubetee_client_tls, kubetee_error_text, kubetee_redaction
        import litellm.litellm_core_utils.secret_redaction as theirs
        from litellm.proxy.utils import hash_token
        from litellm.repositories.verification_token_repository import VerificationTokenRepository

        kubetee_redaction.assert_installed()
        kubetee_error_text.assert_installed(proxy_server.app)

        class NoDatabase:
            "Stands where the database client stands; every call answers nothing."
            def __getattr__(self, name): return NoDatabase()
            async def __call__(self, *args, **kwargs): return None

        rows_of_keys = {hash_token(GOOD): {"token": hash_token(GOOD), "user_id": "u-good", "models": ["all-proxy-models"]}}

        async def find_for_auth(self, hashed_token, *, use_writer=False):
            return rows_of_keys.get(hashed_token)

        server = uvicorn.Server(uvicorn.Config(proxy_server.app, host="127.0.0.1", port=0, log_level="error", lifespan="on"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            if serving.done():
                serving.result()
                raise SystemExit("the proxy did not start")
            await asyncio.sleep(0.05)
        VerificationTokenRepository.find_for_auth = find_for_auth
        proxy_server.prisma_client = NoDatabase()
        port = server.servers[0].sockets[0].getsockname()[1]

        def body(case, text):
            return json.dumps(CASES[case][1](text)).encode()

        for _ in range(3):  # the first requests load what later ones find loaded
            for case in CASES:
                await send(port, CASES[case][0], body(case, "warm"))

        report = {"same": {}, "refused": {}}
        # A refusal at the limit of its length, and one over it.
        around = len("".join(kubetee_client_tls.REFUSAL_SENTENCES[0]) + "http://made-up ")
        for case in ("401, fallbacks", "401, context_window_fallbacks"):
            for name, size in (("at the limit", 0), ("over the limit", 1)):
                value = "made-up " + "a" * (kubetee_client_tls.REFUSAL_LIMIT - around + size)
                status, answer = await send(port, GOOD, body(case, value))
                report["refused"][f"{case}, {name}"] = {"status": status, "answer": shown(answer), "value": "http://" + value}
        steady = theirs._SECRET_RE, theirs._INTERNAL_DETAIL_RE
        # The answers with LiteLLM's own patterns in place, and with the ones of kubetee_redaction.
        for case, (key, _) in CASES.items():
            for name, text in SMALL.items():
                theirs._SECRET_RE, theirs._INTERNAL_DETAIL_RE = steady[0].original, steady[1].original
                try:
                    before = await send(port, key, body(case, text))
                finally:
                    theirs._SECRET_RE, theirs._INTERNAL_DETAIL_RE = steady
                after = await send(port, key, body(case, text))
                report["same"][f"{case}: {name}"] = {
                    "status": [before[0], after[0]], "before": shown(before[1]), "after": shown(after[1])}
        print("REDACTION " + json.dumps(report), flush=True)
        server.should_exit = True
        await serving

    asyncio.run(main())
    """
)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    env = {name: value for name, value in os.environ.items() if not name.startswith("KUBETEE_")}
    env["PYTHONPATH"] = os.pathsep.join([str(OVERLAY), env.get("PYTHONPATH", "")])
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=tmp_path_factory.mktemp("redaction"), env=env, capture_output=True, text=True, timeout=900, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("REDACTION "))
    return json.loads(line.removeprefix("REDACTION "))


ANSWERED_401 = ["401, fallbacks", "401, context_window_fallbacks"]
ANSWERED_400 = ["400, model", "400, fallbacks", "400, context_window_fallbacks"]
FAILED = ["400, from the backend"]


@pytest.mark.parametrize("case", ANSWERED_401 + ANSWERED_400 + FAILED)
def test_real_proxy_answers_as_with_litellms_own_patterns(report, case):
    compared = {name: row for name, row in report["same"].items() if name.startswith(case + ":")}
    assert len(compared) == 4, sorted(compared)
    for name, row in compared.items():
        assert row["status"] == [case[:3]] * 2 and row["before"] == row["after"], (name, row)


def test_real_proxy_repeats_the_callers_text_in_these_answers(report):
    """The cases are the ones where the text of the request comes back in the answer."""
    for case in ("401, fallbacks", "400, model", "400, from the backend"):
        row = report["same"][f"{case}: plain words"]
        assert "words with nothing to replace" in json.dumps(row["after"]), row


@pytest.mark.parametrize("case", ANSWERED_401)
def test_real_proxy_leaves_a_refused_value_over_the_limit_out_of_its_answer(report, case):
    """At the limit the value is there, with the words the gateway puts for a host; one over it, its length is."""
    for name, shown in (
        ("at the limit", lambda value: value.replace("http://made-up", "the model backend")),
        ("over the limit", lambda value: f"({len(value):,} characters left out)"),
    ):
        row = report["refused"][f"{case}, {name}"]
        assert row["status"] == "401"
        assert row["answer"]["error"]["message"] == (
            f"Authentication Error, Rejected Request: URL-valued fallback destination '{shown(row['value'])}' is not "
            "allowed. Configure custom endpoints with api_base instead, or add the destination host to "
            "`provider_url_destination_allowed_hosts` in litellm_settings."
        )
