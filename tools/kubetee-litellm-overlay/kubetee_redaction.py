# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""LiteLLM's secret redaction with the same result.

LiteLLM replaces secrets in log lines, error texts and tracebacks with two
patterns of ``litellm.litellm_core_utils.secret_redaction``: ``_SECRET_RE``
(``python_redact_string``) and ``_INTERNAL_DETAIL_RE``
(``_python_redact_internal_details``). Each is one alternation. This module
gives the same replacements. It answers six of the alternatives itself:

- a private key block (``-----BEGIN … PRIVATE KEY----- … -----END … PRIVATE KEY-----``),
  alone and as the value of ``private_key``;
- the user and password of a URL (``://user:password@``);
- a JSON web token (``eyJ….….…``);
- a service account object (``{… "type": "service_account" …}``);
- a host name with an internal suffix (``name.internal``, ``name.local`` …).

Every other alternative is left to ``re``, with LiteLLM's own pattern text.
Each of the six is replaced in the alternation by its opening only (a named
group). Where the opening is found,
``_Matcher`` decides whether LiteLLM's alternative matches at that position
and where the match ends. Where
it does not match, the alternatives after it are tried at the same position,
as ``re`` does. The replaced text is the text LiteLLM's pattern gives:
``tests/.../test_kubetee_redaction.py`` compares the two on key blocks, broken
and nested ones, and on random mixes of the patterns' own parts.

The two module attributes are replaced by a ``SteadyPattern`` right after
LiteLLM's module is executed, so every caller of ``python_redact_string`` and
``redact_internal_details`` uses it, whatever name it imported. It refuses to
install, and the import of LiteLLM fails with it, when one of the two patterns
or one of the two functions that use them has another text than the one this
module was written for: the new text has to be read first
(``assert_placed``). ``kubetee-entrypoint.sh`` asserts the installation.

LiteLLM's native redaction (``LITELLM_RUST``) is not used by the gateway and is
not changed here.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from bisect import bisect_left, bisect_right
from typing import Any, Final

MODULE: Final = "litellm.litellm_core_utils.secret_redaction"
_FLAGS: Final = re.IGNORECASE

# LiteLLM's alternatives that are answered here, as LiteLLM writes them.
_PEM_OPEN: Final = r"-----BEGIN"
_PEM_NAME: Final = r"[A-Z \-]*"
_PEM_KEY: Final = r"PRIVATE KEY-----"
_PEM_CLOSE: Final = r"-----END"
PEM: Final = _PEM_OPEN + _PEM_NAME + _PEM_KEY + r"[\s\S]*?" + _PEM_CLOSE + _PEM_NAME + _PEM_KEY
_KEY_HEAD: Final = r"""private_key['\"]?\s*[:=]\s*['\"]?(?:"""
_KEY_VALUE: Final = r"""[^\s,'\"})\]{}>]+"""
PRIVATE_KEY: Final = _KEY_HEAD + PEM + "|" + _KEY_VALUE + ")"
_URL_BEFORE: Final = r"(?<=://)"
_URL_USER_STOP: Final = r"""[\s'\":]"""
_URL_PASSWORD_STOP: Final = r"""[\s'\"]"""
_URL_LIMIT: Final = 4096
URL_USER: Final = _URL_BEFORE + r"""[^\s'\":]{0,4096}:[^\s'\"]{1,4096}(?=@)"""
_JWT_OPEN: Final = r"\beyJ"
_JWT_RUN: Final = r"[A-Za-z0-9_-]"
JWT: Final = _JWT_OPEN + _JWT_RUN + r"{10,}\." + _JWT_RUN + r"+\." + _JWT_RUN + "*"
_ACCOUNT_OPEN: Final = r"\{"
_ACCOUNT_TYPE: Final = r'"type"\s*:\s*"service_account"'
_ACCOUNT_REST: Final = r"(?:\{[^{}]*\}[^{}]*)*\}"
SERVICE_ACCOUNT: Final = _ACCOUNT_OPEN + r"[^{}]*" + _ACCOUNT_TYPE + r"[^{}]*" + _ACCOUNT_REST
_HOST_LABEL: Final = r"[A-Za-z0-9-]"
_HOST_NAME: Final = _HOST_LABEL + r"+(?:\." + _HOST_LABEL + r"+)*"
_HOST_SUFFIX: Final = r"\.(?:internal|local|corp|lan|intra|private)\b"
HOSTNAME: Final = r"\b" + _HOST_NAME + _HOST_SUFFIX

# The whole patterns this module was written for: SHA-256 of the pattern text, with the length in
# the ``sk-`` alternative (LiteLLM's MINIMUM_CUSTOM_KEY_LENGTH setting) written as N.
_SK_ALTERNATIVE: Final = re.compile(r"sk-\[A-Za-z0-9\\-_\]\{(\d+),\}")
SECRET_SHA256: Final = "2b4b3daca0a2b1e6a0d68aa137f7c583a08cb04357e03272f09912bb573d7d71"
INTERNAL_SHA256: Final = "6d31ba69b21bf9102666627485890bac9cfef15e07fe6fc0c73b487f440ed15e"
# The two functions that use the patterns, as LiteLLM writes them.
SECRET_FUNCTION: Final = "def python_redact_string(value: str) -> str:\n    return _SECRET_RE.sub(REDACTED, value)\n"
INTERNAL_FUNCTION_SHA256: Final = "05361b4f918efa12d3a8796e7aad9cd854795b875c562c297e8b58572eb3379d"

_K_RUN: Final = re.compile(_PEM_NAME[:-1] + "+", _FLAGS)
_KEY_AT: Final = re.compile(f"(?={_PEM_KEY})", _FLAGS)
_CLOSE_AT: Final = re.compile(f"(?={_PEM_CLOSE})", _FLAGS)
_VALUE_RUN: Final = re.compile(_KEY_VALUE, _FLAGS)
_USER_STOP: Final = re.compile(_URL_USER_STOP, _FLAGS)
_PASSWORD_STOP: Final = re.compile(_URL_PASSWORD_STOP, _FLAGS)
_TOKEN_RUN: Final = re.compile(_JWT_RUN + "*", _FLAGS)
_BRACE: Final = re.compile(r"[{}]")
_TYPE: Final = re.compile(_ACCOUNT_TYPE, _FLAGS)
_REST: Final = re.compile(_ACCOUNT_REST, _FLAGS)
_NAME: Final = re.compile(_HOST_NAME, _FLAGS)
_SUFFIX: Final = re.compile(_HOST_SUFFIX, _FLAGS)

# name of the group that stands for an alternative -> (LiteLLM's alternative, what stands for it).
_OPENINGS: Final = {
    "kubetee_pem": (PEM, f"(?P<kubetee_pem>{_PEM_OPEN})"),
    "kubetee_key": (PRIVATE_KEY, f"{_KEY_HEAD}(?P<kubetee_key>{_PEM_OPEN})|{_KEY_VALUE})"),
    "kubetee_url": (URL_USER, f"(?P<kubetee_url>{_URL_BEFORE})"),
    "kubetee_jwt": (JWT, f"(?P<kubetee_jwt>{_JWT_OPEN})"),
    "kubetee_account": (SERVICE_ACCOUNT, f"(?P<kubetee_account>{_ACCOUNT_OPEN})"),
    "kubetee_host": (HOSTNAME, f"(?P<kubetee_host>\\b{_HOST_LABEL})"),
}
SECRET_OPENINGS: Final = ("kubetee_pem", "kubetee_url", "kubetee_key", "kubetee_jwt", "kubetee_account")
INTERNAL_OPENINGS: Final = ("kubetee_host",)


def alternatives(pattern: str) -> list[str]:
    """The alternatives of a pattern that is one alternation at its top level."""
    parts: Final[list[str]] = []
    depth = 0
    in_class = False
    start = 0
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            index += 2
            continue
        if in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "|" and depth == 0:
            parts.append(pattern[start:index])
            start = index + 1
        index += 1
    parts.append(pattern[start:])
    return parts


def fingerprint(pattern: str) -> str:
    """SHA-256 of a pattern's text, whatever the configured minimum key length is."""
    return hashlib.sha256(_SK_ALTERNATIVE.sub("sk-[A-Za-z0-9\\\\-_]{N,}", pattern).encode()).hexdigest()


class _Matcher:
    """Where LiteLLM's alternatives match in one text."""

    __slots__ = (
        "_close_ends", "_closes", "_keys", "_name", "_name_last", "_pem", "_run_ends", "_run_starts", "_runs",
        "_token", "_token_at", "_text",
    )

    def __init__(self, text: str) -> None:
        self._text = text
        self._pem: bool | None = None
        self._runs = [(-1, -1), (-1, -1), (-1, -1)]
        self._token = (-1, -1)
        self._token_at = -1
        self._name = (-1, -1)
        self._name_last = (-1, -1)

    # --- a private key block ---------------------------------------------------

    def _name_end(self, at: int) -> int:
        """Where the run of name characters that holds ``at`` ends; ``at`` when it is not one."""
        index: Final = bisect_right(self._run_starts, at) - 1
        return self._run_ends[index] if index >= 0 and self._run_ends[index] > at else at

    def _read_blocks(self) -> bool:
        """Runs of name characters, the places of ``PRIVATE KEY-----`` and the closing lines that match."""
        text: Final = self._text
        if _CLOSE_AT.search(text) is None or _KEY_AT.search(text) is None:
            return False
        self._run_starts, self._run_ends = [], []
        for run in _K_RUN.finditer(text):
            self._run_starts.append(run.start())
            self._run_ends.append(run.end())
        keys: Final = [found.start() for found in _KEY_AT.finditer(text)]
        self._keys = keys
        self._closes, self._close_ends = [], []
        for found in _CLOSE_AT.finditer(text):
            after = found.start() + 8
            # The name is as long as it can be: the last ``PRIVATE KEY-----`` that starts inside its run.
            index = bisect_right(keys, self._name_end(after)) - 1
            if index >= 0 and keys[index] >= after:
                self._closes.append(found.start())
                self._close_ends.append(keys[index] + 16)
        return bool(self._closes)

    def pem(self, at: int) -> int:
        """End of the key block that opens at ``at``, or -1."""
        if self._pem is None:
            self._pem = self._read_blocks()
        if not self._pem:
            return -1
        keys: Final = self._keys
        after: Final = at + 10
        low: Final = bisect_left(keys, after)
        high: Final = bisect_right(keys, self._name_end(after))
        # The opening line is as long as it can be while a closing line follows it; the body is
        # as short as it can be.
        index: Final = bisect_right(keys, self._closes[-1] - 16, low, high) - 1
        if index < low:
            return -1
        return self._close_ends[bisect_left(self._closes, keys[index] + 16)]

    def key(self, at: int) -> int:
        """End of the value of ``private_key`` that starts at ``at`` with the opening of a key block."""
        end: Final = self.pem(at)
        if end >= 0:
            return end
        value: Final = _VALUE_RUN.match(self._text, at)
        return -1 if value is None else value.end()

    # --- the user and password of a URL ---------------------------------------

    def url(self, at: int) -> int:
        """End of ``user:password`` that starts at ``at`` (right after ``://``) and stands before ``@``, or -1."""
        text: Final = self._text
        stop: Final = _USER_STOP.search(text, at, at + _URL_LIMIT + 1)
        if stop is None or text[stop.start()] != ":":
            return -1
        password: Final = stop.start() + 1
        start, end = self._token
        if not start <= password <= end:
            found = _PASSWORD_STOP.search(text, password)
            end = len(text) if found is None else found.start()
            self._token = (password, end)
            self._token_at = text.rfind("@", password, end)
        if self._token_at <= password:
            return -1
        return text.rfind("@", password + 1, min(password + _URL_LIMIT, end - 1) + 1)

    # --- a JSON web token --------------------------------------------------------

    def _run_end(self, part: int, at: int) -> int:
        """Where the run of token characters at ``at`` ends. One run is kept for each of the three parts of a
        token: the openings come in the order of the text, so each part asks for places that never go back."""
        start, end = self._runs[part]
        if start <= at <= end:
            return end
        end = _TOKEN_RUN.match(self._text, at).end()  # type: ignore[union-attr]  # matches the empty run
        self._runs[part] = (at, end)
        return end

    def jwt(self, at: int) -> int:
        """End of the token that opens at ``at``, or -1."""
        text: Final = self._text
        size: Final = len(text)
        first: Final = self._run_end(0, at + 3)
        if first - at - 3 < 10 or first >= size or text[first] != ".":
            return -1
        second: Final = self._run_end(1, first + 1)
        if second == first + 1 or second >= size or text[second] != ".":
            return -1
        return self._run_end(2, second + 1)

    # --- a service account object ----------------------------------------------

    def account(self, at: int) -> int:
        """End of the object that opens at ``at``, or -1."""
        text: Final = self._text
        brace: Final = _BRACE.search(text, at + 1)
        if brace is None or _TYPE.search(text, at + 1, brace.start()) is None:
            return -1
        rest: Final = _REST.match(text, brace.start())
        return -1 if rest is None else rest.end()

    # --- a host name with an internal suffix ------------------------------------

    def host(self, at: int) -> int:
        """End of the host name that starts at ``at``, or -1."""
        start, end = self._name
        if not start <= at < end:
            text: Final = self._text
            end = _NAME.match(text, at).end()  # type: ignore[union-attr]  # ``at`` is a label character
            self._name = (at, end)
            # The last suffix inside the name; one more character is read for the word boundary.
            last = (-1, -1)
            position = at
            limit: Final = min(end + 1, len(text))
            while True:
                found = _SUFFIX.search(text, position, limit)
                if found is None or found.end() > end:
                    break
                last = (found.start(), found.end())
                position = found.start() + 1
            self._name_last = last
        dot, suffix_end = self._name_last
        return suffix_end if dot > at else -1


class SteadyPattern:
    """``sub`` of one of LiteLLM's two patterns with the same result; every other attribute is the pattern's own."""

    def __init__(self, original: re.Pattern[str], openings: tuple[str, ...]) -> None:
        if original.flags & ~re.UNICODE != _FLAGS or original.groups != 0:
            raise RuntimeError("kubetee_redaction: the pattern has other flags or groups than expected")
        parts: Final = alternatives(original.pattern)
        if "|".join(parts) != original.pattern:
            raise RuntimeError("kubetee_redaction: the pattern is not one alternation")
        places: Final[dict[str, int]] = {}
        for name in openings:
            theirs, _ = _OPENINGS[name]
            if parts.count(theirs) != 1:
                raise RuntimeError(f"kubetee_redaction: the alternative of {name} is not in the pattern once")
            places[name] = parts.index(theirs)
        if sorted(places.values()) != [places[name] for name in openings]:
            raise RuntimeError("kubetee_redaction: the alternatives are in another order than expected")
        ours: Final = list(parts)
        for name, place in places.items():
            ours[place] = _OPENINGS[name][1]
        self.original: Final = original
        self.pattern: Final = original.pattern
        self.flags: Final = original.flags
        self._search: Final = re.compile("|".join(ours), _FLAGS).search
        # The alternatives after one that is answered here, tried at the same position when it does not match.
        self._after: Final = {
            name: re.compile("|".join(ours[place + 1:]), _FLAGS).match if place + 1 < len(ours) else None
            for name, place in places.items()
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def _end(self, text: str, matcher: _Matcher, found: re.Match[str]) -> int:
        """Where the match that starts at ``found.start()`` ends, or -1 when no alternative matches there."""
        at: Final = found.start()
        while True:
            name = found.lastgroup
            if name is None:
                return found.end()
            if name == "kubetee_key":
                return matcher.key(found.start(name))
            end = getattr(matcher, name[8:])(at)
            if end >= 0:
                return end
            after = self._after[name]
            following = None if after is None else after(text, at)
            if following is None:
                return -1
            found = following

    def sub(self, repl: Any, string: Any, count: int = 0) -> Any:
        if not isinstance(repl, str) or "\\" in repl or not isinstance(string, str) or count:
            return self.original.sub(repl, string, count)
        search: Final = self._search
        found = search(string)
        if found is None:
            return string
        matcher: Final = _Matcher(string)
        pieces: Final[list[str]] = []
        size: Final = len(string)
        kept = 0
        while found is not None:
            start = found.start()
            end = self._end(string, matcher, found)
            if end < 0:
                # An opening without width can be found at the very end, where no search starts after it.
                found = search(string, start + 1) if start < size else None
                continue
            pieces.append(string[kept:start])
            pieces.append(repl)
            kept = end
            found = search(string, end)
        if not pieces:
            return string
        pieces.append(string[kept:])
        return "".join(pieces)


# Texts with a known answer, compared with LiteLLM's own pattern at every start.
_SAMPLES: Final = (
    "plain words, nothing to replace",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY----- after",
    "-----BEGIN PRIVATE KEY----- -----BEGIN EC PRIVATE KEY-----\nabc",
    "private_key: '-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----' and private_key=-----BEGIN x",
    "postgres://user:word@db.example:5432/name and http://host:8080/path",
    "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln and eyJhbGciOiJIUzI1NiJ9-eyJ",
    '{"a": 1, "type": "service_account", "b": {"c": 2}} and {"type": "service_account"',
    "see node-1.cluster.local, a.b.internal-x and plain.example.org at /etc/hosts or 10.1.2.3",
)


def _same_as_litellm(steady: SteadyPattern) -> None:
    for sample in _SAMPLES:
        if steady.sub("REDACTED", sample) != steady.original.sub("REDACTED", sample):
            raise RuntimeError("kubetee_redaction: a result differs from LiteLLM's pattern")


def assert_placed(module: Any) -> None:
    """Raise unless LiteLLM's two patterns and the two functions that use them have the text this module is for."""
    secret: Final = getattr(module, "_SECRET_RE")
    internal: Final = getattr(module, "_INTERNAL_DETAIL_RE")
    secret_pattern: Final = getattr(secret, "pattern", None)
    internal_pattern: Final = getattr(internal, "pattern", None)
    if not isinstance(secret_pattern, str) or fingerprint(secret_pattern) != SECRET_SHA256:
        raise RuntimeError("kubetee_redaction: LiteLLM's secret pattern has another text than the one expected")
    if not isinstance(internal_pattern, str) or fingerprint(internal_pattern) != INTERNAL_SHA256:
        raise RuntimeError("kubetee_redaction: LiteLLM's internal detail pattern has another text than the one expected")
    if inspect.getsource(module.python_redact_string) != SECRET_FUNCTION:
        raise RuntimeError("kubetee_redaction: python_redact_string has another text than expected")
    internal_function: Final = inspect.getsource(module._python_redact_internal_details)
    if hashlib.sha256(internal_function.encode()).hexdigest() != INTERNAL_FUNCTION_SHA256:
        raise RuntimeError("kubetee_redaction: _python_redact_internal_details has another text than expected")


def install(module: Any) -> None:
    """Replace the two patterns of LiteLLM's module; refuse when their text is not the expected one."""
    if isinstance(getattr(module, "_SECRET_RE", None), SteadyPattern):
        return
    assert_placed(module)
    secret: Final = SteadyPattern(module._SECRET_RE, SECRET_OPENINGS)
    internal: Final = SteadyPattern(module._INTERNAL_DETAIL_RE, INTERNAL_OPENINGS)
    _same_as_litellm(secret)
    _same_as_litellm(internal)
    module._SECRET_RE = secret
    module._INTERNAL_DETAIL_RE = internal


def install_on_import() -> None:
    from kubetee_import_hooks import after_import

    after_import(MODULE, install)


def assert_installed() -> None:
    """Raise unless LiteLLM's redaction in this process uses the two patterns of this module."""
    import importlib

    module: Final = importlib.import_module(MODULE)
    for name, openings in (("_SECRET_RE", SECRET_OPENINGS), ("_INTERNAL_DETAIL_RE", INTERNAL_OPENINGS)):
        steady = getattr(module, name, None)
        if not isinstance(steady, SteadyPattern):
            raise RuntimeError(f"kubetee_redaction: {MODULE}.{name} is not installed")
        if tuple(steady._after) != openings:
            raise RuntimeError(f"kubetee_redaction: {MODULE}.{name} answers other alternatives than expected")
        _same_as_litellm(steady)
    assert_placed(module)
    if module.python_redact_string("-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----") != module.REDACTED:
        raise RuntimeError("kubetee_redaction: a key block is not replaced")
