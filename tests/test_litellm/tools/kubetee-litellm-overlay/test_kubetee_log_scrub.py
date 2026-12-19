# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""stdout and stderr carry no exception text once the gateway serves requests.

A provider's error text quotes the request it rejected. Each test puts a unique
marker where a client's value would be (an invalid role, an invalid schema type,
a validation dump's ``input``) and passes only if the marker is nowhere in what
the process writes, while the line still names the exception class, the status
and the model group.

The unit tests push each line shape seen on the production gateway through the
real loggers. The proxy tests run the real proxy app and router against a local
backend that echoes the invalid value in its 400, as vLLM does, and read the
process's stdout and stderr.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
import threading
import traceback
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
OVERLAY = ROOT / "tools" / "kubetee-litellm-overlay"
sys.path.insert(0, str(OVERLAY))

import kubetee_error_text as error_text  # noqa: E402
import kubetee_privacy as privacy  # noqa: E402

privacy.install_on_import()

import httpx  # noqa: E402
import openai  # noqa: E402

import litellm  # noqa: E402
import litellm._logging as litellm_logging  # noqa: E402
from litellm import Router  # noqa: E402
from litellm.proxy import common_request_processing, proxy_server  # noqa: E402

on_one_loop = pytest.mark.asyncio(loop_scope="module")

KT = "moonshotai/kimi-k3.1-pro-tee"
RP = "native-openai/kimi-k3.1-pro-redpill-tee"
DEPLOYMENT = "openai/moonshotai/Kimi-K3.1-Pro"
MASTER_KEY = "sk-unit-test-master"
CALL_ID = "0b4ad3f2-7c1e-4d5a-9f00-3c2b1a0d9e8f"
PLAIN = "%(name)s:%(levelname)s: %(filename)s:%(lineno)s - %(message)s"
# Set to a file path to keep what the proxy tests printed (markers masked), for a pull request's evidence.
SHAPES = Path(os.environ["KUBETEE_LOG_SHAPES"]) if os.environ.get("KUBETEE_LOG_SHAPES") else None


def marker(label: str) -> str:
    return f"KTMARK{label}{uuid.uuid4().hex}"


def validation_dump(value: str) -> str:
    """vLLM's answer to an invalid message role: a multi-line pydantic dump that quotes the input."""
    return (
        "2 validation errors:\n"
        "  {'type': 'literal_error', 'loc': ('body', 'messages', 0, 'ChatCompletionMessageUserParam', 'role'), "
        f"'msg': \"Input should be 'user'\", 'input': '{value}'}}\n"
        "  {'type': 'value_error', 'loc': ('body', 'messages', 0, 'function-after[validate(), GenericParam]', "
        f"'role'), 'msg': 'Value error', 'input': '{value}'}}\n\n"
        "  POST /v1/chat/completions [{'type': 'literal_error', 'input': '" + value + "'}]"
    )


def provider_error(value: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "http://backend.test/v1/chat/completions")
    body = {"error": {"object": "error", "message": validation_dump(value), "type": "BadRequestError", "code": 400}}
    response = httpx.Response(400, json=body, request=request)
    return openai.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)


def mapped_error(value: str, cause: BaseException | None = None) -> litellm.BadRequestError:
    error = litellm.BadRequestError(
        message=f"OpenAIException - {validation_dump(value)}", model=DEPLOYMENT, llm_provider="openai"
    )
    error.__cause__ = cause
    return error


def raised(error: BaseException) -> BaseException:
    """The same exception with a real traceback."""
    try:
        raise error
    except BaseException as caught:  # noqa: BLE001 - returned to the caller
        return caught


@pytest.fixture
def serving():
    """The gateway is serving: the scrub is on. Reset afterwards so other tests see a starting process."""
    privacy._SEEN.clear()
    privacy._KNOWN.reset()
    privacy.mark_serving()
    yield
    privacy._SERVING.clear()
    privacy._SEEN.clear()
    privacy._KNOWN.reset()


@pytest.fixture
def router(monkeypatch):
    configured = Router(
        model_list=[
            {
                "model_name": KT,
                "litellm_params": {"model": DEPLOYMENT, "api_base": "http://127.0.0.1:9/v1", "api_key": "sk-unit"},
                "model_info": {"id": "kubetee-row"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", configured)
    privacy._KNOWN.reset()
    # A request and the app's startup read the names; a log record never does.
    privacy.refresh_known_names(force=True)
    return configured


@contextlib.contextmanager
def lines_of(name: str, formatter: logging.Formatter | None = None):
    """What a handler on logger ``name`` prints, through the logger's own filters."""
    logger = logging.getLogger(name)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(formatter or logging.Formatter(PLAIN))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


# --- the line shapes seen on the production gateway --------------------------------------------


def test_router_attempt_line_keeps_the_model_and_class_and_loses_the_text(serving, router):
    value = marker("role")
    with lines_of("LiteLLM Router") as out:
        litellm_logging.verbose_router_logger.info(
            "%s(model=%s)\x1b[31m Exception %s\x1b[0m", "litellm.acompletion", DEPLOYMENT, str(mapped_error(value))
        )
    text = out.getvalue()
    assert value not in text and "validation errors" not in text
    assert f"litellm.acompletion(model={DEPLOYMENT})" in text
    assert "class=litellm.BadRequestError status=400" in text
    assert text.count("\n") == 1, "a multi-line error text leaves no continuation line"


def test_router_fallback_line_loses_the_text_and_the_cooldown_dump(serving, router):
    value = marker("schema")
    detail = (
        f"litellm.BadRequestError: OpenAIException - Failed to compile json grammar: type {value}\n"
        f"LiteLLM: model group '{KT}' failed with the error above. Fallback to {RP} also failed: "
        f"litellm.BadRequestError: OpenAIException - type {value}"
    )
    with lines_of("LiteLLM Router") as out:
        litellm_logging.verbose_router_logger.error(
            "litellm.router.py::async_function_with_fallbacks() - "
            "Error occurred while trying to do fallbacks - %s\n"
            "Debug Information:\nCooldown Deployments=%s",
            detail,
            [("kubetee-row", {"exception_received": f"type {value}", "status_code": "400"})],
        )
    text = out.getvalue()
    assert value not in text and "json grammar" not in text
    assert "Error occurred while trying to do fallbacks - [withheld]" in text
    assert "Cooldown Deployments=[withheld]" in text
    assert "class=litellm.BadRequestError status=400" in text


def test_proxy_failure_line_names_class_status_provider_group_and_call_id(serving, router, monkeypatch):
    value = marker("role")
    monkeypatch.setattr(litellm, "log_client_error_tracebacks", True)
    error = raised(mapped_error(value, cause=raised(provider_error(value))))
    token = privacy._CALL.set({"model": KT, "litellm_call_id": CALL_ID})
    try:
        with lines_of("LiteLLM Proxy") as out:
            try:
                raise error
            except litellm.BadRequestError as caught:
                common_request_processing.log_llm_api_exception(caught, CALL_ID)
    finally:
        privacy._CALL.reset(token)
    text = out.getvalue()
    assert value not in text and "validation errors" not in text and "Input should be" not in text
    first = text.splitlines()[0]
    assert f"Exception occured - litellm_call_id={CALL_ID} - [withheld]" in first
    for field in (
        "class=litellm.exceptions.BadRequestError",
        "status=400",
        "provider=openai",
        f"model_group={KT}",
        f"litellm_call_id={CALL_ID}",
    ):
        assert field in first, field
    assert "Traceback (most recent call last):" in text
    assert f'File "{__file__}", line ' in text
    assert "openai.BadRequestError: [withheld] status=400" in text
    assert "litellm.exceptions.BadRequestError: [withheld] status=400" in text
    assert "The above exception was the direct cause of the following exception:" in text


def test_a_traceback_from_logger_exception_keeps_frames_and_classes_only(serving):
    value = marker("role")
    with lines_of("LiteLLM") as out:
        try:
            try:
                raise provider_error(value)
            except openai.BadRequestError as inner:
                raise mapped_error(value) from inner
        except litellm.BadRequestError:
            litellm_logging.verbose_logger.exception("call failed")
    text = out.getvalue()
    assert value not in text and "validation errors" not in text
    assert "call failed" in text
    assert text.count("Traceback (most recent call last):") == 2
    assert "raise provider_error(value)" not in text, "source lines are not printed"
    assert all(
        line.startswith(("LiteLLM:", "Traceback", '  File "', "The above", "openai.", "litellm."))
        for line in text.splitlines()
        if line
    ), text


def test_a_message_built_with_an_f_string_is_withheld_whole(serving):
    value = marker("role")
    with lines_of("LiteLLM Proxy") as out:
        try:
            raise ValueError(validation_dump(value))
        except ValueError as error:
            litellm_logging.verbose_proxy_logger.warning(f"Error creating vector store: {error}")
    text = out.getvalue()
    assert value not in text and "validation errors" not in text
    assert "log text withheld" in text and "class=ValueError" in text
    assert text.count("\n") == 1


def test_an_exception_passed_as_the_message_is_withheld(serving):
    value = marker("role")
    with lines_of("LiteLLM") as out:
        litellm_logging.verbose_logger.error(mapped_error(value))
    text = out.getvalue()
    assert value not in text
    assert "[withheld] [kubetee_privacy: class=litellm.exceptions.BadRequestError status=400" in text


def test_a_short_exception_text_is_withheld_too(serving):
    value = "KT" + uuid.uuid4().hex[:5]  # shorter than a remembered piece
    with lines_of("LiteLLM") as out:
        try:
            raise KeyError(value)
        except KeyError as error:
            litellm_logging.verbose_logger.info(f"lookup of {error} did not work")
            litellm_logging.verbose_logger.info("lookup did not work: %s", str(error))
    assert value not in out.getvalue()


def test_text_repeated_after_the_exception_is_gone_is_withheld(serving):
    """A deferred line (the router's fallback summary, a callback) repeats text the scrub saw earlier."""
    value = marker("late")
    error = mapped_error(value)
    with lines_of("LiteLLM") as _:
        litellm_logging.verbose_logger.error("first sight: %s", error)
    with lines_of("kubetee.attestation") as out:
        logging.getLogger("kubetee.attestation").warning("provider said %s", str(error))
        logging.getLogger("kubetee.attestation").warning(f"provider said {validation_dump(value)}")
    text = out.getvalue()
    assert value not in text
    assert "provider said [withheld]" in text and "log text withheld" in text


def test_a_client_chosen_model_name_or_call_id_is_not_printed(serving, router):
    """Only names the gateway configured are printed next to a withheld text."""
    model = marker("model")
    call_id = marker("callid")
    token = privacy._CALL.set({"model": model, "litellm_call_id": call_id})
    try:
        with lines_of("LiteLLM Router") as out:
            litellm_logging.verbose_router_logger.info(
                "%s(model=%s)\x1b[31m Exception %s\x1b[0m", "litellm.acompletion", model, "litellm.NotFoundError: no"
            )
            litellm_logging.verbose_proxy_logger.error("Exception occured - litellm_call_id=%s - %s", call_id, "x")
    finally:
        privacy._CALL.reset(token)
    text = out.getvalue()
    assert model not in text and call_id not in text
    assert "litellm.acompletion(model=[withheld])" in text
    assert "class=litellm.NotFoundError status=404" in text
    assert "model_group=" not in text and "litellm_call_id=" not in text.split("\n")[0]


def test_json_logs_carry_no_exception_text(serving, router):
    value = marker("json")
    with lines_of("LiteLLM Proxy", litellm_logging.JsonFormatter()) as out:
        try:
            raise mapped_error(value)
        except litellm.BadRequestError as error:
            litellm_logging.verbose_proxy_logger.exception(
                "Exception occured - litellm_call_id=%s - %s", CALL_ID, error, extra={"detail": str(error)}
            )
    line = out.getvalue()
    assert value not in line
    assert json.loads(line)["detail"] == "[withheld]"
    assert "class=litellm.exceptions.BadRequestError" in json.loads(line)["message"]
    # The scrub keeps its own bookkeeping off the record: a JSON line gains no field.
    assert not [key for key in json.loads(line) if "kubetee" in key or "scrub" in key]


# --- exceptions nothing caught: Uvicorn, asyncio, threads, the interpreter ---------------------


def test_uvicorn_report_of_an_uncaught_exception_has_no_text(serving):
    value = marker("asgi")
    with lines_of("uvicorn.error") as out:
        logging.getLogger("uvicorn.error").error(
            "Exception in ASGI application\n", exc_info=raised(mapped_error(value))
        )
    text = out.getvalue()
    assert value not in text
    assert "Exception in ASGI application" in text and "class=litellm.exceptions.BadRequestError status=400" in text
    assert "Traceback (most recent call last):" in text and "litellm.exceptions.BadRequestError: [withheld]" in text


@on_one_loop
async def test_asyncio_report_of_an_unretrieved_task_exception_has_no_text(serving):
    value = marker("task")

    async def fail() -> None:
        raise ValueError(f"role {value}")

    with lines_of("asyncio") as out:
        task = asyncio.ensure_future(fail())
        await asyncio.sleep(0.01)
        loop = asyncio.get_running_loop()
        loop.default_exception_handler(
            {"message": "Task exception was never retrieved", "exception": task.exception(), "future": task}
        )
    text = out.getvalue()
    assert value not in text
    assert "Task exception was never retrieved" in text and "ValueError: [withheld]" in text
    assert "future:" not in text, "repr(task) quotes the exception"


def test_sys_excepthook_prints_frames_and_class_only(serving, capsys):
    value = marker("hook")
    error = raised(ValueError(f"role {value}"))
    sys.excepthook(type(error), error, error.__traceback__)
    printed = capsys.readouterr().err
    assert value not in printed
    assert "Traceback (most recent call last):" in printed and "ValueError: [withheld]" in printed


def test_thread_excepthook_prints_frames_and_class_only(serving, capsys):
    value = marker("thread")

    def fail() -> None:
        raise ValueError(f"role {value}")

    worker = threading.Thread(target=fail)
    worker.start()
    worker.join()
    printed = capsys.readouterr().err
    assert value not in printed
    assert "Exception in thread" in printed and "ValueError: [withheld]" in printed


def test_unraisablehook_prints_no_text_and_no_object_repr(serving, capsys):
    value = marker("finalizer")

    class Holder:
        def __repr__(self) -> str:
            return f"<Holder {value}>"

        def __del__(self) -> None:
            raise ValueError(f"role {value}")

    holder = Holder()
    del holder
    printed = capsys.readouterr().err
    assert value not in printed
    assert "ValueError: [withheld]" in printed


def test_traceback_print_exc_and_formatter_print_no_text(serving, capsys):
    value = marker("print")
    try:
        raise ValueError(f"role {value}")
    except ValueError as error:
        traceback.print_exc()
        formatted = logging.Formatter().formatException((type(error), error, error.__traceback__))
    printed = capsys.readouterr().err
    assert value not in printed and value not in formatted
    assert "ValueError: [withheld]" in printed and "ValueError: [withheld]" in formatted


def test_a_formatting_error_does_not_print_the_record(serving, capsys):
    """logging's own error report prints a record's message and arguments."""
    value = marker("handler")
    assert logging.raiseExceptions is False
    with lines_of("kubetee.attestation") as out:
        logging.getLogger("kubetee.attestation").warning("%d items", value)
    assert value not in out.getvalue() + capsys.readouterr().err


# --- what must stay --------------------------------------------------------------------------


def test_before_serving_records_and_tracebacks_are_unchanged(capsys):
    """A failed start keeps its error text: no request has arrived, so nothing can quote one."""
    assert not privacy.is_serving()
    text = f"the config key {marker('startup')} is not valid"
    with lines_of("LiteLLM Proxy") as out:
        try:
            raise ValueError(text)
        except ValueError as error:
            litellm_logging.verbose_proxy_logger.exception("startup failed: %s", error)
            sys.excepthook(type(error), error, error.__traceback__)
    assert out.getvalue().count(text) == 2  # the message and the traceback
    assert text in capsys.readouterr().err


def test_lines_that_are_not_about_a_failure_are_unchanged(serving, router):
    note = marker("note")
    with lines_of("LiteLLM Router") as out:
        litellm_logging.verbose_router_logger.info(
            "%s(model=%s)\x1b[32m 200 OK\x1b[0m", "litellm.acompletion", DEPLOYMENT
        )
        litellm_logging.verbose_router_logger.info("Routing strategy: %s for %s", "simple-shuffle", note)
    text = out.getvalue()
    assert f"litellm.acompletion(model={DEPLOYMENT})" in text and "200 OK" in text
    assert f"Routing strategy: simple-shuffle for {note}" in text
    assert "kubetee_privacy" not in text


def test_overlay_lines_keep_their_own_text(serving):
    """The measured overlay modules' own lines keep their arguments, also at ERROR on a LiteLLM logger."""
    with lines_of("LiteLLM Proxy") as out:
        privacy._warn_once(privacy._REQUEST_FIELD_IGNORED, None, name=f"field_{uuid.uuid4().hex}")
        try:
            raise TimeoutError("backend")
        except TimeoutError as error:
            logging.getLogger("kubetee.attestation").warning("refresh failed (%s); kept", type(error).__name__)
    with lines_of("kubetee.attestation") as attestation:
        logging.getLogger("kubetee.attestation").warning("registry rejected: %s", "chain too short")
    assert "field_" in out.getvalue()
    assert "registry rejected: chain too short" in attestation.getvalue()


def test_an_access_log_record_keeps_its_five_arguments(serving):
    value = marker("path")
    error = mapped_error(value)
    with lines_of("LiteLLM") as _:
        litellm_logging.verbose_logger.error("seen: %s", error)
    record = logging.getLogger("uvicorn.access").makeRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "POST", f"/v1/x?{error}", "1.1", 400),
        None,
    )
    assert isinstance(record.args, tuple) and len(record.args) == 5
    assert record.args[2] == "[withheld]" and record.args[4] == 400
    assert value not in record.getMessage()


def test_a_record_that_cannot_be_scrubbed_is_withheld_whole(serving, monkeypatch):
    value = marker("broken")

    def broken(record: logging.LogRecord) -> bool:
        raise RuntimeError("scrub bug")

    monkeypatch.setattr(privacy, "_scrub_record", broken)
    with lines_of("LiteLLM") as out:
        litellm_logging.verbose_logger.error("failed: %s", value)
    assert value not in out.getvalue()
    assert "log record withheld" in out.getvalue() and "RuntimeError" in out.getvalue()


# --- nothing a log record can wait on -----------------------------------------------------------
#
# A record is created wherever Python runs a finalizer: the collector runs between two bytecodes,
# also inside the scrub and inside a handler's emit. So the scrub holds no lock a record could
# wait for, and reads nothing that has a lock of its own while a record is written.


# Each scenario runs in a process of its own: when the scrub does wait for a lock, the thread that
# holds it never lets go, and every later log call of that process would wait too.
_WAITING = r"""
import asyncio, gc, io, json, logging, os, sys, threading, time, types

sys.path.insert(0, sys.argv[1])
import kubetee_privacy as privacy

privacy.install_log_scrub()
privacy.mark_serving()
scenario = sys.argv[2]
result = {}
reported = io.StringIO()
failing, reports = logging.getLogger("LiteLLM"), logging.getLogger("asyncio")
apart, shared = logging.getLogger("kubetee.test.apart"), logging.getLogger("kubetee.test.shared")
for logger in (failing, apart, shared):
    logger.addHandler(logging.NullHandler())
for logger in (failing, apart, shared, reports):
    logger.propagate = False
reports.addHandler(logging.StreamHandler(reported))


def raised(error):
    try:
        raise error
    except BaseException as caught:
        return caught


def unread_task_failure(text):
    # A finished asyncio task whose exception nobody read, in a cycle: only the collector frees it.
    # When it is freed, asyncio reports it from the task's finalizer: logger.error(..., exc_info=...).
    async def fail():
        raise ValueError(text)

    loop = asyncio.new_event_loop()
    try:
        task = loop.create_task(fail())
        loop.run_until_complete(asyncio.wait([task]))
    finally:
        loop.close()
    cycle = [task]
    cycle.append(cycle)


class LogsWhenFreed:
    # Garbage in a cycle whose finalizer logs an exception, as the task above does.
    def __init__(self, text):
        self.cycle = self
        self.error = raised(ValueError(text))

    def __del__(self):
        reports.error("Task exception was never retrieved", exc_info=(ValueError, self.error, self.error.__traceback__))


def clock_that_runs(inside, action):
    # The scrub's clock; its first reading on the thread named `inside` runs `action` first. The scrub
    # reads the clock in the middle of recording an exception's text, so `action` runs exactly where
    # the collector could run a finalizer.
    armed = [True]

    def monotonic():
        if armed and threading.current_thread().name == inside:
            armed.clear()
            action()
        return time.monotonic()

    return types.SimpleNamespace(monotonic=monotonic, armed=armed)


class HeldTurn:
    # Stands in for the lock that guards a generation turn. Right after the thread named `inside` has
    # taken it, so while it is held, `action` runs: where the collector could run a finalizer. Nothing
    # here depends on what the turn does under the lock, only on the lock being taken at all.
    def __init__(self, lock, inside, action):
        self.lock, self.inside, self.action, self.armed = lock, inside, action, [True]

    def acquire(self, blocking=True, timeout=-1):
        taken = self.lock.acquire(blocking, timeout)
        if taken and self.armed and threading.current_thread().name == self.inside:
            self.armed.clear()
            result["ran_while_held"] = taken
            self.action()
        return taken

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *raised_inside):
        self.release()


def due_turn_that_runs(inside, action):
    seen = privacy._SEEN
    seen._turn_at = 0.0  # the generation is due: the next text recorded turns it
    seen._turning = HeldTurn(seen._turning, inside, action)


def finish(threads, seconds):
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(seconds)
    result["finished"] = not any(thread.is_alive() for thread in threads)
    result["reported"] = reported.getvalue()
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    os._exit(0)  # a thread that waits for ever must not hold up the exit


if scenario == "finalizer":
    inner, outer = sys.argv[3], sys.argv[4]
    gc.collect()
    gc.disable()
    unread_task_failure(inner)
    clock = privacy.time = clock_that_runs("scrub", gc.collect)

    def work():
        try:
            raise ValueError(outer)
        except ValueError:
            failing.error("call failed")
        result["collector_ran_inside"] = not clock.armed
        result["both_texts_kept"] = privacy._SEEN.hit("provider said " + inner) and privacy._SEEN.hit(
            "provider said " + outer
        )

    finish([threading.Thread(target=work, name="scrub", daemon=True)], 20)

if scenario == "pressure":

    def work():
        gc.set_threshold(50)
        for index in range(2000):
            LogsWhenFreed(f"provider said: invalid role 'wizard' in messages[0] {index} " * 3)
            try:
                raise RuntimeError(f"upstream error text number {index} " * 40)
            except RuntimeError:
                failing.error("call failed")
        gc.set_threshold(700)

    finish([threading.Thread(target=work, name="pressure", daemon=True)], 60)

if scenario == "threads":
    in_emit, in_scrub = threading.Event(), threading.Event()

    class Emit(logging.Handler):
        def emit(self, record):  # runs under this handler's lock
            if threading.current_thread().name != "handler":
                return
            in_emit.set()
            in_scrub.wait(10)
            apart.error("freed inside emit", exc_info=raised(ValueError(sys.argv[3])))

    def logs_to_the_handler():
        in_emit.wait(10)
        in_scrub.set()
        result["met"] = in_emit.is_set()
        shared.error("freed inside the scrub")  # needs the handler's lock, which the other thread holds

    shared.addHandler(Emit())
    privacy.time = clock_that_runs("scrub", logs_to_the_handler)
    finish(
        [
            threading.Thread(target=lambda: shared.warning("a line"), name="handler", daemon=True),
            threading.Thread(
                target=lambda: apart.error("call failed", exc_info=raised(ValueError(sys.argv[4]))),
                name="scrub",
                daemon=True,
            ),
        ],
        20,
    )

if scenario == "turn":
    inner, outer = sys.argv[3], sys.argv[4]
    gc.collect()
    gc.disable()
    unread_task_failure(inner)
    due_turn_that_runs("scrub", gc.collect)

    def work():
        try:
            raise ValueError(outer)
        except ValueError:
            failing.error("call failed")
        result["both_texts_kept"] = privacy._SEEN.hit("provider said " + inner) and privacy._SEEN.hit(
            "provider said " + outer
        )

    finish([threading.Thread(target=work, name="scrub", daemon=True)], 20)

if scenario == "turn-threads":
    in_emit, in_turn = threading.Event(), threading.Event()

    class Emit(logging.Handler):
        def emit(self, record):  # runs under this handler's lock
            if threading.current_thread().name != "handler":
                return
            in_emit.set()
            in_turn.wait(10)
            # Recording this text finds the turn due and under way in the other thread.
            apart.error("freed inside emit", exc_info=raised(ValueError(sys.argv[3])))

    def logs_to_the_handler():
        in_emit.wait(10)
        in_turn.set()
        result["met"] = in_emit.is_set()
        shared.error("freed inside the turn")  # needs the handler's lock, which the other thread holds

    shared.addHandler(Emit())
    due_turn_that_runs("scrub", logs_to_the_handler)

    def work():
        apart.error("call failed", exc_info=raised(ValueError(sys.argv[4])))
        result["both_texts_kept"] = privacy._SEEN.hit("provider said " + sys.argv[3]) and privacy._SEEN.hit(
            "provider said " + sys.argv[4]
        )

    finish(
        [
            threading.Thread(target=lambda: shared.warning("a line"), name="handler", daemon=True),
            threading.Thread(target=work, name="scrub", daemon=True),
        ],
        20,
    )
"""


def _waiting(scenario: str, *texts: str) -> dict[str, object]:
    done = subprocess.run(  # noqa: S603 - this interpreter, the script above
        [sys.executable, "-c", _WAITING, str(OVERLAY), scenario, *texts],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_finalizer_that_logs_an_exception_inside_the_scrub_does_not_block():
    """The scrub is recording one exception's text when the collector frees a task that logs another."""
    inner = f"invalid role {marker('gc')} in messages[0] " * 3
    outer = f"unsupported schema type {marker('outer')} " * 3
    result = _waiting("finalizer", inner, outer)
    assert result["finished"], "the scrub waits for a lock that its own thread holds"
    assert result["collector_ran_inside"], "the collector did not run inside the scrub: the test proves nothing"
    assert "Task exception was never retrieved" in result["reported"]
    assert "ValueError: [withheld]" in result["reported"] and "KTMARK" not in result["reported"]
    # Neither text was lost: a later line that repeats either one is still withheld.
    assert result["both_texts_kept"]


def test_finalizers_that_log_under_collector_pressure_do_not_block():
    """The same without choosing the moment: the collector runs every few allocations, 2000 failing calls."""
    result = _waiting("pressure")
    assert result["finished"], "the scrub waits for a lock that its own thread holds"
    assert "KTMARK" not in result["reported"] and "wizard" not in result["reported"]


def test_a_thread_inside_the_scrub_and_a_thread_inside_a_handler_do_not_wait_for_each_other():
    """One thread logs from inside the scrub, another from inside a handler's emit, under the handler's lock.

    With any lock held across the scrub (a re-entrant one too), the first holds it and waits for the
    handler while the second holds the handler and waits for it.
    """
    result = _waiting("threads", f"schema type {marker('emit')} " * 3, f"role {marker('scrub')} " * 3)
    assert result.get("met"), "the two threads never met: the test proves nothing"
    assert result["finished"], "each thread waits for a lock the other holds"


def test_a_finalizer_that_logs_an_exception_during_a_generation_turn_does_not_block():
    """The one lock left guards a generation turn. A finalizer that logs while it is held must not wait for it.

    The memory of seen text is due for a turn; right after the turn's lock is taken, the collector frees
    a task that logs an exception, on the same thread. Recording that text finds the turn due too.
    """
    inner = f"invalid role {marker('turn')} in messages[0] " * 3
    outer = f"unsupported schema type {marker('outer')} " * 3
    result = _waiting("turn", inner, outer)
    assert result.get("ran_while_held"), "nothing ran while the turn's lock was held: the test proves nothing"
    assert result["finished"], "a record waits for the turn's lock, which its own thread holds"
    assert "Task exception was never retrieved" in result["reported"] and "KTMARK" not in result["reported"]
    # The text recorded during the turn went to the generation that was kept.
    assert result["both_texts_kept"]


def test_a_thread_in_a_generation_turn_and_a_thread_inside_a_handler_do_not_wait_for_each_other():
    """One thread logs while it holds the turn's lock; another, inside a handler's emit, records a text.

    If recording a text waited for the turn, the first thread would hold the turn and wait for the
    handler while the second holds the handler and waits for the turn.
    """
    result = _waiting("turn-threads", f"schema type {marker('emit')} " * 3, f"role {marker('scrub')} " * 3)
    assert result.get("ran_while_held"), "nothing ran while the turn's lock was held: the test proves nothing"
    assert result.get("met"), "the two threads never met: the test proves nothing"
    assert result["finished"], "each thread waits for a lock the other holds"
    assert result["both_texts_kept"]


def test_writing_a_record_never_reads_the_router(serving, monkeypatch):
    """The router's registry has a lock of its own; a record uses the names read at the last request."""

    class View:
        def names(self) -> list[str]:
            return [KT]

        def deployments(self) -> list[dict[str, object]]:
            return [{"model_name": KT, "litellm_params": {"model": DEPLOYMENT}, "model_info": {"id": "kubetee-row"}}]

    class CountingRouter:
        reads = 0

        def registry(self) -> View:
            CountingRouter.reads += 1
            return View()

    def failing_line() -> str:
        with lines_of("LiteLLM Router") as out:
            litellm_logging.verbose_router_logger.info(
                "%s(model=%s) Exception %s", "litellm.acompletion", DEPLOYMENT, "litellm.NotFoundError: no"
            )
        return out.getvalue()

    monkeypatch.setattr(proxy_server, "llm_router", CountingRouter())
    privacy._KNOWN.reset()
    assert "litellm.acompletion(model=[withheld])" in failing_line()
    assert CountingRouter.reads == 0
    privacy.refresh_known_names()
    assert CountingRouter.reads == 1
    assert f"litellm.acompletion(model={DEPLOYMENT})" in failing_line()
    assert CountingRouter.reads == 1


def test_a_router_that_cannot_be_read_keeps_the_last_names(serving, router, monkeypatch):
    class Broken:
        def registry(self) -> object:
            raise RuntimeError("registry busy")

    monkeypatch.setattr(proxy_server, "llm_router", Broken())
    privacy.refresh_known_names(force=True)
    assert privacy._KNOWN.name(DEPLOYMENT) and privacy._KNOWN.model_group(KT)


def test_a_name_check_does_not_import_a_lazy_litellm_attribute(monkeypatch):
    """``getattr(litellm, name)`` imports a lazy attribute: not while a record is written."""
    asked: list[str] = []

    def lazy(name: str) -> object:
        asked.append(name)
        return print

    monkeypatch.setattr(litellm, "__getattr__", lazy, raising=False)
    assert not privacy._KNOWN.name("litellm.kubetee_not_loaded_yet")
    assert asked == []
    assert privacy._KNOWN.name("litellm.acompletion")


def test_seen_text_survives_a_new_generation_and_expires_after_two_minutes(monkeypatch):
    seen = privacy._SeenExceptionText()
    now = [1000.0]
    monkeypatch.setattr(privacy, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    first = f"first text {marker('first')} " * 2
    seen.add(first)
    now[0] += 119.0
    assert seen.hit(first)
    now[0] += 2.0  # the first generation is two minutes old: the next text starts a new one
    second = f"second text {marker('second')} " * 2
    seen.add(second)
    assert not seen.hit(first), "a text is matched for two minutes"
    now[0] += 100.0
    assert seen.hit(second)
    # A full generation turns too; what it held is kept for one more.
    for index in range(privacy._SEEN_PIECES_MAX // 2 + 1):
        seen.add(f"{index:024d}{index:023d}x")  # two pieces nothing else holds
    assert seen._old_pieces, "the generation did not turn: the test proves nothing"
    assert seen.hit(second)
    assert len(seen._pieces) + len(seen._old_pieces) <= 2 * privacy._SEEN_PIECES_MAX + 8


# --- with kubetee_error_text: its operator line keeps the gateway's own names ---------------------


def test_the_error_text_line_keeps_configured_names_next_to_a_seen_exception(serving, router):
    """``kubetee_error_text`` logs what it rewrote. Its arguments are the gateway's own identifiers.

    The provider's text names the deployment's model and the model group, so both repeat a piece of
    an exception the scrub has seen. A configured name is still printed: it is the gateway's name,
    not the client's text.
    """
    value = marker("rewrite")
    original = f"{DEPLOYMENT} does not accept role '{value}'. Received Model Group={KT}"
    with lines_of("LiteLLM") as _:
        litellm_logging.verbose_logger.error("first sight: %s", raised(ValueError(original)))
        litellm_logging.verbose_logger.error("first sight: %s", raised(ValueError(f"{KT} failed: {value}")))
    assert privacy._SEEN.hit(DEPLOYMENT) and privacy._SEEN.hit(KT)
    context = error_text._Context("/v1/chat/completions", 400, CALL_ID, DEPLOYMENT, KT, "kubetee-row")
    with lines_of("LiteLLM Proxy") as out:
        error_text._log_rewrite(original, {"type": "invalid_request_error", "code": "400"}, context)
    line = out.getvalue()
    assert value not in line
    for field in (
        f"request_id={CALL_ID}",
        "status=400",
        "model_id=kubetee-row",
        f"backend_model={DEPLOYMENT}",
        f"model_group={KT}",
    ):
        assert field in line, field
    assert "[withheld]" not in line


def test_the_error_text_line_withholds_a_name_the_gateway_did_not_configure(serving, router):
    """The same line with a model name that is in no deployment: it repeats seen exception text and goes."""
    value = marker("rewrite")
    unknown = "openai/some-model-no-deployment-has"
    original = f"{unknown} does not accept role '{value}'"
    with lines_of("LiteLLM") as _:
        litellm_logging.verbose_logger.error("first sight: %s", raised(ValueError(original)))
    context = error_text._Context("/v1/chat/completions", 400, CALL_ID, unknown, KT, "kubetee-row")
    with lines_of("LiteLLM Proxy") as out:
        error_text._log_rewrite(original, {"type": "invalid_request_error", "code": "400"}, context)
    line = out.getvalue()
    assert value not in line and unknown not in line
    assert "backend_model=[withheld]" in line
    # The row id is the key to find the deployment by.
    assert "model_id=kubetee-row" in line and f"model_group={KT}" in line and f"request_id={CALL_ID}" in line


# --- installation ----------------------------------------------------------------------------


def test_the_scrub_is_installed_and_listed():
    privacy.assert_installed()
    assert "stdout-exception-text" in {invariant.id for invariant in privacy.INVARIANTS}
    for name in privacy.LITELLM_LOGGERS:
        assert privacy._SCRUB in logging.getLogger(name).filters
    assert privacy._SCRUB in litellm_logging.handler.filters
    assert privacy._is_marked(logging.getLogRecordFactory())
    privacy.install_log_scrub()  # idempotent
    assert logging.getLogger("LiteLLM").filters.count(privacy._SCRUB) == 1


@on_one_loop
async def test_asgi_startup_marks_the_process_as_serving():
    assert privacy._is_marked(proxy_server.app.router.lifespan_context)

    class App:
        def __init__(self) -> None:
            self.router = self

        @contextlib.asynccontextmanager
        async def lifespan_context(self, app):
            assert not privacy.is_serving(), "startup runs before the scrub is on"
            yield {"ready": True}

    class Module:
        app = App()

    privacy._SERVING.clear()
    privacy._KNOWN.reset()
    privacy.install_serving_signal(Module)
    try:
        async with Module.app.router.lifespan_context(Module.app) as state:
            assert state == {"ready": True}
            assert privacy.is_serving()
            # The configured names are read here, once, not when a record is written.
            assert privacy._KNOWN.name("openai")
    finally:
        privacy._SERVING.clear()
        privacy._KNOWN.reset()


def test_json_mode_cannot_put_back_printers_that_log_the_text(serving, capsys):
    value = marker("jsonhook")
    litellm_logging._setup_json_exception_handlers(litellm_logging.JsonFormatter())
    assert privacy._is_marked(sys.excepthook)
    error = raised(ValueError(f"role {value}"))
    sys.excepthook(type(error), error, error.__traceback__)
    assert value not in capsys.readouterr().err


# --- the real proxy and router against a backend that echoes the invalid value -------------------


class EchoBackend:
    """An OpenAI-compatible backend that rejects an unknown role or schema type and quotes it, as vLLM does."""

    def __init__(self) -> None:
        self.posts = 0
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # http.server's name
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                backend.posts += 1
                roles = [message.get("role") for message in body.get("messages", [])]
                bad_role = next((role for role in roles if role not in ("system", "user", "assistant", "tool")), None)
                schema = ((body.get("response_format") or {}).get("json_schema") or {}).get("schema") or {}
                if bad_role is not None:
                    status, answer = (
                        400,
                        {
                            "error": {
                                "object": "error",
                                "message": validation_dump(bad_role),
                                "type": "BadRequestError",
                                "param": None,
                                "code": 400,
                            }
                        },
                    )
                elif schema.get("type") not in (None, "object", "string"):
                    status, answer = (
                        400,
                        {
                            "error": {
                                "object": "error",
                                "type": "BadRequestError",
                                "code": 400,
                                "message": "Failed to compile json grammar: [21:10:58] "
                                f"json_schema_converter.cc:1105: Unsupported type "
                                f'"{schema["type"]}"',
                            }
                        },
                    )
                else:
                    status, answer = (
                        200,
                        {
                            "id": "c",
                            "object": "chat.completion",
                            "created": 0,
                            "model": "kimi",
                            "choices": [
                                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
                            ],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                        },
                    )
                payload = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def api_base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gateway(monkeypatch):
    primary, fallback = EchoBackend(), EchoBackend()

    def row(name: str, row_id: str, backend: EchoBackend) -> dict:
        return {
            "model_name": name,
            "litellm_params": {
                "model": DEPLOYMENT,
                "api_base": backend.api_base,
                "api_key": "sk-unit-test-backend",
                "num_retries": 0,
            },
            "model_info": {"id": row_id},
        }

    configured = Router(
        model_list=[row(KT, "kubetee-row", primary), row(RP, "redpill-row", fallback)],
        fallbacks=[{KT: [RP]}],
        num_retries=0,
        allowed_fails=1000,
        cooldown_time=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", configured)
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(litellm, "num_retries", 0)
    levels = {name: logging.getLogger(name).level for name in privacy.LITELLM_LOGGERS}
    for name in levels:
        logging.getLogger(name).setLevel(logging.DEBUG)
    privacy._KNOWN.reset()
    yield primary, fallback
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)
    primary.close()
    fallback.close()


async def post_chat(body: dict) -> tuple[int, str]:
    transport = httpx.ASGITransport(app=proxy_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test", timeout=30) as client:
        response = await client.post(
            "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {MASTER_KEY}"}
        )
        return response.status_code, response.text


def role_request(value: str) -> dict:
    return {"model": KT, "max_tokens": 8, "messages": [{"role": value, "content": "hi"}]}


def schema_request(value: str) -> dict:
    return {
        "model": KT,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": value}}},
    }


async def failing_calls() -> tuple[str, str, list[tuple[int, str]]]:
    role, schema = marker("role"), marker("schema")
    answers = [await post_chat(role_request(role)), await post_chat(schema_request(schema))]
    await asyncio.sleep(0.3)  # deferred router lines and failure callbacks
    return role, schema, answers


@on_one_loop
async def test_two_failing_calls_leave_no_marker_on_stdout_or_stderr(gateway, serving, capfd):
    primary, fallback = gateway
    capfd.readouterr()
    role, schema, answers = await failing_calls()
    captured = capfd.readouterr()
    printed = captured.out + captured.err
    assert [status for status, _ in answers] == [400, 400], answers
    assert primary.posts >= 2 and fallback.posts >= 2, "both backends answered with the echo"
    # What the client receives is not this module's subject: it still carries the provider's text.
    assert role in answers[0][1] and schema in answers[1][1]
    assert role not in printed and schema not in printed, _shapes(printed, role, schema)
    for leaked in ("validation errors", "Input should be", "json grammar", "json_schema_converter"):
        assert leaked not in printed, _shapes(printed, leaked)
    # Operators still see that the call failed, which model group, which class and status.
    failures = [line for line in printed.splitlines() if "kubetee_privacy:" in line]
    assert any(
        "Exception occured - litellm_call_id=" in line
        and "class=litellm.exceptions.BadRequestError" in line
        and "status=400" in line
        and "provider=openai" in line
        and f"model_group={KT}" in line
        for line in failures
    ), "\n".join(failures)
    assert any(f"litellm.acompletion(model={DEPLOYMENT})" in line and "status=400" in line for line in failures)
    assert "Error occurred while trying to do fallbacks - [withheld]" in printed
    if SHAPES is not None:
        SHAPES.write_text(_masked(printed, role, schema))


class _NeverServing:
    """Stands in for the serving flag: the process stays in its startup phase, so nothing is scrubbed."""

    def set(self) -> None:
        pass

    def clear(self) -> None:
        pass

    def is_set(self) -> bool:
        return False


@on_one_loop
async def test_without_the_scrub_the_same_calls_print_the_markers(gateway, capfd, monkeypatch):
    """The control: the same calls with the scrub held off leak on every shape, so the test above can fail."""
    monkeypatch.setattr(privacy, "_SERVING", _NeverServing())
    capfd.readouterr()
    role, schema, answers = await failing_calls()
    captured = capfd.readouterr()
    printed = captured.out + captured.err
    assert [status for status, _ in answers] == [400, 400]
    held = [line for line in printed.splitlines() if role in line or schema in line]
    assert len(held) >= 8, _shapes(printed, role, schema)
    if SHAPES is not None:
        SHAPES.with_suffix(".before.txt").write_text(f"{len(held)} marker lines\n" + _masked(printed, role, schema))
    for shape in (
        "Exception occured - litellm_call_id=",
        "Error occurred while trying to do fallbacks - ",
        ") Exception litellm.BadRequestError",
        "failed with the error above. Fallback to",
        "'input': '",
    ):
        assert any(shape in line for line in held), shape


@on_one_loop
async def test_a_successful_call_prints_no_failure_fields(gateway, serving, capfd):
    capfd.readouterr()
    status, body = await post_chat({"model": KT, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
    await asyncio.sleep(0.2)
    captured = capfd.readouterr()
    assert status == 200, body
    assert "kubetee_privacy:" not in captured.out + captured.err
    assert "200 OK" in captured.out + captured.err


def _masked(printed: str, *values: str) -> str:
    for value in values:
        printed = printed.replace(value, "<MARKER>")
    return printed


def _shapes(printed: str, *values: str) -> str:
    """The lines that hold a marker, with the marker masked, for a failing assertion's message."""
    held = [line for line in printed.splitlines() if any(value in line for value in values)]
    for value in values:
        held = [line.replace(value, "<MARKER>") for line in held]
    return f"{len(held)} lines hold a marker:\n" + "\n".join(line[:200] for line in held[:40])
