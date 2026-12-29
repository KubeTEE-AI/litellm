# SPDX-License-Identifier: PolyForm-Shield-1.0.0
# Copyright (c) 2026 KubeTEE AI LTD
"""Run callbacks on a module right after it executes, before any importer binds its names.

Shared by the overlay's import-time patches (kubetee_code_guard,
kubetee_metrics_auth, kubetee_privacy, kubetee_client_tls, ...). sitecustomize
installs them at interpreter start, so the finder sits in front of the path
finders before LiteLLM imports anything. Several overlay modules may patch the
same LiteLLM module: one finder per module name holds every callback and runs
them in the order they were registered. Every callback runs even when an
earlier one raises; the first error is raised once all have run, so the import
still fails as it did, and one module's failed patch does not leave another
module's patch out.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from collections.abc import Callable
from typing import Any


class _AfterImport(importlib.abc.MetaPathFinder):
    def __init__(self, module_name: str, callback: Callable[[Any], object]) -> None:
        self.module_name = module_name
        self.callbacks = [callback]

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.module_name:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        execute = loader.exec_module
        finder = self

        def exec_module(module: Any) -> None:
            execute(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)
            failures: list[BaseException] = []
            for callback in finder.callbacks:
                try:
                    callback(module)
                except Exception as failure:  # noqa: BLE001  # raised below, after the other patches ran
                    failures.append(failure)
            if failures:
                raise failures[0]

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


class _AfterHooks(importlib.abc.MetaPathFinder):
    """Runs one callback after the module and every hook on it that is further back in ``sys.meta_path``."""

    def __init__(self, module_name: str, callback: Callable[[Any], object]) -> None:
        self.module_name = module_name
        self.callback = callback

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.module_name:
            return None
        finders = list(sys.meta_path)
        for finder in finders[finders.index(self) + 1:] if self in finders else finders:
            find_spec = getattr(finder, "find_spec", None)
            spec = None if find_spec is None else find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None:
            return None
        loader = spec.loader
        execute = loader.exec_module

        def exec_module(module: Any) -> None:
            execute(module)
            if self in sys.meta_path:
                sys.meta_path.remove(self)
            self.callback(module)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def after_import_and_hooks(module_name: str, callback: Callable[[Any], object]) -> None:
    """As ``after_import``, but after every hook on ``module_name`` registered before this one, of any overlay module."""
    module = sys.modules.get(module_name)
    if module is not None:
        callback(module)
        return
    sys.meta_path.insert(0, _AfterHooks(module_name, callback))


def after_import(module_name: str, callback: Callable[[Any], object]) -> None:
    """Call ``callback(module)`` now if ``module_name`` is loaded, else right after it executes."""
    module = sys.modules.get(module_name)
    if module is not None:
        callback(module)
        return
    for finder in sys.meta_path:
        if isinstance(finder, _AfterImport) and finder.module_name == module_name:
            if callback not in finder.callbacks:
                finder.callbacks.append(callback)
            return
    sys.meta_path.insert(0, _AfterImport(module_name, callback))
