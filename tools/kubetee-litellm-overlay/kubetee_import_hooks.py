"""Run a callback on a module right after it executes, before any importer binds its names.

Shared by the overlay's import-time patches (kubetee_code_guard,
kubetee_metrics_auth). sitecustomize installs them at interpreter start, so
the finder sits in front of the path finders before LiteLLM imports anything.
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
        self.callback = callback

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
            finder.callback(module)

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def after_import(module_name: str, callback: Callable[[Any], object]) -> None:
    """Call ``callback(module)`` now if ``module_name`` is loaded, else right after it executes."""
    module = sys.modules.get(module_name)
    if module is not None:
        callback(module)
        return
    if not any(isinstance(finder, _AfterImport) and finder.module_name == module_name for finder in sys.meta_path):
        sys.meta_path.insert(0, _AfterImport(module_name, callback))
