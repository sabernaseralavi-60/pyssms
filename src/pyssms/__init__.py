"""pyssms: compatibility name of ``trajflow`` (renamed in 0.2.0).

``import pyssms`` and ``import pyssms.<module>`` keep working: every ``pyssms.X`` is the module
``trajflow.X`` itself (same objects, so ``isinstance`` checks, registries and pickles agree).
New code should import ``trajflow``. Plugins registered under the old entry-point groups
(``pyssms.<kind>``) are still loaded, and ``$PYSSMS_DATA_HOME`` is still read.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import warnings
from types import ModuleType
from typing import Any

import trajflow as _trajflow
from trajflow import *  # noqa: F403
from trajflow import __all__ as _all
from trajflow import __version__

__all__ = list(_all) + ["__version__"]

_OLD = "pyssms."
_NEW = "trajflow."


class _AliasLoader(importlib.abc.Loader):
    """Return the already imported ``trajflow`` module and keep its own spec."""

    def __init__(self, target: str) -> None:
        self.target = target
        self._spec: Any = None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        module = importlib.import_module(self.target)
        self._spec = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        module.__spec__ = self._spec  # undo the alias spec set by the import system


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Map ``pyssms.X`` to ``trajflow.X``."""

    def find_spec(self, fullname: str, path: Any = None,
                  target: Any = None) -> importlib.machinery.ModuleSpec | None:  # fmt: skip
        if not fullname.startswith(_OLD):
            return None
        new = _NEW + fullname[len(_OLD):]
        if importlib.util.find_spec(new) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


def _alias_all() -> None:
    """Register every importable ``trajflow`` module under its old name.

    Done eagerly because the import system attaches a module imported by a new name to its
    parent: ``pyssms.ml.benchmark`` would then replace the function ``trajflow.ml.benchmark``
    by the module. Modules whose optional dependencies are missing are left to the finder.
    """
    import pkgutil

    for info in pkgutil.walk_packages(_trajflow.__path__, _NEW, onerror=lambda _: None):
        try:
            module = importlib.import_module(info.name)
        except Exception:  # noqa: BLE001, S112 - optional dependency missing
            continue
        rest = info.name[len(_NEW):]
        sys.modules.setdefault(_OLD + rest, module)
        if "." not in rest and rest not in globals():
            globals()[rest] = module  # pyssms.flow, as trajflow.flow after its import


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
_alias_all()

warnings.warn("pyssms is now trajflow: 'import trajflow' (pyssms stays as an alias)",
              DeprecationWarning, stacklevel=2)  # fmt: skip

