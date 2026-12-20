"""Extension registries: add models, optimizers, resampling strategies and measures.

Every extensible kind of component has one :class:`Registry` (entry-point group in brackets):

* ``behavior.car_following.MODELS``: car-following model classes (``trajflow.car_following``);
* ``fitting.OPTIMIZERS``: optimizer factories (``trajflow.optimizers``);
* ``ml.RESAMPLINGS``: resampling classes (``trajflow.resampling``);
* ``ml.MEASURES``: :class:`~trajflow.ml.Measure` objects (``trajflow.measures``);
* ``behavior.lane_change.DETECTORS``: lane-change detectors (``trajflow.lane_change_detectors``);
* ``behavior.lane_change.LANE_CHANGE_MODELS``: rule-based models (``trajflow.lane_change_models``);
* ``behavior.lane_change.CHOICE_MODELS``: discrete-choice models (``trajflow.choice_models``);
* ``behavior.lane_change.LATERAL_PROFILES``: lateral profile shapes of lane changes
  (``trajflow.lateral_profiles``);
* ``behavior.gap_acceptance.GAP_ESTIMATORS``: critical-gap estimators and acceptance models
  (``trajflow.gap_estimators``);
* ``flow.FD_MODELS``: fundamental-diagram models (``trajflow.fd_models``);
* ``flow.DISTRIBUTIONS``: headway, spacing and speed distributions (``trajflow.distributions``);
* ``flow.WAVE_SPEED_ESTIMATORS``: wave-speed estimators (``trajflow.wave_speed_estimators``);
* ``energy.ENERGY_MODELS``: fuel, energy and emission models (``trajflow.energy_models``);
* ``experiments.ESTIMANDS``: multiverse estimands (``trajflow.estimands``).

A researcher adds a component in two ways, without changing trajflow:

* in a session or script: ``@MODELS.register("mymodel")`` on the class (or
  ``MODELS.register("mymodel", MyModel)``);
* in an own installable package, so that it is found automatically: an entry point in that
  package's ``pyproject.toml``::

      [project.entry-points."trajflow.car_following"]
      mymodel = "mypkg.models:MyModel"

Entry points are loaded lazily, on the first lookup. A plugin that fails to load gives a
:class:`PluginWarning` and is listed in :attr:`Registry.failed`; it never breaks trajflow.
Registration validates the object (structure only); the behavioural conformance checks are in
:mod:`trajflow.testing`. :meth:`Registry.describe` says where each entry comes from (built-in,
registered in the session, or entry point with its distribution and version), and run records
store this, so a result made with a plugin names the plugin's version.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Generic, TypeVar, overload

T = TypeVar("T")

__all__ = ["PluginWarning", "Registry", "registries"]

_ALL: dict[str, Registry[Any]] = {}


class PluginWarning(UserWarning):
    """A plugin could not be loaded or was rejected."""


class Registry(Mapping[str, T], Generic[T]):
    """Named components of one kind, extensible at run time and by entry points.

    Names are case-insensitive (stored in lower case). The registry is a read-only mapping;
    change it with :meth:`register` and :meth:`unregister`.

    Args:
        kind: What it holds (``"car-following model"``, ...).
        group: Entry-point group (``None``: no entry points).
        validate: Called with each new object; raises ``TypeError`` or ``ValueError`` to reject.
    """

    def __init__(self, kind: str, group: str | None = None,
                 validate: Callable[[Any], None] | None = None) -> None:  # fmt: skip
        """Create an empty registry."""
        self.kind, self.group, self._validate = kind, group, validate
        self._items: dict[str, T] = {}
        self._source: dict[str, dict[str, Any]] = {}
        self._loaded = group is None
        #: Entry points that failed: ``{name: error message}``.
        self.failed: dict[str, str] = {}
        _ALL[kind] = self

    # ------------------------------------------------------------------ mapping
    def __getitem__(self, name: str) -> T:
        """The component called ``name``."""
        self._load()
        try:
            return self._items[name.lower()]
        except KeyError:
            raise KeyError(f"unknown {self.kind} {name!r}; known: {sorted(self._items)}"
                           ) from None  # fmt: skip

    def __iter__(self) -> Iterator[str]:
        """Names."""
        self._load()
        return iter(dict(self._items))

    def __len__(self) -> int:
        """Number of components."""
        self._load()
        return len(self._items)

    def __contains__(self, name: object) -> bool:
        """Whether ``name`` is registered."""
        self._load()
        return isinstance(name, str) and name.lower() in self._items

    def __repr__(self) -> str:
        """Kind and names."""
        return f"Registry({self.kind!r}, {sorted(self)})"

    # ------------------------------------------------------------------ changes
    @overload
    def register(self, name: str, obj: T, *, overwrite: bool = ...) -> T: ...

    @overload
    def register(self, name: str | None = ..., obj: None = ..., *,
                 overwrite: bool = ...) -> Callable[[T], T]: ...  # fmt: skip

    def register(self, name: Any = None, obj: Any = None, *, overwrite: bool = False) -> Any:
        """Register ``obj`` as ``name``; without ``obj``, return a decorator.

        ``name`` defaults to the object's ``name`` attribute, else its lower-case class name.

        Raises:
            ValueError: The name is taken (use ``overwrite=True`` to replace it deliberately).
            TypeError, ValueError: The object fails validation.
        """
        if obj is None and name is not None and not isinstance(name, str):
            return self._add(None, name, overwrite, "registered")  # bare decorator
        if obj is None:
            return lambda o: self._add(name, o, overwrite, "registered")
        return self._add(name, obj, overwrite, "registered")

    def unregister(self, name: str) -> T:
        """Remove ``name`` and return its component."""
        self._load()
        self._source.pop(name.lower(), None)
        return self._items.pop(name.lower())

    def source(self, name: str) -> dict[str, Any]:
        """Where ``name`` comes from: ``{"origin": "builtin" | "registered" | "entry point",
        "object": "module.qualname", "distribution": ..., "version": ...}``.
        """  # noqa: D205
        self._load()
        return dict(self._source[name.lower()])

    def describe(self) -> dict[str, Any]:
        """Kind, entry-point group, sources of all entries and failed plugins."""
        self._load()
        return {"kind": self.kind, "group": self.group,
                "entries": {k: dict(v) for k, v in self._source.items()},
                "failed": dict(self.failed)}  # fmt: skip

    def _builtin(self, name: str, obj: T) -> None:
        self._add(name, obj, False, "builtin")

    def _add(self, name: str | None, obj: Any, overwrite: bool, origin: str,
             extra: Mapping[str, Any] | None = None) -> Any:  # fmt: skip
        key = (name or getattr(obj, "name", "") or getattr(obj, "__name__", "")).lower()
        if not key:
            raise ValueError(f"give a name for this {self.kind}")
        if origin == "registered":
            self._load()
        if key in self._items and not overwrite:
            raise ValueError(f"{self.kind} {key!r} is already registered "
                             f"({self._source[key]['object']}); use overwrite=True")  # fmt: skip
        if self._validate is not None:
            self._validate(obj)
        target = obj if isinstance(obj, type) or callable(obj) else type(obj)
        self._items[key] = obj
        self._source[key] = {"origin": origin, "object": f"{getattr(target, '__module__', '?')}."
                             f"{getattr(target, '__qualname__', type(target).__name__)}",
                             **dict(extra or {})}  # fmt: skip
        return obj

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        from importlib.metadata import entry_points

        group = str(self.group)
        groups = [group]
        if group.startswith("trajflow."):  # plugins written for pyssms <= 0.2.0rc1
            groups.append("pyssms." + group[len("trajflow."):])
        primary: set[str] = set()
        for i, g in enumerate(groups):
            for ep in entry_points(group=g):
                if i == 0:
                    primary.add(ep.name.lower())
                elif ep.name.lower() in primary:
                    continue  # the plugin also registers under the new group
                self._load_one(ep)

    def _load_one(self, ep: Any) -> None:
        """Load one entry point; a failure is recorded in ``failed`` and warned."""
        dist = getattr(ep, "dist", None)
        extra = {"entry_point": f"{ep.name} = {ep.value}",
                 "distribution": getattr(dist, "name", None),
                 "version": getattr(dist, "version", None)}  # fmt: skip
        try:
            self._add(ep.name, ep.load(), False, "entry point", extra)
        except Exception as err:  # noqa: BLE001 - a broken plugin must not break trajflow
            self.failed[ep.name] = f"{type(err).__name__}: {err}"
            warnings.warn(f"{self.kind} plugin {ep.name!r} ({ep.value}) not loaded: {err}",
                          PluginWarning, stacklevel=4)  # fmt: skip

    def reload(self) -> None:
        """Look for entry points again (after installing a plugin in a running session)."""
        self._loaded = self.group is None
        self.failed = {}
        self._load()


def registries() -> dict[str, dict[str, Any]]:
    """:meth:`Registry.describe` of every registry (importing the packages that define them)."""
    import trajflow.behavior.car_following  # noqa: F401
    import trajflow.behavior.gap_acceptance  # noqa: F401
    import trajflow.behavior.lane_change  # noqa: F401
    import trajflow.energy  # noqa: F401
    import trajflow.fitting  # noqa: F401
    import trajflow.flow  # noqa: F401
    import trajflow.ml  # noqa: F401

    return {k: r.describe() for k, r in _ALL.items()}
