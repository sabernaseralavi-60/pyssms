r"""Common interface of the car-following models: parameters, leader input, simulation.

Quantities (SI units throughout; one lane, one direction):

* ``x``: position of the follower's **front** along the lane (m), increasing in the direction
  of travel;
* ``x_rear``: position of the leader's **rear** (m), in the same coordinate;
* ``gap = x_rear - x``: clear bumper-to-bumper distance (m), the ``gap`` of
  :mod:`trajflow.following` and :mod:`trajflow.ssm1d`;
* ``v``, ``v_lead``: speeds (m/s, ``>= 0``); the approach rate is ``v - v_lead`` (positive when
  closing in);
* ``a``: follower acceleration (m/s^2, negative = braking).

A simulation runs the follower against an **observed** leader on the leader's regular time grid
(:class:`LeaderInput`), from an initial position and speed, and returns a :class:`Simulation`
whose values are all *simulated* (``provenance = "simulated"``). Models of the acceleration type
are integrated with an explicit scheme:

* ``"ballistic"`` (default; Treiber and Kanagaraj, 2015): ``v' = max(v + a dt, 0)``,
  ``x' = x + v dt + a dt^2 / 2``, or ``x' = x - v^2 / (2 a)`` when the follower stops within the
  step;
* ``"euler"``: ``x' = x + v dt``, ``v' = max(v + a dt, 0)``.

Speeds never become negative. The simulation does not stop when the follower runs into the
leader: the first time with ``gap <= 0`` is recorded (``collided``, ``t_collision``), and
acceleration models are then evaluated with the gap floored at ``GAP_FLOOR`` so that they stay
finite. Models with a native discrete update (Gipps, Newell) override :meth:`simulate` and say
how.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = [
    "GAP_FLOOR",
    "validate_model_class",
    "SCHEMES",
    "CarFollowingModel",
    "LeaderInput",
    "Param",
    "Simulation",
]

#: Smallest gap (m) used to evaluate an acceleration model after a collision.
GAP_FLOOR = 1e-3
#: Integration schemes of acceleration models.
SCHEMES = ("ballistic", "euler")


@dataclass(frozen=True)
class Param(Describable):
    """One model parameter.

    Attributes:
        name: Name used in parameter dictionaries.
        unit: SI unit (``"-"`` for dimensionless).
        default: Illustrative default from the model's reference (not a calibrated value).
        lower: Lower bound of the admissible (search) range.
        upper: Upper bound of the admissible (search) range.
        description: Meaning of the parameter.
    """

    name: str
    unit: str
    default: float
    lower: float
    upper: float
    description: str


def _arr(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


@dataclass(frozen=True)
class LeaderInput(Describable):
    """Observed leader on a regular time grid, in the follower's lane coordinate.

    Attributes:
        t: Time (s), strictly increasing with a constant step (relative tolerance 1e-6).
        x_rear: Position of the leader's rear (m).
        v: Leader speed (m/s).
    """

    t: FloatArray
    x_rear: FloatArray
    v: FloatArray

    def __post_init__(self) -> None:
        """Check shapes, finiteness and the regular grid."""
        t, x, v = _arr(self.t), _arr(self.x_rear), _arr(self.v)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "x_rear", x)
        object.__setattr__(self, "v", v)
        if t.ndim != 1 or t.size < 2 or x.shape != t.shape or v.shape != t.shape:
            raise ValueError("t, x_rear and v must be 1-D arrays of the same length >= 2")
        if not (np.isfinite(t).all() and np.isfinite(x).all() and np.isfinite(v).all()):
            raise ValueError("leader input contains NaN or infinite values")
        d = np.diff(t)
        if d.min() <= 0 or np.abs(d - d[0]).max() > 1e-6 * d[0]:
            raise ValueError("t must be a regular, strictly increasing grid")

    @property
    def dt(self) -> float:
        """Time step (s)."""
        return float(self.t[1] - self.t[0])

    def at(self, times: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Leader rear position and speed at ``times`` by linear interpolation.

        Before the first sample the leader is extrapolated backwards at its first speed; after
        the last sample, forwards at its last speed (documented boundary assumption).
        """
        q = _arr(times)
        x = np.interp(q, self.t, self.x_rear)
        v = np.interp(q, self.t, self.v)
        lo, hi = q < self.t[0], q > self.t[-1]
        x = np.where(lo, self.x_rear[0] + self.v[0] * (q - self.t[0]), x)
        x = np.where(hi, self.x_rear[-1] + self.v[-1] * (q - self.t[-1]), x)
        v = np.where(lo, self.v[0], np.where(hi, self.v[-1], v))
        return x, v


@dataclass(frozen=True)
class Simulation(Describable):
    """Simulated follower on the leader's grid.

    Attributes:
        t: Time (s), the leader's grid.
        x: Follower front position (m).
        v: Follower speed (m/s).
        a: Follower acceleration applied from each sample to the next (m/s^2; the last value
            repeats the one before).
        gap: ``leader.x_rear - x`` (m).
        model: Model name.
        params: Parameters used (complete, with defaults filled in).
        scheme: Update scheme (``"ballistic"``, ``"euler"`` or the model's native one).
        collided: Whether ``gap <= 0`` occurred.
        t_collision: First time with ``gap <= 0`` (s), NaN if none.
        provenance: Always ``"simulated"``.
    """

    t: FloatArray
    x: FloatArray
    v: FloatArray
    a: FloatArray
    gap: FloatArray
    model: str
    params: Mapping[str, float]
    scheme: str
    collided: bool
    t_collision: float
    provenance: str = field(default="simulated")


def _finish(model: str, params: Mapping[str, float], scheme: str, leader: LeaderInput,
            x: FloatArray, v: FloatArray, a: FloatArray) -> Simulation:  # fmt: skip
    gap = leader.x_rear - x
    hit = np.flatnonzero(gap <= 0)
    return Simulation(leader.t, x, v, a, gap, model, dict(params), scheme, bool(hit.size),
                      float(leader.t[hit[0]]) if hit.size else float("nan"))  # fmt: skip


class CarFollowingModel:
    """Base class: parameter schema, parameter checks and simulation against a leader.

    Subclasses set ``name``, ``reference`` and ``params`` and implement :meth:`acceleration`
    (acceleration models) or override :meth:`simulate` (models with a native discrete update).
    """

    name: ClassVar[str] = ""
    reference: ClassVar[str] = ""
    params: ClassVar[tuple[Param, ...]] = ()
    #: ``"acceleration"`` (integrated by a scheme of :data:`SCHEMES`) or ``"map"`` (native step).
    update: ClassVar[str] = "acceleration"

    def __repr__(self) -> str:
        """Model name."""
        return f"{type(self).__name__}()"

    @classmethod
    def param_names(cls) -> tuple[str, ...]:
        """Parameter names in schema order."""
        return tuple(p.name for p in cls.params)

    @classmethod
    def defaults(cls) -> dict[str, float]:
        """Default parameters."""
        return {p.name: p.default for p in cls.params}

    @classmethod
    def bounds(cls) -> dict[str, tuple[float, float]]:
        """``{name: (lower, upper)}``."""
        return {p.name: (p.lower, p.upper) for p in cls.params}

    @classmethod
    def check(cls, params: Mapping[str, float] | None = None) -> dict[str, float]:
        """Complete ``params`` with the defaults and check names and bounds.

        Raises:
            KeyError: An unknown parameter name.
            ValueError: A value that is not finite or lies outside its bounds.
        """
        given = dict(params or {})
        unknown = sorted(set(given) - set(cls.param_names()))
        if unknown:
            raise KeyError(f"{cls.name}: unknown parameters {unknown}; known: {cls.param_names()}")
        out = {**cls.defaults(), **{k: float(v) for k, v in given.items()}}
        for p in cls.params:
            val = out[p.name]
            if not (np.isfinite(val) and p.lower <= val <= p.upper):
                raise ValueError(f"{cls.name}: {p.name} = {val} outside [{p.lower}, {p.upper}]")
        return out

    def acceleration(
        self, gap: ArrayLike, v: ArrayLike, v_lead: ArrayLike,
        params: Mapping[str, float] | None = None,
    ) -> FloatArray:  # fmt: skip
        """Follower acceleration (m/s^2) for gap (m), own speed and leader speed (m/s).

        Vectorised over equal-shaped arrays; ``params`` are completed and checked first.
        Raises :class:`NotImplementedError` for models without an acceleration form.
        """
        return self._acceleration(_arr(gap), _arr(v), _arr(v_lead), self.check(params))

    def _acceleration(
        self, gap: FloatArray, v: FloatArray, v_lead: FloatArray, p: Mapping[str, float]
    ) -> FloatArray:
        """Acceleration with checked parameters (subclasses of the acceleration type)."""
        raise NotImplementedError(f"{self.name} has no acceleration form; use simulate()")

    def simulate(
        self,
        leader: LeaderInput,
        x0: float,
        v0: float,
        params: Mapping[str, float] | None = None,
        scheme: str = "ballistic",
    ) -> Simulation:
        """Run the follower against ``leader`` from ``x0`` (front, m) and ``v0`` (m/s).

        Args:
            leader: Observed leader (its grid is the simulation grid).
            x0: Initial follower front position, in the leader's coordinate.
            v0: Initial follower speed (``>= 0``).
            params: Model parameters (defaults filled in; see :meth:`check`).
            scheme: ``"ballistic"`` or ``"euler"`` (acceleration models).
        """
        p = self.check(params)
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        if v0 < 0:
            raise ValueError("v0 must be >= 0")
        n, dt = leader.t.size, leader.dt
        x, v, a = np.empty(n), np.empty(n), np.empty(n)
        x[0], v[0] = float(x0), float(v0)
        for k in range(n - 1):
            g = max(leader.x_rear[k] - x[k], GAP_FLOOR)
            ak = float(self._acceleration(np.array(g), np.array(v[k]), np.array(leader.v[k]), p))
            a[k] = ak
            vn = v[k] + ak * dt
            if scheme == "euler":
                x[k + 1] = x[k] + v[k] * dt
            elif vn >= 0:
                x[k + 1] = x[k] + v[k] * dt + 0.5 * ak * dt * dt
            else:  # stops within the step (ak < 0 here)
                x[k + 1] = x[k] - 0.5 * v[k] * v[k] / ak
            v[k + 1] = max(vn, 0.0)
        a[-1] = a[-2]
        return _finish(self.name, p, scheme, leader, x, v, a)

    def describe(self) -> dict[str, Any]:
        """Name, reference, update type and parameter schema as a plain dictionary."""
        return {
            "model": self.name, "reference": self.reference, "update": self.update,
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "params": [p.__dict__.copy() for p in self.params],
        }  # fmt: skip


def validate_model_class(cls: Any) -> None:
    """Structural checks of a car-following model class (run when it is registered).

    A model is a subclass of :class:`CarFollowingModel` with a ``name``, a parameter schema of
    :class:`Param` with unique names, finite bounds ``lower <= default <= upper`` and a unit, an
    ``update`` of ``"acceleration"`` (implements ``_acceleration``) or ``"map"`` (overrides
    :meth:`~CarFollowingModel.simulate`), and a constructor without required arguments.
    Behavioural checks: :func:`trajflow.testing.check_car_following_model`.

    Raises:
        TypeError: Not a model class, or the required method is missing.
        ValueError: An invalid schema.
    """
    import inspect

    if not (isinstance(cls, type) and issubclass(cls, CarFollowingModel)):
        raise TypeError(f"{cls!r} is not a subclass of CarFollowingModel")
    if not cls.name:
        raise ValueError(f"{cls.__name__}: set the class attribute 'name'")
    names = [p.name for p in cls.params]
    if len(set(names)) != len(names):
        raise ValueError(f"{cls.name}: duplicate parameter names {names}")
    for p in cls.params:
        if not isinstance(p, Param):
            raise TypeError(f"{cls.name}: parameters must be Param objects")
        if not (np.isfinite([p.lower, p.default, p.upper]).all() and
                p.lower <= p.default <= p.upper):  # fmt: skip
            raise ValueError(f"{cls.name}: {p.name} needs finite lower <= default <= upper")
        if not p.unit:
            raise ValueError(f"{cls.name}: {p.name} has no unit ('-' if dimensionless)")
    if cls.update == "acceleration":
        if cls._acceleration is CarFollowingModel._acceleration:
            raise TypeError(f"{cls.name}: an acceleration model must implement _acceleration")
    elif cls.update == "map":
        if cls.simulate is CarFollowingModel.simulate:
            raise TypeError(f"{cls.name}: a map model must override simulate")
    else:
        raise ValueError(f"{cls.name}: update must be 'acceleration' or 'map'")
    required = [
        q
        for q in list(inspect.signature(cls).parameters.values())
        if q.default is q.empty and q.kind not in (q.VAR_POSITIONAL, q.VAR_KEYWORD)
    ]
    if required:
        raise TypeError(f"{cls.name}: the constructor must work without arguments")
