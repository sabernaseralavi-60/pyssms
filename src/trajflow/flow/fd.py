r"""Fundamental diagrams: points from measurements, a model library, fitting and stationarity.

**Points.** :class:`FDPoints` holds density ``k`` (veh/m), flow ``q`` (veh/s) and space-mean
speed ``v = q / k`` (m/s) with a weight and a group per point (the unit of resampling in
:func:`bootstrap_fd`). They come from Edie cells (:meth:`FDPoints.from_grid`), from any
time-space regions such as stationary periods (:meth:`FDPoints.from_regions`) or from detector
aggregates (:meth:`FDPoints.from_aggregates`, ``k = q / v_h``).

**Stationary periods** (:func:`stationary_periods`). Near-stationary traffic is where FD points
mean what the FD says (Daganzo 1997, ch. 6; Treiber and Kesting 2025, ch. 5). The rule used
here, recorded in the result: the counting period is cut into intervals of length ``T``; a
period is grown block by block (``window`` intervals each) as long as the table of interval
counts at all chosen stations is compatible with one constant Poisson rate (dispersion test:
:math:`\sum (n_{ij} - \bar n)^2 / \bar n \sim \chi^2_{m-1}` over the ``m`` cells, accepted when
``p >= alpha``). A constant rate at every station means straight cumulative curves with equal
slopes, i.e. straight parallel oblique curves.

**Models** (:data:`FD_MODELS`, entry-point group ``trajflow.fd_models``). Each model is a class
with a parameter schema (:class:`~trajflow.behavior.car_following.base.Param`: SI units, default,
bounds), the equilibrium speed ``speed(k, params)`` and ``flow = k speed``, and the capacity
point ``capacity(params) -> (k_c, q_c)`` (closed form where known, else numerical):

=================  ==========================================================  ===============
model              speed ``V(k)``                                              parameters
=================  ==========================================================  ===============
greenshields       ``vf (1 - k/kj)``                                           vf, kj
greenberg          ``vc ln(kj/k)``                                             vc, kj
underwood          ``vf exp(-k/kc)``                                           vf, kc
northwestern       ``vf exp(-(k/kc)^2 / 2)`` (Drake)                           vf, kc
pipes_munjal       ``vf (1 - (k/kj)^n)``                                       vf, kj, n
newell             ``vf (1 - exp(-(lam/vf)(1/k - 1/kj)))``                     vf, kj, lam
triangular         ``min(vf, w (kj/k - 1))``                                   vf, w, kj
van_aerde          ``k = 1 / (c1 + c2/(vf - v) + c3 v)`` solved for ``v``      vf, vc, qc, kj
=================  ==========================================================  ===============

Van Aerde's constants follow from the four parameters so that ``V(kj) = 0`` and the flow is
largest, ``qc``, at ``v = vc``: ``m = (2 vc - vf) / (vf - vc)^2``, ``c2 = 1 / (kj (m + 1/vf))``,
``c1 = m c2``, ``c3 = (-c1 + vc/qc - c2/(vf - vc)) / vc``. Exponential forms with a jam wave
speed (e.g. Del Castillo and Benitez's exponential model) coincide with ``newell`` through
``lam = |c_j| kj``.

**Fitting** (:func:`fit_fd`) minimises a documented loss in speed or in flow: weighted least
squares (bounded, multi-start), or the pinball loss of a quantile ``tau`` (a percentile curve;
:func:`stochastic_fd` gives several, a description of the scatter as a stochastic FD; Ni 2026,
ch. 26). Weights are the points' own (e.g. time spent in the cell) times, with
``weights="density_bins"``, a factor giving every density bin the same total weight, so that
abundant free-flow points do not dominate. :func:`bootstrap_fd` resamples groups of points and
gives percentile intervals of the parameters, the capacity and the critical density.

Fitting, the stationarity test and the bootstrap need scipy (extra ``fit``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trajflow.behavior.car_following.base import Param
from trajflow.registry import Registry

__all__ = [
    "FD_MODELS",
    "FDBootstrap",
    "FDFit",
    "FDModel",
    "FDPoints",
    "Greenberg",
    "Greenshields",
    "Newell",
    "Northwestern",
    "PipesMunjal",
    "StationaryPeriods",
    "Triangular",
    "Underwood",
    "VanAerde",
    "bootstrap_fd",
    "fit_fd",
    "stationary_periods",
    "stochastic_fd",
]

FloatArray = NDArray[np.float64]


def _f(a: ArrayLike) -> FloatArray:
    out: FloatArray = np.asarray(a, dtype=float)
    return out


# --------------------------------------------------------------------------- points
@dataclass(frozen=True, eq=False)
class FDPoints:
    """Fundamental-diagram points.

    Attributes:
        density: ``k`` (veh/m).
        flow: ``q`` (veh/s).
        speed: ``v`` (m/s).
        weight: Weight per point (default 1).
        group: Resampling unit per point (e.g. the time interval).
        settings: Source and options.
    """

    density: FloatArray
    flow: FloatArray
    speed: FloatArray
    weight: FloatArray
    group: NDArray[np.int64]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of points."""
        return int(self.density.size)

    @classmethod
    def from_arrays(cls, density: ArrayLike, flow: ArrayLike | None = None,
                    speed: ArrayLike | None = None, weight: ArrayLike | None = None,
                    group: ArrayLike | None = None,
                    settings: Mapping[str, Any] | None = None) -> FDPoints:  # fmt: skip
        """Points from ``density`` and ``flow`` or ``speed`` (the third follows)."""
        k = _f(density).ravel()
        if (flow is None) == (speed is None):
            raise ValueError("give exactly one of flow and speed")
        q: FloatArray
        v: FloatArray
        if flow is not None:
            q = _f(flow).ravel()
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(k > 0, q / k, np.nan)
        else:
            v = _f(cast(ArrayLike, speed)).ravel()
            q = k * v
        if q.shape != k.shape:
            raise ValueError("density and flow/speed differ in length")
        w = np.ones(k.size) if weight is None else np.broadcast_to(_f(weight), k.shape).copy()
        g = (np.arange(k.size, dtype=np.int64) if group is None
             else np.broadcast_to(np.asarray(group, np.int64), k.shape).copy())  # fmt: skip
        return cls(k, q, v, w, g, dict(settings or {"source": "arrays"}))

    @classmethod
    def from_grid(cls, grid: Any, *, min_time: float = 0.0,
                  weight: str = "none") -> FDPoints:  # fmt: skip
        """Points from the cells of an :class:`.EdieGrid` with total time ``> min_time`` (s).

        ``weight="total_time"`` weights each cell by the time spent in it; the group of a cell
        is its time interval (cells of one interval are resampled together).
        """
        if weight not in ("none", "total_time"):
            raise ValueError("weight must be 'none' or 'total_time'")
        ok = np.asarray(grid.total_time) > min_time
        nt, ns = grid.flow.shape
        g = np.repeat(np.arange(nt, dtype=np.int64)[:, None], ns, axis=1)
        w = grid.total_time[ok] if weight == "total_time" else np.ones(int(ok.sum()))
        return cls(_f(grid.density[ok]), _f(grid.flow[ok]), _f(grid.speed[ok]), _f(w), g[ok],
                   {"source": "edie_grid", "min_time": min_time, "weight": weight,
                    "grid": grid.describe()})  # fmt: skip

    @classmethod
    def from_regions(cls, traj: Any, regions: Sequence[Any], **edie_options: Any) -> FDPoints:
        """One point per region (:func:`.edie`, with ``edie_options``); group = region index."""
        from trajflow.flow.edie import edie

        res = [edie(traj, r, **edie_options) for r in regions]
        k = np.array([r.density for r in res])
        q = np.array([r.flow for r in res])
        v = np.array([r.speed for r in res])
        return cls(k, q, v, np.ones(k.size), np.arange(k.size, dtype=np.int64),
                   {"source": "regions", "regions": [r.describe() for r in regions],
                    "edie": res[0].settings if res else {}})  # fmt: skip

    @classmethod
    def from_aggregates(cls, agg: Any, *, density: str = "harmonic") -> FDPoints:
        """Points from :class:`.DetectorAggregates`: ``k = q / v_h`` (``"harmonic"``) or
        ``O / mean(L)`` (``"occupancy"``); speed ``q / k``; group = interval start.
        """  # noqa: D205
        if density not in ("harmonic", "occupancy"):
            raise ValueError("density must be 'harmonic' or 'occupancy'")
        k = _f(agg.density_harmonic if density == "harmonic" else agg.density_occupancy)
        q = _f(agg.flow)
        ok = np.isfinite(k) & (k > 0)
        _, g = np.unique(_f(agg.start)[ok], return_inverse=True)
        return cls(k[ok], q[ok], q[ok] / k[ok], np.ones(int(ok.sum())), g.astype(np.int64),
                   {"source": "detector_aggregates", "density": density,
                    "aggregates": agg.settings})  # fmt: skip

    @classmethod
    def concat(cls, parts: Sequence[FDPoints]) -> FDPoints:
        """Points of several sets; groups are renumbered so that they stay distinct."""
        if not parts:
            raise ValueError("nothing to concatenate")
        gs, off = [], 0
        for p in parts:
            gs.append(p.group + off)
            off += int(p.group.max()) + 1 if len(p) else 0
        return cls(np.concatenate([p.density for p in parts]),
                   np.concatenate([p.flow for p in parts]),
                   np.concatenate([p.speed for p in parts]),
                   np.concatenate([p.weight for p in parts]), np.concatenate(gs),
                   {"source": "concat", "parts": [p.settings for p in parts]})  # fmt: skip

    def per_lane(self, n_lanes: float) -> FDPoints:
        """Density and flow divided by ``n_lanes`` (speed unchanged): model bounds are per lane."""
        if not n_lanes > 0:
            raise ValueError("n_lanes must be positive")
        return FDPoints(self.density / n_lanes, self.flow / n_lanes, self.speed.copy(),
                        self.weight.copy(), self.group.copy(),
                        {**self.settings, "per_lane": float(n_lanes)})  # fmt: skip

    def select(self, mask: ArrayLike) -> FDPoints:
        """A subset (boolean mask or indices)."""
        m = np.asarray(mask)
        return FDPoints(self.density[m], self.flow[m], self.speed[m], self.weight[m],
                        self.group[m], {**self.settings, "selected": True})  # fmt: skip

    def describe(self) -> dict[str, Any]:
        """Size, ranges (veh/km, veh/h, m/s) and source."""
        def rng(a: FloatArray, f: float) -> list[float]:
            a = a[np.isfinite(a)]
            return [float(a.min() * f), float(a.max() * f)] if a.size else []

        return {"n": len(self), "n_groups": int(np.unique(self.group).size),
                "density_veh_per_km": rng(self.density, 1000),
                "flow_veh_per_h": rng(self.flow, 3600), "speed": rng(self.speed, 1),
                "settings": self.settings}  # fmt: skip


# --------------------------------------------------------------------------- models
class FDModel:
    """Base class of fundamental-diagram models (see the module docstring).

    Subclasses set ``name``, ``params`` and ``reference`` and implement :meth:`speed`; they may
    override :meth:`capacity` with a closed form.
    """

    name: ClassVar[str] = ""
    params: ClassVar[tuple[Param, ...]] = ()
    reference: ClassVar[str] = ""

    def __repr__(self) -> str:
        """Model name."""
        return f"{type(self).__name__}()"

    @classmethod
    def param_names(cls) -> tuple[str, ...]:
        """Parameter names in schema order."""
        return tuple(p.name for p in cls.params)

    @classmethod
    def defaults(cls) -> dict[str, float]:
        """Default parameters (illustrative, per lane)."""
        return {p.name: p.default for p in cls.params}

    @classmethod
    def bounds(cls) -> dict[str, tuple[float, float]]:
        """``{name: (lower, upper)}``."""
        return {p.name: (p.lower, p.upper) for p in cls.params}

    @classmethod
    def check(cls, params: Mapping[str, float] | None = None) -> dict[str, float]:
        """Complete ``params`` with the defaults and check names and bounds."""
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

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Equilibrium speed ``V(k)`` (m/s) at density ``k`` (veh/m)."""
        raise NotImplementedError

    def flow(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Equilibrium flow ``k V(k)`` (veh/s)."""
        kk = _f(k)
        out: FloatArray = kk * self.speed(kk, params)
        return out

    def jam_density(self, params: Mapping[str, float] | None = None) -> float:
        """Jam density (veh/m; ``inf`` for models without one)."""
        p = self.check(params)
        return float(p.get("kj", math.inf))

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(k_c, q_c)``: critical density (veh/m) and capacity (veh/s), numerically."""
        p = self.check(params)
        hi = self.jam_density(p)
        hi = 0.5 if not math.isfinite(hi) else hi
        k = np.linspace(hi * 1e-4, hi * (1 - 1e-9), 4001)
        q = self.flow(k, p)
        i = int(np.nanargmax(q))
        a, b = k[max(i - 1, 0)], k[min(i + 1, k.size - 1)]
        g = (math.sqrt(5) - 1) / 2
        for _ in range(80):
            c, d = b - g * (b - a), a + g * (b - a)
            if float(self.flow(c, p)) >= float(self.flow(d, p)):
                b = d
            else:
                a = c
        kc = 0.5 * (a + b)
        return kc, float(self.flow(kc, p))

    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Name, reference and parameter schema."""
        return {"name": cls.name, "reference": cls.reference,
                "params": [{"name": p.name, "unit": p.unit, "default": p.default,
                            "lower": p.lower, "upper": p.upper, "description": p.description}
                           for p in cls.params]}  # fmt: skip


_VF = Param("vf", "m/s", 30.0, 5.0, 60.0, "free-flow speed")
_KJ = Param("kj", "veh/m", 0.13, 0.04, 0.3, "jam density (per lane)")
_KC = Param("kc", "veh/m", 0.03, 0.003, 0.15, "critical density (per lane)")


def _clip_k(k: ArrayLike, kj: float = math.inf) -> FloatArray:
    out: FloatArray = np.clip(_f(k), 0.0, kj)
    return out


class Greenshields(FDModel):
    """Linear speed-density relation (Greenshields 1935)."""

    name = "greenshields"
    reference = "Greenshields (1935); Ni (2026), ch. 4"
    params = (_VF, _KJ)

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vf (1 - k / kj)`` for ``0 <= k <= kj``."""
        p = self.check(params)
        out: FloatArray = p["vf"] * (1 - _clip_k(k, p["kj"]) / p["kj"])
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(kj/2, vf kj/4)``."""
        p = self.check(params)
        return p["kj"] / 2, p["vf"] * p["kj"] / 4


class Greenberg(FDModel):
    """Logarithmic relation (Greenberg 1959); the speed grows without bound as ``k -> 0``."""

    name = "greenberg"
    reference = "Greenberg (1959); Ni (2026), ch. 4"
    params = (Param("vc", "m/s", 10.0, 2.0, 40.0, "speed at capacity"), _KJ)

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vc ln(kj / k)`` for ``0 < k <= kj`` (``inf`` at 0)."""
        p = self.check(params)
        kk = _clip_k(k, p["kj"])
        with np.errstate(divide="ignore"):
            out: FloatArray = p["vc"] * np.log(p["kj"] / kk)
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(kj/e, vc kj/e)``."""
        p = self.check(params)
        return p["kj"] / math.e, p["vc"] * p["kj"] / math.e


class Underwood(FDModel):
    """Exponential relation without a jam density (Underwood 1961)."""

    name = "underwood"
    reference = "Underwood (1961); Ni (2026), ch. 4"
    params = (_VF, _KC)

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vf exp(-k / kc)``."""
        p = self.check(params)
        out: FloatArray = p["vf"] * np.exp(-_clip_k(k) / p["kc"])
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(kc, vf kc / e)``."""
        p = self.check(params)
        return p["kc"], p["vf"] * p["kc"] / math.e


class Northwestern(FDModel):
    """Bell-shaped relation of the Northwestern University group (Drake, Schofer, May 1967)."""

    name = "northwestern"
    reference = "Drake, Schofer and May (1967); Ni (2026), ch. 4"
    params = (_VF, _KC)

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vf exp(-(k / kc)^2 / 2)``."""
        p = self.check(params)
        out: FloatArray = p["vf"] * np.exp(-0.5 * (_clip_k(k) / p["kc"]) ** 2)
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(kc, vf kc exp(-1/2))``."""
        p = self.check(params)
        return p["kc"], p["vf"] * p["kc"] * math.exp(-0.5)


class PipesMunjal(FDModel):
    """Generalised Greenshields relation (Pipes 1967; Munjal and Pipes 1971)."""

    name = "pipes_munjal"
    reference = "Pipes (1967); Munjal and Pipes (1971); Ni (2026), ch. 4"
    params = (_VF, _KJ, Param("n", "-", 1.5, 0.2, 6.0, "exponent (1: Greenshields)"))

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vf (1 - (k / kj)^n)``."""
        p = self.check(params)
        out: FloatArray = p["vf"] * (1 - (_clip_k(k, p["kj"]) / p["kj"]) ** p["n"])
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``k_c = kj (n + 1)^(-1/n)``, ``q_c = vf k_c n / (n + 1)``."""
        p = self.check(params)
        kc = p["kj"] * (p["n"] + 1) ** (-1 / p["n"])
        return kc, p["vf"] * kc * p["n"] / (p["n"] + 1)


class Newell(FDModel):
    """Exponential speed-spacing relation (Newell 1961) in terms of density."""

    name = "newell"
    reference = "Newell (1961); Ni (2026), ch. 4"
    params = (_VF, _KJ, Param("lam", "1/s", 0.8, 0.05, 5.0,
                              "slope of speed against spacing at jam density"))  # fmt: skip

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``vf (1 - exp(-(lam / vf) (1/k - 1/kj)))``; ``vf`` at ``k = 0``."""
        p = self.check(params)
        kk = _clip_k(k, p["kj"])
        with np.errstate(divide="ignore"):
            x = -(p["lam"] / p["vf"]) * (1 / kk - 1 / p["kj"])
        out: FloatArray = p["vf"] * (1 - np.exp(x))
        return out


class Triangular(FDModel):
    """Triangular flow-density relation (Newell 1993; Daganzo 1994)."""

    name = "triangular"
    reference = "Newell (1993); Daganzo (1994); Daganzo (1997), ch. 4"
    params = (_VF, Param("w", "m/s", 5.0, 1.0, 12.0, "backward wave speed (magnitude)"), _KJ)

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """``min(vf, w (kj / k - 1))``; ``vf`` at ``k = 0``."""
        p = self.check(params)
        kk = _clip_k(k, p["kj"])
        with np.errstate(divide="ignore"):
            out: FloatArray = np.minimum(p["vf"], p["w"] * (p["kj"] / kk - 1))
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``k_c = w kj / (vf + w)``, ``q_c = vf k_c``."""
        p = self.check(params)
        kc = p["w"] * p["kj"] / (p["vf"] + p["w"])
        return kc, p["vf"] * kc


class VanAerde(FDModel):
    """Four-parameter single-regime model (Van Aerde 1995; Rakha and Crowther 2002)."""

    name = "van_aerde"
    reference = "Van Aerde (1995); Rakha and Crowther (2002)"
    params = (_VF, Param("vc", "m/s", 24.0, 2.0, 59.0, "speed at capacity"),
              Param("qc", "veh/s", 0.6, 0.1, 1.2, "capacity (per lane)"), _KJ)  # fmt: skip

    @staticmethod
    def constants(p: Mapping[str, float]) -> tuple[float, float, float]:
        """``(c1, c2, c3)`` from ``vf, vc, qc, kj``."""
        vf, vc, qc, kj = p["vf"], p["vc"], p["qc"], p["kj"]
        if not vc < vf:
            raise ValueError("van_aerde needs vc < vf")
        m = (2 * vc - vf) / (vf - vc) ** 2
        c2 = 1 / (kj * (m + 1 / vf))
        c1 = m * c2
        c3 = (-c1 + vc / qc - c2 / (vf - vc)) / vc
        return c1, c2, c3

    def speed(self, k: ArrayLike, params: Mapping[str, float] | None = None) -> FloatArray:
        """Root ``v`` in ``[0, vf)`` of ``1/k = c1 + c2/(vf - v) + c3 v`` (bisection)."""
        p = self.check(params)
        c1, c2, c3 = self.constants(p)
        vf = p["vf"]
        kk = _clip_k(k, p["kj"])
        with np.errstate(divide="ignore"):
            inv = 1 / kk
        lo, hi = np.zeros(kk.shape), np.full(kk.shape, vf)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            g = c1 + c2 / (vf - mid) + c3 * mid - inv
            up = g < 0
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        out: FloatArray = np.where(kk > 0, 0.5 * (lo + hi), vf)
        return out

    def capacity(self, params: Mapping[str, float] | None = None) -> tuple[float, float]:
        """``(qc / vc, qc)``."""
        p = self.check(params)
        return p["qc"] / p["vc"], p["qc"]


def _validate(cls: Any) -> None:
    if not callable(cls):
        raise TypeError("an FD model must be a class (called without arguments)")
    params = getattr(cls, "params", None)
    if not (isinstance(params, tuple) and params and all(isinstance(p, Param) for p in params)):
        raise TypeError("an FD model needs a non-empty tuple 'params' of Param")
    if not callable(getattr(cls, "speed", None)):
        raise TypeError("an FD model needs speed(k, params)")


#: Fundamental-diagram models by name; extend with ``FD_MODELS.register`` or the entry-point
#: group ``trajflow.fd_models`` (conformance: :func:`trajflow.testing.check_fd_model`).
FD_MODELS: Registry[Any] = Registry("fundamental diagram", "trajflow.fd_models", _validate)
for _c in (Greenshields, Greenberg, Underwood, Northwestern, PipesMunjal, Newell, Triangular,
           VanAerde):  # fmt: skip
    FD_MODELS._builtin(_c.name, _c)


def _model(model: Any) -> Any:
    if isinstance(model, str):
        return FD_MODELS[model]()
    return model() if isinstance(model, type) else model


# --------------------------------------------------------------------------- fitting
@dataclass(frozen=True, eq=False)
class FDFit:
    """A fitted fundamental diagram.

    Attributes:
        model: Model name.
        params: Fitted (and fixed) parameters.
        target: ``"speed"`` or ``"flow"``.
        loss: ``"least_squares"`` or ``"quantile"``.
        quantile: ``tau`` of the quantile loss (``None`` for least squares).
        rmse: Root mean square residual of the target, unweighted (m/s or veh/s).
        objective: Value of the minimised (weighted) loss.
        critical_density: ``k_c`` (veh/m).
        capacity: ``q_c`` (veh/s).
        n: Points used.
        n_excluded: Points left out (non-finite, ``k <= 0``).
        settings: Options, starts and fixed parameters.
    """

    model: str
    params: dict[str, float]
    target: str
    loss: str
    quantile: float | None
    rmse: float
    objective: float
    critical_density: float
    capacity: float
    n: int
    n_excluded: int
    settings: dict[str, Any] = field(default_factory=dict)
    _model: Any = field(default=None, repr=False)

    def predict(self, k: ArrayLike, what: str = "speed") -> FloatArray:
        """Model speed (or ``what="flow"``) at ``k`` with the fitted parameters."""
        m = self._model if self._model is not None else _model(self.model)
        out: FloatArray = (m.speed(k, self.params) if what == "speed"
                           else m.flow(k, self.params))  # fmt: skip
        return out

    def describe(self) -> dict[str, Any]:
        """All values; capacity also in veh/h and critical density in veh/km."""
        return {"model": self.model, "params": self.params, "target": self.target,
                "loss": self.loss, "quantile": self.quantile, "rmse": self.rmse,
                "objective": self.objective, "critical_density": self.critical_density,
                "critical_density_veh_per_km": self.critical_density * 1000,
                "capacity": self.capacity, "capacity_veh_per_h": self.capacity * 3600,
                "n": self.n, "n_excluded": self.n_excluded, "settings": self.settings}  # fmt: skip


def _bin_weights(k: FloatArray, n_bins: int) -> FloatArray:
    edges = np.linspace(k.min(), k.max(), n_bins + 1)
    b = np.clip(np.searchsorted(edges, k, side="right") - 1, 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins).astype(float)
    w: FloatArray = 1.0 / cnt[b]
    out: FloatArray = w * (k.size / float(w.sum()))
    return out


def fit_fd(points: FDPoints, model: Any, *, target: str = "speed",
           weights: str | None = None, n_bins: int = 20, quantile: float | None = None,
           fixed: Mapping[str, float] | None = None, starts: int = 8, seed: int = 0,
           x0: Mapping[str, float] | None = None) -> FDFit:  # fmt: skip
    """Fit ``model`` to ``points`` (see the module docstring).

    Args:
        points: :class:`FDPoints`.
        model: Name in :data:`FD_MODELS`, a model class or an instance.
        target: Residuals in ``"speed"`` (m/s) or ``"flow"`` (veh/s).
        weights: ``None`` (the points' weights) or ``"density_bins"`` (times equal total
            weight per density bin).
        n_bins: Bins for ``"density_bins"``.
        quantile: ``tau`` in (0, 1): minimise the pinball loss instead of squares.
        fixed: Parameters held fixed (e.g. a known jam density).
        starts: Starting points (the defaults or ``x0``, then uniform draws within bounds).
        seed: Seed of the starting draws.
        x0: First starting point (completed with the defaults).
    """
    from scipy.optimize import least_squares, minimize

    m = _model(model)
    if target not in ("speed", "flow"):
        raise ValueError("target must be 'speed' or 'flow'")
    if weights not in (None, "density_bins"):
        raise ValueError("weights must be None or 'density_bins'")
    if quantile is not None and not 0 < quantile < 1:
        raise ValueError("quantile must lie in (0, 1)")
    fx = dict(fixed or {})
    m.check(fx)
    k, y = points.density, (points.speed if target == "speed" else points.flow)
    ok = np.isfinite(k) & np.isfinite(y) & (k > 0) & np.isfinite(points.weight) & (
        points.weight > 0)
    k, y, w = k[ok], y[ok], points.weight[ok]
    if k.size < len(m.params) + 1:
        raise ValueError(f"too few usable points ({k.size}) for {m.name}")
    if weights == "density_bins":
        w = w * _bin_weights(k, n_bins)
    free = [p for p in m.params if p.name not in fx]
    if not free:
        raise ValueError("all parameters are fixed")
    lb = np.array([p.lower for p in free])
    ub = np.array([p.upper for p in free])
    sw = np.sqrt(w)

    def full(x: FloatArray) -> dict[str, float]:
        return {**fx, **{p.name: float(v) for p, v in zip(free, x, strict=True)}}

    def resid(x: FloatArray) -> FloatArray:
        try:
            pr = full(x)
            f = m.speed(k, pr) if target == "speed" else m.flow(k, pr)
        except ValueError:
            return np.full(k.size, 1e6)
        r: FloatArray = np.where(np.isfinite(f), y - f, 1e6)
        return r

    rng = np.random.default_rng(seed)
    first = {**m.defaults(), **dict(x0 or {})}
    s0 = np.clip([first[p.name] for p in free], lb, ub)
    cand = [s0] + [rng.uniform(lb, ub) for _ in range(max(starts, 1) - 1)]
    best: Any = None
    for c in cand:
        try:
            r = least_squares(lambda x: sw * resid(x), c, bounds=(lb, ub), method="trf",
                              x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)  # fmt: skip
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError(f"{m.name}: no start converged")
    x = np.asarray(best.x, float)
    objective = float(2 * best.cost / w.sum())
    loss = "least_squares"
    if quantile is not None:
        tau = float(quantile)

        def pinball(xx: FloatArray) -> float:
            rr = resid(np.clip(xx, lb, ub))
            return float(np.sum(w * np.maximum(tau * rr, (tau - 1) * rr)) / w.sum())

        bq: Any = None
        for c in [x, *cand[1:]]:
            r2 = minimize(pinball, c, method="Powell", bounds=list(zip(lb, ub, strict=True)),
                          options={"xtol": 1e-10, "ftol": 1e-12, "maxiter": 20000})  # fmt: skip
            if bq is None or r2.fun < bq.fun:
                bq = r2
        x, objective, loss = np.clip(np.asarray(bq.x, float), lb, ub), float(bq.fun), "quantile"
    pr = full(x)
    kc, qc = m.capacity(pr)
    rr = resid(x)
    return FDFit(m.name, pr, target, loss, quantile, float(np.sqrt(np.mean(rr * rr))), objective,
                 float(kc), float(qc), int(k.size), int((~ok).sum()),
                 {"weights": weights, "n_bins": n_bins if weights else None, "fixed": fx,
                  "starts": len(cand), "seed": seed, "points": points.settings.get("source"),
                  "optimizer": "scipy least_squares (trf, bounded)"
                  + ("; Powell on the pinball loss" if quantile is not None else "")},
                 m)  # fmt: skip


def stochastic_fd(points: FDPoints, model: Any, quantiles: Sequence[float] = (0.1, 0.5, 0.9),
                  **fit_options: Any) -> dict[float, FDFit]:  # fmt: skip
    """Quantile fits of ``model`` (percentile curves of the scatter; Ni 2026, ch. 26)."""
    return {float(q): fit_fd(points, model, quantile=float(q), **fit_options) for q in quantiles}


@dataclass(frozen=True, eq=False)
class FDBootstrap:
    """Bootstrap of an FD fit.

    Attributes:
        fit: Fit on all points.
        samples: ``{name: values}`` over replicates (parameters, ``capacity``,
            ``critical_density``).
        intervals: ``{name: (lower, upper)}`` percentile intervals.
        level: Coverage of the intervals.
        n_boot: Replicates requested.
        n_failed: Replicates whose fit failed.
        settings: Resampling rule and options.
    """

    fit: FDFit
    samples: dict[str, FloatArray]
    intervals: dict[str, tuple[float, float]]
    level: float
    n_boot: int
    n_failed: int
    settings: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """Fit, intervals and counts."""
        return {"fit": self.fit.describe(), "intervals": {k: list(v) for k, v in
                                                          self.intervals.items()},
                "level": self.level, "n_boot": self.n_boot, "n_failed": self.n_failed,
                "settings": self.settings}  # fmt: skip


def bootstrap_fd(points: FDPoints, model: Any, *, n_boot: int = 200, level: float = 0.95,
                 seed: int = 0, by_group: bool = True, **fit_options: Any) -> FDBootstrap:
    """Percentile bootstrap of :func:`fit_fd`: resample whole groups (``by_group``) or points
    with replacement, refit (``starts=1`` from the full fit unless given) and take percentiles.
    """  # noqa: D205
    if not 0 < level < 1:
        raise ValueError("level must lie in (0, 1)")
    base = fit_fd(points, model, seed=seed, **fit_options)
    opts = {"starts": 1, **fit_options, "x0": {k: v for k, v in base.params.items()
                                               if k not in (fit_options.get("fixed") or {})}}
    rng = np.random.default_rng(seed)
    units = np.unique(points.group) if by_group else np.arange(len(points))
    idx_of: Callable[[NDArray[Any]], NDArray[Any]]
    if by_group:
        members = {int(g): np.flatnonzero(points.group == g) for g in units}

        def idx_of(draw: NDArray[Any]) -> NDArray[Any]:
            return np.concatenate([members[int(g)] for g in draw])
    else:
        def idx_of(draw: NDArray[Any]) -> NDArray[Any]:
            return draw
    names = [*base.params, "capacity", "critical_density"]
    vals: dict[str, list[float]] = {n: [] for n in names}
    failed = 0
    for _ in range(n_boot):
        sub = points.select(idx_of(rng.choice(units, units.size, replace=True)))
        try:
            f = fit_fd(sub, model, **opts)
        except (ValueError, RuntimeError):
            failed += 1
            continue
        for n in base.params:
            vals[n].append(f.params[n])
        vals["capacity"].append(f.capacity)
        vals["critical_density"].append(f.critical_density)
    a = (1 - level) / 2
    samples = {n: np.asarray(v, float) for n, v in vals.items()}
    iv = {n: ((float(np.quantile(s, a)), float(np.quantile(s, 1 - a))) if s.size
              else (math.nan, math.nan)) for n, s in samples.items()}  # fmt: skip
    return FDBootstrap(base, samples, iv, level, n_boot, failed,
                       {"resampling": "groups" if by_group else "points",
                        "n_units": int(units.size), "seed": seed,
                        "interval": "percentile"})  # fmt: skip


# --------------------------------------------------------------------------- stationarity
@dataclass(frozen=True, eq=False)
class StationaryPeriods:
    """Near-stationary periods found in cumulative counts.

    Attributes:
        start: Period starts (s).
        end: Period ends (s).
        rate: Mean flow over the chosen stations (veh/s).
        p_value: Dispersion-test p-value of the whole period.
        n_intervals: Intervals per period.
        settings: The rule and its options.
    """

    start: FloatArray
    end: FloatArray
    rate: FloatArray
    p_value: FloatArray
    n_intervals: NDArray[np.int64]
    settings: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of periods."""
        return int(self.start.size)

    def regions(self, s0: float, s1: float) -> list[Any]:
        """The periods as rectangles ``[start, end] x [s0, s1]`` for :func:`.edie`."""
        from trajflow.flow.edie import Region

        return [Region.rectangle(float(a), float(b), s0, s1)
                for a, b in zip(self.start, self.end, strict=True)]

    def describe(self) -> dict[str, Any]:
        """Periods, rates (veh/h) and the rule."""
        return {"n": len(self), "start": self.start.tolist(), "end": self.end.tolist(),
                "rate_veh_per_h": (self.rate * 3600).tolist(), "p_value": self.p_value.tolist(),
                "n_intervals": self.n_intervals.tolist(), "settings": self.settings}  # fmt: skip


def _dispersion_p(table: FloatArray) -> float:
    from scipy.stats import chi2

    n = table.ravel()
    mean = n.mean()
    if mean == 0:
        return 1.0
    stat = float(np.sum((n - mean) ** 2) / mean)
    return float(chi2.sf(stat, n.size - 1))


def stationary_periods(counts: Any, interval: float, *, window: int = 5, alpha: float = 0.05,
                       stations: Sequence[int] | None = None, start: float | None = None,
                       end: float | None = None,
                       min_intervals: int | None = None) -> StationaryPeriods:  # fmt: skip
    """Near-stationary periods in :class:`.CumulativeCounts` (rule in the module docstring).

    Args:
        counts: :class:`.CumulativeCounts`.
        interval: ``T`` (s).
        window: Intervals per block (at least 2).
        alpha: Test level.
        stations: Station indices tested together (default all).
        start: First interval start (default ``counts.t0``).
        end: End of the last interval (default ``counts.t_end``).
        min_intervals: Shortest period kept (default ``window``).
    """
    if not interval > 0 or window < 2 or not 0 < alpha < 1:
        raise ValueError("need interval > 0, window >= 2 and 0 < alpha < 1")
    js = list(range(counts.stations.size)) if stations is None else list(stations)
    t0 = counts.t0 if start is None else float(start)
    t1 = counts.t_end if end is None else float(end)
    nb = int(math.floor((t1 - t0) / interval + 1e-9))
    edges = t0 + interval * np.arange(nb + 1)
    table = np.column_stack([np.diff(counts.count(edges, j)) for j in js])  # (nb, n_st)
    keep_min = window if min_intervals is None else int(min_intervals)
    out: list[tuple[int, int, float]] = []
    b = 0
    while b + window <= nb:
        if _dispersion_p(table[b:b + window]) < alpha:
            b += 1
            continue
        e = b + window
        while e + window <= nb and _dispersion_p(table[b:e + window]) >= alpha:
            e += window
        if e - b >= keep_min:
            out.append((b, e, _dispersion_p(table[b:e])))
        b = e
    st = np.array([edges[a] for a, _, _ in out], float)
    en = np.array([edges[e] for _, e, _ in out], float)
    rate = np.array([table[a:e].mean() / interval for a, e, _ in out], float)
    return StationaryPeriods(st, en, rate, np.array([p for _, _, p in out], float),
                             np.array([e - a for a, e, _ in out], np.int64),
                             {"rule": "Poisson dispersion test of interval counts at all "
                              "stations, grown block by block", "interval": interval,
                              "window": window, "alpha": alpha, "stations": js,
                              "start": t0, "n_intervals_total": nb,
                              "min_intervals": keep_min})  # fmt: skip
