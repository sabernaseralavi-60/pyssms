r"""Multi-vehicle simulation of car-following models: platoon, ring road, open road.

Conventions are those of :mod:`.base` (front positions, clear gaps, SI units, one lane). All
results are simulated values (``provenance = "simulated"``).

**Platoon** (:func:`simulate_platoon`): ``n`` followers behind an observed or synthetic leader
(:class:`.base.LeaderInput`). Without a reaction time or noise each follower is simulated with
the model's own :meth:`~.base.CarFollowingModel.simulate` against the simulated trajectory of the
vehicle ahead (its rear = front minus its length), so every model works, also those with a native
discrete update (Gipps, Newell). With a reaction time or noise the common engine below is used.

**Ring road** (:func:`simulate_ring`) and **open road** (:func:`simulate_road`) use the common
engine: all vehicles are updated simultaneously with the model's acceleration form and the
explicit scheme of :mod:`.base` (``"ballistic"`` or ``"euler"``). Models without an acceleration
form (Newell) are refused here. A model with a native step (Gipps) reproduces its own update
exactly when ``dt`` equals its step (``tau``): the ballistic step with
``a = (v(t + tau) - v) / tau`` is the Gipps step.

**Reaction time** ``T_r`` (s): the acceleration at ``t`` is computed from the gap, own speed and
leader speed at ``t - T_r``, linearly interpolated between steps; before the start (on the open
road, before its entry) a vehicle is taken to have driven at its initial (entry) speed, and an
observed leader is extrapolated as in :meth:`.base.LeaderInput.at`.

**Acceleration noise** (:class:`Noise`): ``sigma * xi(t)`` is added to the model acceleration,
with ``xi`` an Ornstein-Uhlenbeck process of unit variance and correlation time ``tau_c``
(``tau_c = 0``: independent normal values per step), one stream per vehicle from ``seed``.

**Human-driver extensions** (``human=``, :class:`.human.HumanDriver`; platoon and ring road):
estimation errors, temporal anticipation and multi-anticipation as in :mod:`.human`; their
random numbers come from a stream of ``seed`` separate from the noise's.

**Ring road**: ``n`` vehicles on a circle of length ``C`` start equally spaced at the equilibrium
speed of the gap ``C / n - L`` (:func:`.analysis.equilibrium_speed`); vehicle 0 is moved back by
``perturbation`` metres. Positions are unwrapped (cumulative).

**Open road**: vehicles arrive at ``s = 0`` at given times (or with a constant or Poisson
inflow, seeded) and wait in a point queue (first in, first out; at most one entry per step)
until the gap ``g`` to the last vehicle on the road gives ``V_e(g) >= min_entry_speed``; they
enter at ``min(v_entry, V_e(g))`` (``v_entry`` defaults to the desired speed). A vehicle leaves
once its front passes ``road_length``. The first vehicle on the road follows ``downstream`` (a
:class:`.base.LeaderInput`, e.g. a slow vehicle or a standing obstacle) while that is ahead of
it, else it drives on a free road (gap :data:`.analysis.FREE_GAP`).

``to_trajectories()`` of each result gives :class:`trajflow.trajectories.Trajectories` with the
column ``s`` (position), so the flow measures of :mod:`trajflow.flow` (Edie, detectors, counts)
apply to simulated traffic exactly as to observed traffic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from trajflow.behavior.car_following.base import (
    GAP_FLOOR,
    SCHEMES,
    CarFollowingModel,
    LeaderInput,
)
from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = [
    "Noise",
    "Platoon",
    "RingSimulation",
    "RoadSimulation",
    "simulate_platoon",
    "simulate_ring",
    "simulate_road",
]


@dataclass(frozen=True)
class Noise(Describable):
    """Additive acceleration noise: ``sigma`` (m/s^2), correlation time ``tau_c`` (s, >= 0)."""

    sigma: float
    tau_c: float = 0.0

    def __post_init__(self) -> None:
        """Check the values."""
        if not (self.sigma >= 0 and self.tau_c >= 0):
            raise ValueError("sigma and tau_c must be >= 0")


def _inst(model: Any) -> CarFollowingModel:
    from trajflow.behavior.car_following.analysis import _inst as inst

    return inst(model)


def _params(m: CarFollowingModel, params: Any, n: int) -> list[dict[str, float]]:
    if params is None or isinstance(params, Mapping):
        p = m.check(params)
        return [dict(p) for _ in range(n)]
    seq = list(params)
    if len(seq) != n:
        raise ValueError(f"give one parameter mapping per vehicle ({n}), got {len(seq)}")
    return [m.check(q) for q in seq]


def _per(value: Any, n: int, what: str) -> FloatArray:
    arr: FloatArray = np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)).copy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{what} must be finite")
    return arr


class _Acc:
    """Vectorised acceleration over vehicles with per-vehicle parameters."""

    def __init__(self, m: CarFollowingModel, plist: Sequence[Mapping[str, float]]) -> None:
        from trajflow.behavior.car_following.analysis import has_acceleration

        if not has_acceleration(m):
            raise TypeError(f"{m.name} has no acceleration form; the multi-vehicle engine "
                            "needs one (use simulate_platoon without reaction time or noise)")
        self.m, self.plist = m, list(plist)
        names = m.param_names()
        self.same = all(dict(q) == dict(self.plist[0]) for q in self.plist)
        self.parr = {k: np.array([q[k] for q in self.plist]) for k in names}
        self.vector = True

    def __call__(self, idx: Any, s: FloatArray, v: FloatArray, vl: FloatArray) -> FloatArray:
        s = np.maximum(s, GAP_FLOOR)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.same:
                return np.asarray(self.m._acceleration(s, v, vl, self.plist[0]), dtype=float)
            if self.vector:
                try:
                    p = {k: a[idx] for k, a in self.parr.items()}
                    out = np.asarray(self.m._acceleration(s, v, vl, p), dtype=float)
                    if out.shape == s.shape:
                        return out
                except (TypeError, ValueError):
                    pass
                self.vector = False
            ids = np.arange(len(self.plist))[idx]
            return np.array([float(self.m._acceleration(np.array(s[j]), np.array(v[j]),
                                                        np.array(vl[j]), self.plist[i]))
                             for j, i in enumerate(ids)])  # fmt: skip


def _step(x: FloatArray, v: FloatArray, a: FloatArray, dt: float, scheme: str
          ) -> tuple[FloatArray, FloatArray]:  # fmt: skip
    vn = v + a * dt
    if scheme == "euler":
        xn = x + v * dt
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            stop = x - 0.5 * v * v / np.where(a < 0, a, -1.0)
        xn = np.where(vn >= 0, x + v * dt + 0.5 * a * dt * dt, stop)
    return xn, np.maximum(vn, 0.0)


class _NoiseGen:
    def __init__(self, noise: Noise | None, n: int, dt: float, seed: Any) -> None:
        self.noise, self.dt = noise, dt
        self.rng = np.random.default_rng(seed)
        self.xi = self.rng.standard_normal(n) if noise is not None else np.zeros(n)

    def __call__(self) -> FloatArray:
        if self.noise is None or self.noise.sigma == 0:
            return np.zeros(self.xi.size)
        out = self.noise.sigma * self.xi
        if self.noise.tau_c == 0:
            self.xi = self.rng.standard_normal(self.xi.size)
        else:
            r = math.exp(-self.dt / self.noise.tau_c)
            self.xi = r * self.xi + math.sqrt(1 - r * r) * self.rng.standard_normal(self.xi.size)
        return out


class _History:
    """Ring buffer of past states for the reaction-time delay.

    Slots before the start (or a vehicle's entry) hold the state extrapolated backwards at the
    initial (entry) speed.
    """

    def __init__(self, x: FloatArray, v: FloatArray, dt: float, tr: float) -> None:
        self.dt, self.tr = dt, tr
        self.j = int(math.floor(tr / dt + 1e-9))
        self.frac = tr / dt - self.j
        self.size = self.j + 2
        self.x = np.empty((self.size, x.size))
        self.v = np.empty((self.size, x.size))
        self.k = 0  # index of the current state
        for i in range(x.size):
            self.fill(i, float(x[i]), float(v[i]))

    def push(self, x: FloatArray, v: FloatArray) -> None:
        self.k += 1
        self.x[self.k % self.size] = x
        self.v[self.k % self.size] = v

    def fill(self, i: int, x: float, v: float) -> None:
        for lag in range(self.size):
            slot = (self.k - lag) % self.size
            self.x[slot, i] = x - v * lag * self.dt
            self.v[slot, i] = v

    def delayed(self) -> tuple[FloatArray, FloatArray]:
        ia = (self.k - self.j) % self.size
        if self.tr == 0 or self.frac == 0:
            return self.x[ia], self.v[ia]
        ib = (self.k - self.j - 1) % self.size
        f = self.frac
        return ((1 - f) * self.x[ia] + f * self.x[ib], (1 - f) * self.v[ia] + f * self.v[ib])


def _human_parts(human: Any, f: _Acc, m: CarFollowingModel, plist: list[dict[str, float]],
                 dt: float, tr: float, seed: Any, n: int) -> tuple[Any, Any]:  # fmt: skip
    if human is None:
        return None, None
    from trajflow.behavior.car_following.human import HumanDriver, _AccHistory, _Human

    if not isinstance(human, HumanDriver):
        raise TypeError("human must be a HumanDriver")
    return _Human(f, m, plist, human, dt, tr, seed), _AccHistory(n, dt, tr)


def _check(scheme: str, dt: float, tr: float) -> None:
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if not dt > 0:
        raise ValueError("dt must be > 0")
    if not tr >= 0:
        raise ValueError("reaction_time must be >= 0")


def _traj(t: FloatArray, x: FloatArray, v: FloatArray, lengths: FloatArray, source: str) -> Any:
    from trajflow.trajectories import from_arrays

    tt, uu, ss, vv, ll = [], [], [], [], []
    for i in range(x.shape[1]):
        ok = np.isfinite(x[:, i])
        if ok.sum() < 2:
            continue
        tt.append(t[ok])
        uu.append(np.full(ok.sum(), i + 1))
        ss.append(x[ok, i])
        vv.append(v[ok, i])
        ll.append(np.full(ok.sum(), lengths[i]))
    ct, cs, cv = np.concatenate(tt), np.concatenate(ss), np.concatenate(vv)
    return from_arrays(ct, np.concatenate(uu), cs, np.zeros(ct.size), heading=np.zeros(ct.size),
                       vx=cv, vy=np.zeros(ct.size), length=np.concatenate(ll), width=1.8,
                       kind="car", source=source,
                       columns={"s": cs, "lane_id": np.ones(ct.size, np.int64)})  # fmt: skip


def _collisions(t: FloatArray, gap: FloatArray) -> tuple[Any, FloatArray]:
    hit = np.nan_to_num(gap, nan=np.inf) <= 0
    any_hit = hit.any(axis=0)
    first = np.where(any_hit, t[np.argmax(hit, axis=0)], np.nan)
    return any_hit, first


# ---------------------------------------------------------------- platoon


@dataclass(frozen=True)
class Platoon(Describable):
    """Leader and ``n`` simulated followers.

    Attributes:
        t: Time (s), the leader's grid.
        x: Front positions ``(n_t, n + 1)``; column 0 is the leader's **rear** (m).
        v: Speeds ``(n_t, n + 1)``, leader first (m/s).
        a: Follower accelerations ``(n_t, n)`` (m/s^2).
        gap: Follower gaps ``(n_t, n)`` (m).
        lengths: Follower lengths (m).
        model: Model name.
        params: Parameters per follower.
        collided: Per follower.
        t_collision: First collision time per follower (s; NaN if none).
        settings: Scheme, reaction time, noise, seed, path.
        provenance: ``"simulated"``.
    """

    t: FloatArray
    x: FloatArray
    v: FloatArray
    a: FloatArray
    gap: FloatArray
    lengths: FloatArray
    model: str
    params: list[dict[str, float]]
    collided: Any
    t_collision: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: str = "simulated"

    def to_trajectories(self) -> Any:
        """Followers as :class:`~trajflow.trajectories.Trajectories` (uid 1..n, column ``s``)."""
        return _traj(self.t, self.x[:, 1:], self.v[:, 1:], self.lengths, "trajflow platoon")


def simulate_platoon(model: Any, leader: LeaderInput, n: int, *, params: Any = None,
                     gaps: ArrayLike | None = None, speeds: ArrayLike | None = None,
                     length: ArrayLike = 5.0, scheme: str = "ballistic",
                     reaction_time: float = 0.0, noise: Noise | None = None,
                     seed: Any = None, human: Any = None) -> Platoon:  # fmt: skip
    """Simulate ``n`` followers behind ``leader`` (see the module docstring).

    Args:
        model: Model name, class or instance.
        leader: The first vehicle (its rear and speed).
        n: Number of followers.
        params: One mapping for all followers or a sequence of ``n`` mappings.
        gaps: Initial gaps (m), scalar or ``n``; default the equilibrium gap of each follower at
            the initial speed.
        speeds: Initial follower speeds (m/s); default the leader's initial speed.
        length: Follower lengths (m), scalar or ``n``.
        scheme: Update scheme of acceleration models.
        reaction_time: ``T_r`` (s); ``> 0`` uses the engine (acceleration models only).
        noise: Acceleration noise; uses the engine.
        seed: Seed of the noise and of the human-driver errors (separate streams).
        human: :class:`.human.HumanDriver` extensions; uses the engine.
    """
    from trajflow.behavior.car_following.analysis import equilibrium_gap

    m = _inst(model)
    if n < 1:
        raise ValueError("n must be >= 1")
    _check(scheme, leader.dt, reaction_time)
    plist = _params(m, params, n)
    lens = _per(length, n, "length")
    v_init = _per(leader.v[0] if speeds is None else speeds, n, "speeds")
    if gaps is None:
        g = np.array([float(equilibrium_gap(m, v_init[i], plist[i])) for i in range(n)])
        if not np.isfinite(g).all():
            raise ValueError("no equilibrium gap at the initial speed; give gaps")
    else:
        g = _per(gaps, n, "gaps")
    t = leader.t
    nt = t.size
    engine = reaction_time > 0 or noise is not None or human is not None
    x = np.empty((nt, n + 1))
    v = np.empty((nt, n + 1))
    acc = np.empty((nt, n))
    x[:, 0], v[:, 0] = leader.x_rear, leader.v
    x0 = np.empty(n)
    rear = float(leader.x_rear[0])
    for i in range(n):
        x0[i] = rear - g[i]
        rear = x0[i] - lens[i]
    if not engine:
        lead = leader
        for i in range(n):
            sim = m.simulate(lead, float(x0[i]), float(v_init[i]), plist[i], scheme)
            x[:, i + 1], v[:, i + 1], acc[:, i] = sim.x, sim.v, sim.a
            lead = LeaderInput(t, sim.x - lens[i], sim.v)
        path = "model.simulate per follower"
    else:
        f = _Acc(m, plist)
        dt = leader.dt
        hist = _History(x0, v_init, dt, reaction_time)
        lx, lv = leader.at(t - reaction_time)
        nz = _NoiseGen(noise, n, dt, seed)
        hum, ahist = _human_parts(human, f, m, plist, dt, reaction_time, seed, n)
        xs: FloatArray = x0.copy()
        vs: FloatArray = v_init.copy()
        x[0, 1:], v[0, 1:] = xs, vs
        idx = np.arange(n)
        for k in range(nt - 1):
            dx, dv = hist.delayed()
            if hum is None:
                front = np.r_[lx[k], dx[:-1] - lens[:-1]]
                vfront = np.r_[lv[k], dv[:-1]]
                ak = f(idx, front - dx, dv, vfront) + nz()
            else:
                from trajflow.behavior.car_following.human import platoon_neighbours

                sg, vl, av = platoon_neighbours(lx[k], lv[k], dx, dv, lens, human.n_a)
                ak = hum(idx, sg, vl, av, dv, ahist.delayed()) + nz()
                ahist.push(ak)
            acc[k] = ak
            xs, vs = _step(xs, vs, ak, dt, scheme)
            hist.push(xs, vs)
            x[k + 1, 1:], v[k + 1, 1:] = xs, vs
        acc[-1] = acc[-2] if nt > 1 else 0.0
        path = "engine"
    rear_ahead = np.column_stack([x[:, 0], x[:, 1:-1] - lens[:-1]])
    gap = rear_ahead - x[:, 1:]
    hit, first = _collisions(t, gap)
    return Platoon(t, x, v, acc, gap, lens, m.name, plist, hit, first,
                   {"scheme": scheme, "reaction_time": reaction_time,
                    "noise": None if noise is None else vars(noise).copy(), "seed": seed,
                    "human": None if human is None else vars(human).copy(),
                    "path": path})  # fmt: skip


# ---------------------------------------------------------------- ring road


@dataclass(frozen=True)
class RingSimulation(Describable):
    """Vehicles on a ring road.

    Attributes:
        t: Recorded times (s).
        x: Unwrapped front positions ``(n_t, n)`` (m).
        v: Speeds (m/s).
        a: Accelerations applied from each recorded time (m/s^2).
        gap: Gaps to the vehicle ahead (m).
        circumference: Ring length ``C`` (m).
        lengths: Vehicle lengths (m).
        model: Model name.
        params: Parameters per vehicle.
        collided: Per vehicle.
        t_collision: First collision time per vehicle (s; NaN if none; on the simulation grid).
        settings: dt, scheme, reaction time, noise, seed, perturbation, initial speed.
        provenance: ``"simulated"``.
    """

    t: FloatArray
    x: FloatArray
    v: FloatArray
    a: FloatArray
    gap: FloatArray
    circumference: float
    lengths: FloatArray
    model: str
    params: list[dict[str, float]]
    collided: Any
    t_collision: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: str = "simulated"

    @property
    def density(self) -> float:
        """``n / C`` (veh/m)."""
        return float(self.x.shape[1] / self.circumference)

    def wrapped(self) -> FloatArray:
        """Positions on the ring, ``x mod C``."""
        out: FloatArray = np.mod(self.x, self.circumference)
        return out

    def to_trajectories(self) -> Any:
        """Unwrapped trajectories as :class:`~trajflow.trajectories.Trajectories`."""
        return _traj(self.t, self.x, self.v, self.lengths, "trajflow ring road")


def simulate_ring(model: Any, n: int, circumference: float, *, duration: float,
                  dt: float = 0.1, params: Any = None, length: ArrayLike = 5.0,
                  perturbation: float = 0.0, speeds: ArrayLike | None = None,
                  scheme: str = "ballistic", reaction_time: float = 0.0,
                  noise: Noise | None = None, seed: Any = None,
                  record_every: int = 1, human: Any = None) -> RingSimulation:  # fmt: skip
    """Simulate ``n`` vehicles on a ring of length ``circumference`` (see the module docstring).

    ``speeds`` overrides the initial equilibrium speed (scalar or ``n``); ``record_every``
    keeps every ``k``-th step; ``human`` adds the :class:`.human.HumanDriver` extensions
    (``n_a < n``).
    """
    from trajflow.behavior.car_following.analysis import equilibrium_speed

    m = _inst(model)
    _check(scheme, dt, reaction_time)
    if n < 2 or not circumference > 0 or not duration > 0 or record_every < 1:
        raise ValueError("need n >= 2, circumference > 0, duration > 0, record_every >= 1")
    plist = _params(m, params, n)
    lens = _per(length, n, "length")
    spacing = circumference / n
    if np.any(spacing - lens <= 0):
        raise ValueError("vehicles do not fit on the ring")
    if speeds is None:
        v0 = np.array([float(equilibrium_speed(m, spacing - lens[i], plist[i]))
                       for i in range(n)])  # fmt: skip
    else:
        v0 = _per(speeds, n, "speeds")
    xs = -spacing * np.arange(n, dtype=float)
    xs[0] -= perturbation
    vs = v0.copy()
    f = _Acc(m, plist)
    nsteps = int(round(duration / dt))
    rec = np.arange(0, nsteps + 1, record_every)
    nr = rec.size
    out_x, out_v, out_a, out_g = (np.empty((nr, n)) for _ in range(4))
    hist = _History(xs, vs, dt, reaction_time)
    nz = _NoiseGen(noise, n, dt, seed)
    if human is not None and human.n_a >= n:
        raise ValueError("human.n_a must be smaller than the number of vehicles on the ring")
    hum, ahist = _human_parts(human, f, m, plist, dt, reaction_time, seed, n)
    idx = np.arange(n)
    hit = np.zeros(n, bool)
    first = np.full(n, np.nan)
    r = 0

    def gaps_of(xx: FloatArray) -> FloatArray:
        ahead = np.r_[xx[-1] + circumference, xx[:-1]]
        rl = np.r_[lens[-1], lens[:-1]]
        out: FloatArray = ahead - rl - xx
        return out

    for k in range(nsteps + 1):
        g_now = gaps_of(xs)
        new = (g_now <= 0) & ~hit
        first[new] = k * dt
        hit |= new
        dx, dv = hist.delayed()
        if hum is None:
            ak = f(idx, gaps_of(dx), dv, np.r_[dv[-1], dv[:-1]]) + nz()
        else:
            from trajflow.behavior.car_following.human import ring_neighbours

            sg, vl, av = ring_neighbours(gaps_of(dx), dv, human.n_a)
            ak = hum(idx, sg, vl, av, dv, ahist.delayed()) + nz()
            ahist.push(ak)
        if r < nr and rec[r] == k:
            out_x[r], out_v[r], out_a[r], out_g[r] = xs, vs, ak, g_now
            r += 1
        if k == nsteps:
            break
        xs, vs = _step(xs, vs, ak, dt, scheme)
        hist.push(xs, vs)
    t_rec = np.asarray(rec * dt, dtype=np.float64)
    return RingSimulation(t_rec, out_x, out_v, out_a, out_g, float(circumference), lens,
                          m.name, plist, hit, first,
                          {"dt": dt, "scheme": scheme, "reaction_time": reaction_time,
                           "noise": None if noise is None else vars(noise).copy(),
                           "seed": seed, "perturbation": perturbation,
                           "human": None if human is None else vars(human).copy(),
                           "initial_speed": v0.tolist(), "record_every": record_every})  # fmt: skip


# ---------------------------------------------------------------- open road


@dataclass(frozen=True)
class RoadSimulation(Describable):
    """Vehicles on an open road with inflow at ``s = 0`` and outflow at ``road_length``.

    Attributes:
        t: Recorded times (s).
        x: Front positions ``(n_t, n_vehicles)`` (m; NaN before entry and after exit).
        v: Speeds (m/s; NaN when absent).
        a: Accelerations (m/s^2; NaN when absent).
        arrival: Scheduled arrival times (s).
        entry_time: Entry times (s; NaN if the vehicle never entered).
        exit_time: Exit times (s; NaN if still on the road).
        road_length: Length of the road (m).
        lengths: Vehicle lengths (m).
        model: Model name.
        params: Parameters per vehicle.
        collided: Per vehicle.
        t_collision: First collision time per vehicle (s; NaN if none).
        settings: Options and rules.
        provenance: ``"simulated"``.
    """

    t: FloatArray
    x: FloatArray
    v: FloatArray
    a: FloatArray
    arrival: FloatArray
    entry_time: FloatArray
    exit_time: FloatArray
    road_length: float
    lengths: FloatArray
    model: str
    params: list[dict[str, float]]
    collided: Any
    t_collision: FloatArray
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: str = "simulated"

    @property
    def entry_delay(self) -> FloatArray:
        """Waiting time in the entry queue (s)."""
        out: FloatArray = self.entry_time - self.arrival
        return out

    @property
    def travel_time(self) -> FloatArray:
        """Exit minus entry time (s; NaN if not completed)."""
        out: FloatArray = self.exit_time - self.entry_time
        return out

    def to_trajectories(self) -> Any:
        """Trajectories while on the road as :class:`~trajflow.trajectories.Trajectories`."""
        return _traj(self.t, self.x, self.v, self.lengths, "trajflow open road")


def _arrivals(arrivals: ArrayLike | None, inflow: float | None, duration: float,
              poisson: bool, rng: np.random.Generator) -> FloatArray:  # fmt: skip
    if (arrivals is None) == (inflow is None):
        raise ValueError("give exactly one of arrivals and inflow")
    if arrivals is not None:
        arr = np.sort(np.asarray(arrivals, dtype=float).ravel())
        if not np.isfinite(arr).all():
            raise ValueError("arrivals must be finite")
        return arr
    q = float(inflow)  # type: ignore[arg-type]
    if not q > 0:
        raise ValueError("inflow must be > 0 (veh/s)")
    if not poisson:
        reg: FloatArray = np.asarray(np.arange(0.0, duration, 1.0 / q), dtype=float)
        return reg
    out: list[float] = []
    t = rng.exponential(1.0 / q)
    while t < duration:
        out.append(t)
        t += rng.exponential(1.0 / q)
    return np.array(out)


def simulate_road(model: Any, road_length: float, *, duration: float,
                  inflow: float | None = None, arrivals: ArrayLike | None = None,
                  poisson: bool = False, dt: float = 0.1, params: Any = None,
                  length: ArrayLike = 5.0, v_entry: float | None = None,
                  min_entry_speed: float = 0.0, downstream: LeaderInput | None = None,
                  scheme: str = "ballistic", reaction_time: float = 0.0,
                  noise: Noise | None = None, seed: Any = None,
                  record_every: int = 1) -> RoadSimulation:  # fmt: skip
    """Simulate an open single-lane road (see the module docstring).

    Args:
        model: Model with an acceleration form.
        road_length: Exit position (m).
        duration: Simulated time (s).
        inflow: Demand (veh/s), constant headways or Poisson (``poisson=True``, seeded).
        arrivals: Arrival times (s) instead of ``inflow``.
        poisson: Poisson arrivals for ``inflow``.
        dt: Time step (s).
        params: One mapping or one per vehicle (in arrival order).
        length: Vehicle lengths (m), scalar or per vehicle.
        v_entry: Entry speed cap (m/s); default the desired speed.
        min_entry_speed: Smallest ``V_e(gap)`` admitting an entry (m/s).
        downstream: Virtual leader of the first vehicle (rear and speed).
        scheme: Update scheme.
        reaction_time: ``T_r`` (s).
        noise: Acceleration noise.
        seed: Seed of the Poisson arrivals and the noise (separate streams).
        record_every: Keep every ``k``-th step.
    """
    from trajflow.behavior.car_following.analysis import FREE_GAP, desired_speed, equilibrium_speed

    m = _inst(model)
    _check(scheme, dt, reaction_time)
    if not (road_length > 0 and duration > 0 and record_every >= 1):
        raise ValueError("need road_length > 0, duration > 0 and record_every >= 1")
    ss = np.random.SeedSequence(seed)
    s_arr, s_noise = ss.spawn(2)
    arr = _arrivals(arrivals, inflow, duration, poisson, np.random.default_rng(s_arr))
    nv = arr.size
    if nv == 0:
        raise ValueError("no vehicle arrives during the simulation")
    plist = _params(m, params, nv)
    lens = _per(length, nv, "length")
    f = _Acc(m, plist)
    caps = np.array([desired_speed(m, q) if v_entry is None else float(v_entry) for q in plist])
    nsteps = int(round(duration / dt))
    rec = np.arange(0, nsteps + 1, record_every)
    nr = rec.size
    ox, ov, oa = (np.full((nr, nv), np.nan) for _ in range(3))
    xs, vs = np.zeros(nv), np.zeros(nv)
    entered, exited = np.zeros(nv, bool), np.zeros(nv, bool)
    t_in, t_out = np.full(nv, np.nan), np.full(nv, np.nan)
    hist = _History(xs, vs, dt, reaction_time)
    nz = _NoiseGen(noise, nv, dt, s_noise)
    hit = np.zeros(nv, bool)
    first = np.full(nv, np.nan)
    if downstream is not None:
        dsx, dsv = downstream.at(dt * np.arange(nsteps + 1) - reaction_time)
        dsx_now, _ = downstream.at(dt * np.arange(nsteps + 1))
    nxt = 0
    r = 0

    def gaps(xx: FloatArray, vv: FloatArray, act: Any, k: int, lead_x: Any, lead_v: Any
             ) -> tuple[FloatArray, FloatArray]:  # fmt: skip
        ids = np.flatnonzero(act)
        g = np.full(ids.size, FREE_GAP)
        vl = vv[ids].copy()
        if ids.size:
            g[1:] = xx[ids[:-1]] - lens[ids[:-1]] - xx[ids[1:]]
            vl[1:] = vv[ids[:-1]]
            if lead_x is not None and lead_x[k] > xx[ids[0]]:
                g[0] = lead_x[k] - xx[ids[0]]
                if lead_v is not None:
                    vl[0] = lead_v[k]
        return g, vl

    for k in range(nsteps + 1):
        tk = k * dt
        act = entered & ~exited
        # entry (one per step, FIFO)
        if nxt < nv and arr[nxt] <= tk + 1e-9:
            ids = np.flatnonzero(act)
            if ids.size:
                g_in = float(xs[ids[-1]] - lens[ids[-1]])
            elif downstream is not None and dsx_now[k] > 0:
                g_in = float(dsx_now[k])
            else:
                g_in = FREE_GAP
            ve = float(equilibrium_speed(m, g_in, plist[nxt])) if g_in > 0 else 0.0
            if g_in > 0 and ve >= min_entry_speed:
                xs[nxt], vs[nxt] = 0.0, min(caps[nxt], ve)
                hist.fill(nxt, 0.0, vs[nxt])
                entered[nxt], t_in[nxt] = True, tk
                nxt += 1
                act = entered & ~exited
        ids = np.flatnonzero(act)
        g_now, _ = gaps(xs, vs, act, k, dsx_now if downstream is not None else None, None)
        new = np.zeros(nv, bool)
        new[ids] = (g_now <= 0) & ~hit[ids]
        first[new] = tk
        hit |= new
        dx, dv = hist.delayed()
        ak = np.zeros(nv)
        if ids.size:
            gd, vld = gaps(dx, dv, act, k, dsx if downstream is not None else None,
                           dsv if downstream is not None else None)  # fmt: skip
            ak[ids] = f(ids, gd, dv[ids], vld) + nz()[ids]
        if r < nr and rec[r] == k:
            ox[r, ids], ov[r, ids], oa[r, ids] = xs[ids], vs[ids], ak[ids]
            r += 1
        if k == nsteps:
            break
        if ids.size:
            xn, vn = _step(xs[ids], vs[ids], ak[ids], dt, scheme)
            xs[ids], vs[ids] = xn, vn
        hist.push(xs, vs)
        out = act & (xs > road_length)
        t_out[out] = tk + dt
        exited |= out
    t_rec = np.asarray(rec * dt, dtype=np.float64)
    return RoadSimulation(t_rec, ox, ov, oa, arr, t_in, t_out, float(road_length), lens,
                          m.name, plist, hit, first,
                          {"dt": dt, "scheme": scheme, "reaction_time": reaction_time,
                           "noise": None if noise is None else vars(noise).copy(), "seed": seed,
                           "inflow": inflow, "poisson": poisson, "v_entry": v_entry,
                           "min_entry_speed": min_entry_speed,
                           "downstream": downstream is not None,
                           "entry_rule": "FIFO point queue, one entry per step, when "
                                         "V_e(gap) >= min_entry_speed; speed min(v_entry, "
                                         "V_e(gap))",
                           "record_every": record_every})  # fmt: skip
