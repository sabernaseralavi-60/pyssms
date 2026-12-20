r"""Nagel-Schreckenberg cellular automaton on a ring (Nagel and Schreckenberg, 1992).

The ring has ``n_cells`` cells of length ``cell_length`` (m); each vehicle occupies one cell and
has an integer speed in cells per step (``dt`` seconds). One step updates all vehicles in
parallel:

1. acceleration ``v = min(v + 1, v_max)``;
2. braking ``v = min(v, d)``, ``d`` the number of empty cells ahead;
3. randomisation: with probability ``p``, ``v = max(v - 1, 0)``;
4. motion ``x = x + v``.

With ``p = 0`` the stationary flow is ``min(rho v_max, 1 - rho)`` vehicles per step for the
density ``rho`` in vehicles per cell (checked in the tests). Defaults ``v_max = 5``,
``cell_length = 7.5 m``, ``dt = 1 s`` are those of the original paper; ``p`` is illustrative.
Positions are the cell index times ``cell_length`` (the cell's upstream end), unwrapped, so
:meth:`CASimulation.to_trajectories` feeds :mod:`trajflow.flow` directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from trajflow.geometry import FloatArray
from trajflow.summary import Describable

__all__ = ["CASimulation", "nagel_schreckenberg"]

#: Initial placements of :func:`nagel_schreckenberg`.
PLACEMENTS = ("random", "uniform", "jam")


@dataclass(frozen=True)
class CASimulation(Describable):
    """Run of :func:`nagel_schreckenberg`.

    Attributes:
        t: Recorded times (s).
        cells: Unwrapped cell index per time and vehicle ``(n_t, n)`` (int).
        speed_cells: Speed in cells per step ``(n_t, n)`` (int), applied to reach ``cells``.
        n_cells: Ring length in cells.
        cell_length: Cell length (m).
        dt: Step (s).
        settings: Parameters, seed, placement, warm-up.
        provenance: ``"simulated"``.
    """

    t: FloatArray
    cells: Any
    speed_cells: Any
    n_cells: int
    cell_length: float
    dt: float
    settings: dict[str, Any] = field(default_factory=dict)
    provenance: str = "simulated"

    @property
    def x(self) -> FloatArray:
        """Unwrapped positions (m)."""
        out: FloatArray = self.cells * self.cell_length
        return out

    @property
    def v(self) -> FloatArray:
        """Speeds (m/s)."""
        out: FloatArray = self.speed_cells * (self.cell_length / self.dt)
        return out

    @property
    def density(self) -> float:
        """Vehicles per metre."""
        return float(self.cells.shape[1] / (self.n_cells * self.cell_length))

    @property
    def flow(self) -> float:
        """Time-mean flow (veh/s): moved cells per step over the ring, averaged over time."""
        return float(self.speed_cells[1:].sum(axis=1).mean()) / (self.n_cells * self.dt)

    @property
    def mean_speed(self) -> float:
        """Space-mean speed (m/s) over all recorded steps after the first."""
        return float(self.v[1:].mean())

    def to_trajectories(self) -> Any:
        """Unwrapped trajectories as :class:`~trajflow.trajectories.Trajectories`."""
        from trajflow.behavior.car_following.simulation import _traj

        n = self.cells.shape[1]
        return _traj(self.t, self.x, self.v, np.full(n, self.cell_length), "trajflow NaSch ring")


def nagel_schreckenberg(n_cells: int, n_vehicles: int, *, steps: int, v_max: int = 5,
                        p: float = 0.25, cell_length: float = 7.5, dt: float = 1.0,
                        placement: str = "random", warmup: int = 0,
                        seed: Any = None) -> CASimulation:  # fmt: skip
    """Run the automaton (see the module docstring).

    Args:
        n_cells: Ring length in cells.
        n_vehicles: Number of vehicles (``1 <= n_vehicles <= n_cells``).
        steps: Recorded steps after the warm-up.
        v_max: Maximum speed (cells per step).
        p: Randomisation probability.
        cell_length: Cell length (m).
        dt: Step (s).
        placement: ``"random"`` cells, ``"uniform"`` spacing, or a compact ``"jam"``; all start
            at speed 0.
        warmup: Steps run and discarded before recording.
        seed: Seed of the placement and the randomisation.
    """
    if not 1 <= n_vehicles <= n_cells:
        raise ValueError("need 1 <= n_vehicles <= n_cells")
    if steps < 1 or warmup < 0 or v_max < 1 or not 0.0 <= p <= 1.0:
        raise ValueError("need steps >= 1, warmup >= 0, v_max >= 1 and 0 <= p <= 1")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
    rng = np.random.default_rng(seed)
    pos: Any
    if placement == "random":
        pos = np.sort(rng.choice(n_cells, n_vehicles, replace=False)).astype(np.int64)
    elif placement == "uniform":
        pos = np.floor(np.arange(n_vehicles) * n_cells / n_vehicles).astype(np.int64)
    else:
        pos = np.arange(n_vehicles, dtype=np.int64)
    vel: Any = np.zeros(n_vehicles, dtype=np.int64)
    cells = np.empty((steps + 1, n_vehicles), dtype=np.int64)
    speeds = np.empty((steps + 1, n_vehicles), dtype=np.int64)
    for k in range(warmup + steps + 1):
        if k >= warmup:
            cells[k - warmup], speeds[k - warmup] = pos, vel
        if k == warmup + steps:
            break
        ahead = np.roll(pos, -1)
        ahead[-1] += n_cells
        free = ahead - pos - 1  # empty cells ahead (vehicles keep their order)
        vel = np.minimum(np.minimum(vel + 1, v_max), free)
        vel = np.where(rng.random(n_vehicles) < p, np.maximum(vel - 1, 0), vel)
        pos = pos + vel
        if pos[-1] - pos[0] >= n_cells:  # keep the ring order: the last vehicle stays behind
            raise RuntimeError("ring order violated")  # pragma: no cover
    t = dt * np.arange(steps + 1, dtype=float)
    settings = {"v_max": v_max, "p": p, "placement": placement, "warmup": warmup, "seed": seed,
                "model": "Nagel-Schreckenberg (1992)"}  # fmt: skip
    return CASimulation(t, cells, speeds, int(n_cells), float(cell_length), float(dt), settings)
