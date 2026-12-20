r"""Batch simulation over observed episodes and observed-versus-simulated comparison.

:func:`simulate_episodes` runs one model with one parameter set against the observed leader of
every episode, from the observed initial position and speed of the follower.
:func:`compare` aligns an episode and its simulation sample by sample:

* ``gap``: clear gap (m), observed ``EpisodeData.gap`` against ``Simulation.gap``;
* ``speed``: follower speed (m/s);
* ``acceleration``: follower acceleration (m/s^2); the observed one is the source's value and
  may be NaN; the simulated one is the acceleration applied from each sample to the next.

Errors are ``simulated - observed``. Samples where either value is not finite are *missing*: they
are excluded (never filled) and counted in :attr:`Comparison.n_valid`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from trajflow.behavior.car_following.base import CarFollowingModel, Simulation
from trajflow.behavior.car_following.episodes import EpisodeData
from trajflow.geometry import BoolArray, FloatArray
from trajflow.summary import Describable

__all__ = ["MEASURES", "Comparison", "compare", "simulate_episodes"]

#: Quantities that can be compared, with their units.
MEASURES = {"gap": "m", "speed": "m/s", "acceleration": "m/s^2"}


@dataclass(frozen=True)
class Comparison(Describable):
    """One episode, observed and simulated on the same time grid.

    Attributes:
        episode: Episode number.
        t: Time (s).
        observed: ``{measure: array}`` of observed values.
        simulated: ``{measure: array}`` of simulated values.
        collided: Whether the simulated follower reached ``gap <= 0``.
        t_collision: First simulated time with ``gap <= 0`` (s), NaN if none.
    """

    episode: int
    t: FloatArray
    observed: Mapping[str, FloatArray]
    simulated: Mapping[str, FloatArray]
    collided: bool
    t_collision: float

    def _check(self, measure: str) -> None:
        if measure not in MEASURES:
            raise KeyError(f"measure must be one of {tuple(MEASURES)}")

    def valid(self, measure: str) -> BoolArray:
        """Boolean mask of samples where both values of ``measure`` are finite."""
        self._check(measure)
        out: BoolArray = np.isfinite(self.observed[measure]) & np.isfinite(self.simulated[measure])
        return out

    def error(self, measure: str) -> FloatArray:
        """``simulated - observed`` of ``measure`` at the valid samples only."""
        m = self.valid(measure)
        out: FloatArray = self.simulated[measure][m] - self.observed[measure][m]
        return out

    def n_valid(self, measure: str) -> int:
        """Number of valid samples of ``measure``."""
        return int(self.valid(measure).sum())


def compare(episode: EpisodeData, sim: Simulation) -> Comparison:
    """Align ``episode`` and its simulation (see the module docstring).

    Raises:
        ValueError: The two do not share the same time grid.
    """
    if sim.t.shape != episode.leader.t.shape or not np.allclose(sim.t, episode.leader.t):
        raise ValueError("simulation and episode are not on the same time grid")
    obs = {"gap": episode.gap, "speed": episode.v, "acceleration": episode.a}
    simd = {"gap": sim.gap, "speed": sim.v, "acceleration": sim.a}
    return Comparison(episode.episode, sim.t, obs, simd, sim.collided, sim.t_collision)


def simulate_episodes(
    model: CarFollowingModel,
    episodes: Sequence[EpisodeData],
    params: Mapping[str, float] | None = None,
    scheme: str | None = None,
) -> list[Simulation]:
    """Simulate ``model`` against every episode's observed leader.

    Args:
        model: The model.
        episodes: Observed episodes (:func:`~.episodes.episode_data`).
        params: One parameter set for all episodes (defaults filled in and checked once).
        scheme: Update scheme; ``None`` uses the model's default (``"ballistic"`` for
            acceleration models, ``"native"`` for Gipps and Newell).
    """
    p = model.check(params)
    if scheme is None:
        return [model.simulate(e.leader, e.x0, e.v0, p) for e in episodes]
    return [model.simulate(e.leader, e.x0, e.v0, p, scheme=scheme) for e in episodes]
