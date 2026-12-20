"""Gap extractors: configured procedures that turn trajectories into :class:`.GapObservations`.

An extractor has a ``name``, JSON-serialisable ``settings`` and ``extract(traj)``. Built-ins:

* :class:`YieldLineExtractor` (``yield_lines``): passages through decision, entry and conflict
  lines of :class:`.YieldApproach` objects (roundabout entries, minor approaches);
* :class:`AdjacentGapExtractor` (``adjacent_gaps``): lead/lag pairs in the target lane of a
  merge (:mod:`.merges`);
* :class:`LaneDropExtractor` (``lane_drops``): the same at every lane drop of a Lanelet2 map
  (:func:`trajflow.maps.lane_drops`, :func:`.lanelet_merge_gaps`), stacked.

New extractors are registered in :data:`GAP_EXTRACTORS` (entry-point group
``trajflow.gap_extractors``) and checked with :func:`trajflow.testing.check_gap_extractor`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from trajflow.behavior.gap_acceptance.gaps import GapObservations
from trajflow.behavior.gap_acceptance.merges import (
    adjacent_gaps,
    lanelet_merge_gaps,
    merge_subjects,
)
from trajflow.behavior.gap_acceptance.sites import YieldApproach, approach_gaps, concat_gaps
from trajflow.registry import Registry

__all__ = ["GAP_EXTRACTORS", "AdjacentGapExtractor", "LaneDropExtractor", "YieldLineExtractor"]


class YieldLineExtractor:
    """Lags and gaps at yield approaches (:func:`.approach_gaps` for each, stacked).

    Args:
        approaches: The approaches (from :func:`.yield_approaches` or
            :meth:`.YieldApproach.from_dict`).
        prefix: Prepended to the subject ids together with the approach name
            (``"<prefix><approach>/<uid>"``).
        **kwargs: Passed to :func:`.approach_gaps`.
    """

    name = "yield_lines"

    def __init__(self, approaches: Sequence[YieldApproach], prefix: str = "",
                 **kwargs: Any) -> None:  # fmt: skip
        """Store the configuration."""
        if not approaches:
            raise ValueError("no approaches")
        self.approaches, self.prefix, self.kwargs = list(approaches), prefix, kwargs

    @property
    def settings(self) -> dict[str, Any]:
        """The configuration (approach names; full lines are in the result's settings)."""
        return {"approaches": [a.name for a in self.approaches], "prefix": self.prefix,
                **{k: v if isinstance(v, (int, float, str)) else list(v)
                   for k, v in self.kwargs.items()}}  # fmt: skip

    def extract(self, traj: Any) -> GapObservations:
        """Observations of every approach, stacked (empty approaches kept in the settings)."""
        parts = [approach_gaps(traj, a, prefix=f"{self.prefix}{a.name}/", **self.kwargs)
                 for a in self.approaches]  # fmt: skip
        out = concat_gaps(parts)
        out.settings["extractor"] = {"name": self.name, **self.settings}
        return out


class AdjacentGapExtractor:
    """Adjacent gaps at a merge (:func:`.merge_subjects` then :func:`.adjacent_gaps`).

    Args:
        ramp_lane: Lane id of the ramp (acceleration lane) in ``lane_column``.
        target_lane: Lane id the subjects merge into.
        lane_column: Lane column of the trajectories.
        axis: Longitudinal coordinate (``"x"`` or ``"y"``).
        sign: Direction of travel along it (default: inferred from the target lane).
        merge_start: Start of the merge area on ``s`` or ``"first_observed"``.
        prefix: Prepended to subject ids (``"<prefix><uid>"``).
        **kwargs: Passed to :func:`.adjacent_gaps`.
    """

    name = "adjacent_gaps"

    def __init__(self, ramp_lane: int, target_lane: int, lane_column: str = "lane_id",
                 axis: str = "y", sign: int | None = None,
                 merge_start: float | str = "first_observed", prefix: str = "",
                 **kwargs: Any) -> None:  # fmt: skip
        """Store the configuration."""
        self.ramp_lane, self.target_lane, self.lane_column = ramp_lane, target_lane, lane_column
        self.axis, self.sign, self.merge_start = axis, sign, merge_start
        self.prefix, self.kwargs = prefix, kwargs

    @property
    def settings(self) -> dict[str, Any]:
        """The configuration."""
        return {"ramp_lane": self.ramp_lane, "target_lane": self.target_lane,
                "lane_column": self.lane_column, "axis": self.axis, "sign": self.sign,
                "merge_start": self.merge_start, "prefix": self.prefix,
                **{k: v if isinstance(v, (int, float, str)) or v is None else list(v)
                   for k, v in self.kwargs.items()}}  # fmt: skip

    def extract(self, traj: Any) -> GapObservations:
        """Observations of every subject of the merge."""
        ms = merge_subjects(traj, self.ramp_lane, self.target_lane, self.lane_column, self.axis,
                            self.sign, self.merge_start)  # fmt: skip
        out = adjacent_gaps(traj, ms, **self.kwargs)
        if self.prefix:
            out = _prefixed(out, self.prefix)
        out.settings["extractor"] = {"name": self.name, **self.settings}
        return out


class LaneDropExtractor:
    """Adjacent gaps at the lane drops of a Lanelet2 map (:func:`.lanelet_merge_gaps` for each
    :class:`trajflow.maps.LaneDrop`, stacked with :func:`.concat_gaps`; subjects prefixed by
    ``"<ending lanelet>/"``).

    Args:
        lmap: The map of the recording.
        drops: The drops (default: all of :func:`trajflow.maps.lane_drops` with ``drop_options``).
        lanelet_column: Lanelet id column of the trajectories.
        merge_start: As in :func:`.lanelet_merge_gaps`.
        prefix: Prefix of subject ids (before the drop's prefix).
        drop_options: Options of :func:`trajflow.maps.lane_drops`.
        **kwargs: Passed to :func:`.adjacent_gaps`.
    """  # noqa: D205

    name = "lane_drops"

    def __init__(self, lmap: Any, drops: Sequence[Any] | None = None,
                 lanelet_column: str = "lanelet_id", merge_start: float | str = "map",
                 prefix: str = "", drop_options: dict[str, Any] | None = None,
                 **kwargs: Any) -> None:  # fmt: skip
        """Store the configuration (and find the drops when none are given)."""
        from trajflow.maps import lane_drops

        self.lmap, self.lanelet_column, self.merge_start = lmap, lanelet_column, merge_start
        self.prefix, self.drop_options, self.kwargs = prefix, dict(drop_options or {}), kwargs
        self.drops = list(drops) if drops is not None else lane_drops(lmap, **self.drop_options)[0]

    @property
    def settings(self) -> dict[str, Any]:
        """The configuration."""
        return {"map": self.lmap.settings.get("file", ""),
                "drops": [d.describe() for d in self.drops],
                "lanelet_column": self.lanelet_column, "merge_start": self.merge_start,
                "prefix": self.prefix, "drop_options": self.drop_options,
                **{k: v if isinstance(v, (int, float, str)) or v is None else list(v)
                   for k, v in self.kwargs.items()}}  # fmt: skip

    def extract(self, traj: Any) -> GapObservations:
        """Observations of every subject at every drop."""
        if not self.drops:
            raise ValueError("no lane drops")
        parts = [_prefixed(lanelet_merge_gaps(traj, self.lmap, d, self.lanelet_column,
                                              self.merge_start, **self.kwargs),
                           f"{self.prefix}{d.ending}/") for d in self.drops]  # fmt: skip
        out = concat_gaps(parts)
        out.settings["extractor"] = {"name": self.name, **self.settings}
        return out


def _prefixed(obs: GapObservations, prefix: str) -> GapObservations:
    def p(a: Any) -> Any:
        return np.asarray([f"{prefix}{u}" for u in np.asarray(a).tolist()], dtype=object)

    return GapObservations(p(obs.subject), obs.kind, obs.order, obs.size, obs.accepted,
                           obs.start, obs.end, obs.size_censored, obs.wait,
                           obs.n_rejected_before, obs.group, obs.covariates,
                           {**obs.subjects, "subject": p(obs.subjects["subject"])},
                           obs.settings)  # fmt: skip


def _validate(obj: Any) -> None:
    if not (isinstance(getattr(obj, "name", None), str) and hasattr(obj, "extract")):
        raise TypeError("a gap extractor needs a string 'name' and extract(traj)")


#: Gap extractors by name; extend with ``GAP_EXTRACTORS.register`` or the entry-point group
#: ``trajflow.gap_extractors``.
GAP_EXTRACTORS: Registry[Any] = Registry("gap extractor", "trajflow.gap_extractors", _validate)
for _c in (YieldLineExtractor, AdjacentGapExtractor, LaneDropExtractor):
    GAP_EXTRACTORS._builtin(_c.name, _c)
