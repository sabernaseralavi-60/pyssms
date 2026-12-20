"""Gap acceptance: offered lags and gaps, site lines, extractors, estimators and models.

* :mod:`.gaps`: :func:`crossing_times` (passage times through a line segment),
  :func:`offered_gaps` (lags and gaps offered to each subject between its arrival and
  departure, accepted or rejected, with left, right and size censoring counted) and
  :class:`GapObservations`;
* :mod:`.sites`: decision, entry and conflict lines of yield approaches as data
  (:class:`YieldApproach`, :func:`yield_approaches` from a Lanelet2 map's ``right_of_way``
  elements, or JSON), :func:`approach_gaps`, :func:`concat_gaps`;
* :mod:`.merges`: adjacent gaps (lead/lag pairs in the target lane) at ramp merges
  (:func:`merge_subjects`, :func:`adjacent_gaps`; on Lanelet2 lane drops such as exiD on-ramps
  :func:`lanelet_merge`, :func:`lanelet_merge_gaps`, :func:`neighbour_agreement`);
* :mod:`.overtaking`: overtaking on two-lane two-way roads (Hoogendoorn ch. 12):
  :func:`meeting_times`, :func:`relative_gap`, :func:`overtaking_gaps` (meetings of the
  passive vehicle with oncomers as the conflicting stream, gaps in distance as covariates) and
  :func:`overtaking_maneuvers` (used time and distance, net gap, margin);
* :mod:`.extractors`: :class:`YieldLineExtractor`, :class:`AdjacentGapExtractor`,
  :class:`LaneDropExtractor`, registry
  :data:`GAP_EXTRACTORS` (entry-point group ``trajflow.gap_extractors``; check with
  :func:`trajflow.testing.check_gap_extractor`);
* :mod:`.estimators`: :class:`Raff`, :class:`Greenshields`, :class:`MaximumLikelihood`
  (interval-censored, log-normal or normal, optionally with a share of drivers who never
  accept), :class:`AcceptanceModel` and
  :class:`ProbitAcceptance` (binary logit/probit with clustered errors and a delta-method
  critical gap), :func:`acceptance_choice_data` (the offers as accept/reject choice data, for
  the discrete-choice models of :mod:`trajflow.behavior.lane_change`).

Estimators are extensible through :data:`GAP_ESTIMATORS` (entry-point group
``trajflow.gap_estimators``; check with :func:`trajflow.testing.check_gap_estimator`).
"""

from trajflow.behavior.gap_acceptance.estimators import (
    GAP_ESTIMATORS,
    AcceptanceModel,
    AcceptanceResult,
    GapEstimate,
    Greenshields,
    MaximumLikelihood,
    ProbitAcceptance,
    Raff,
    acceptance_choice_data,
)
from trajflow.behavior.gap_acceptance.extractors import (
    GAP_EXTRACTORS,
    AdjacentGapExtractor,
    LaneDropExtractor,
    YieldLineExtractor,
)
from trajflow.behavior.gap_acceptance.gaps import (
    STATUSES,
    GapObservations,
    crossing_times,
    offered_gaps,
)
from trajflow.behavior.gap_acceptance.merges import (
    adjacent_gaps,
    lanelet_merge,
    lanelet_merge_gaps,
    merge_subjects,
    neighbour_agreement,
)
from trajflow.behavior.gap_acceptance.overtaking import (
    meeting_times,
    overtaking_gaps,
    overtaking_maneuvers,
    relative_gap,
)
from trajflow.behavior.gap_acceptance.sites import (
    Conflict,
    Line,
    YieldApproach,
    approach_gaps,
    concat_gaps,
    yield_approaches,
)

__all__ = [
    "GAP_ESTIMATORS",
    "GAP_EXTRACTORS",
    "STATUSES",
    "AcceptanceModel",
    "AcceptanceResult",
    "AdjacentGapExtractor",
    "Conflict",
    "GapEstimate",
    "GapObservations",
    "Greenshields",
    "LaneDropExtractor",
    "Line",
    "MaximumLikelihood",
    "ProbitAcceptance",
    "Raff",
    "YieldApproach",
    "YieldLineExtractor",
    "acceptance_choice_data",
    "adjacent_gaps",
    "approach_gaps",
    "concat_gaps",
    "crossing_times",
    "lanelet_merge",
    "lanelet_merge_gaps",
    "meeting_times",
    "merge_subjects",
    "neighbour_agreement",
    "offered_gaps",
    "overtaking_gaps",
    "overtaking_maneuvers",
    "relative_gap",
    "yield_approaches",
]
