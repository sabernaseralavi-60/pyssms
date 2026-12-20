"""Lane changing: event detection, MOBIL decisions, and discrete lane choice (MNL).

* :mod:`.events`: :func:`detect_lane_changes` with explicit noise handling (interruptions,
  flicker, boundary, no lateral shift) and definitions of crossing, side, start and end;
  detectors from a lane-id column or a provider's flag; :data:`PRESETS` per data set;
* :mod:`.mobil`: :class:`MOBIL` on any acceleration model, with safety and incentive criteria;
* :mod:`.situations`: :class:`LaneTopology` (lanes from the data set's coding),
  :func:`choice_situations` (decision points by a recorded :data:`DECISION_RULES` rule, stays
  sampled on a time grid, feasible alternatives with lead/lag attributes, drops counted);
* :mod:`.choice`: :class:`ChoiceData` (feasible choice sets only, alternative-specific
  coefficients, sampling weights), :class:`MNL` (transparent Newton-Raphson estimation with
  diagnostics), :func:`choice_metrics` and :func:`cross_validate_choice` on the
  leakage-checked splits of :mod:`trajflow.ml`;
* :mod:`.nested`: :class:`NestedLogit` (closed form, exact gradient, lambdas bounded for
  consistency with utility maximisation, identification counted) and :func:`likelihood_ratio`;
* :mod:`.biogeme_adapter` (optional extra ``choice``): Biogeme as an estimation engine for MNL
  and NL (cross-checks), panel mixed logit and latent-class logit, behind the same protocol;
* :mod:`.profiles`: :func:`lateral_profiles` (the detector's lateral coordinate around each
  event), shapes in :data:`LATERAL_PROFILES` (cosine, quintic, logistic, linear),
  :func:`fit_lateral_profile`, :func:`fit_lateral_profiles` (durations, peak lateral speed and
  acceleration) and :func:`compare_lateral_profiles`;
* :mod:`.compare`: :class:`MOBILChoice` (MOBIL as a classifier), :class:`ClassifierChoice`
  (scikit-learn) and :func:`compare_choice_models` (all on the same splits and metrics).

Detectors, rule-based models, choice models, decision rules and lateral profiles are extensible
through :data:`DETECTORS`, :data:`LANE_CHANGE_MODELS`, :data:`CHOICE_MODELS`,
:data:`DECISION_RULES` and :data:`LATERAL_PROFILES`
(see :mod:`trajflow.registry`).
"""

from trajflow.behavior.lane_change.biogeme_adapter import (
    BiogemeLatentClass,
    BiogemeMixedLogit,
    BiogemeMNL,
    BiogemeNestedLogit,
    BiogemeResult,
)
from trajflow.behavior.lane_change.choice import (
    CHOICE_MODELS,
    MNL,
    ChoiceData,
    MNLResult,
    alternative_specific,
    choice_metrics,
    cross_validate_choice,
)
from trajflow.behavior.lane_change.compare import (
    MOBIL_ATTRIBUTES,
    ClassifierChoice,
    MOBILChoice,
    compare_choice_models,
)
from trajflow.behavior.lane_change.events import (
    DETECTORS,
    PRESETS,
    REJECTIONS,
    FlagDetector,
    LaneChangeEvents,
    LaneIdDetector,
    detect_lane_changes,
    frame_handedness,
)
from trajflow.behavior.lane_change.mobil import (
    FREE_GAP,
    LANE_CHANGE_MODELS,
    MOBIL,
    MOBILDecision,
    Situation,
)
from trajflow.behavior.lane_change.nested import (
    NestedLogit,
    NLResult,
    likelihood_ratio,
    nested_probabilities,
)
from trajflow.behavior.lane_change.profiles import (
    LATERAL_PROFILES,
    Cosine,
    LateralFits,
    LateralProfiles,
    Linear,
    Logistic,
    Quintic,
    compare_lateral_profiles,
    fit_lateral_profile,
    fit_lateral_profiles,
    lateral_profiles,
)
from trajflow.behavior.lane_change.situations import (
    DECISION_RULES,
    DROPS,
    NGSIM_LANES,
    BeforeCrossing,
    ChoiceSituations,
    LaneTopology,
    ManeuverStart,
    choice_situations,
)

__all__ = [
    "CHOICE_MODELS",
    "DECISION_RULES",
    "DETECTORS",
    "DROPS",
    "FREE_GAP",
    "LANE_CHANGE_MODELS",
    "LATERAL_PROFILES",
    "MNL",
    "MOBIL",
    "MOBIL_ATTRIBUTES",
    "NGSIM_LANES",
    "PRESETS",
    "REJECTIONS",
    "BeforeCrossing",
    "BiogemeLatentClass",
    "BiogemeMNL",
    "BiogemeMixedLogit",
    "BiogemeNestedLogit",
    "BiogemeResult",
    "ChoiceData",
    "ChoiceSituations",
    "ClassifierChoice",
    "Cosine",
    "FlagDetector",
    "LaneChangeEvents",
    "LaneIdDetector",
    "LaneTopology",
    "LateralFits",
    "LateralProfiles",
    "Linear",
    "Logistic",
    "MNLResult",
    "MOBILChoice",
    "MOBILDecision",
    "ManeuverStart",
    "NLResult",
    "NestedLogit",
    "Quintic",
    "Situation",
    "alternative_specific",
    "choice_metrics",
    "choice_situations",
    "compare_lateral_profiles",
    "compare_choice_models",
    "cross_validate_choice",
    "detect_lane_changes",
    "fit_lateral_profile",
    "fit_lateral_profiles",
    "frame_handedness",
    "lateral_profiles",
    "likelihood_ratio",
    "nested_probabilities",
]
