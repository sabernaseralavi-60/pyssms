"""Surrogate safety measures: one namespace for the SSM modules of the package.

Re-exports the public names of ``timetime``, ``ssm1d``, ``severity``, ``contact``, ``margins``,
``stories``, ``disturbance``, ``escape``, ``hierarchy``, ``process``, ``scenario``, ``bank`` and
``calibration`` (each module stays importable at its old path; nothing is copied). This is the
import path the safety part keeps if the framework gets a new distribution name.
"""

from __future__ import annotations

from trajflow.bank import (
    ConflictBank,
    available_banks,
    concat_banks,
    extract_conflicts,
    load_conflict_bank,
    load_summary,
    save_bank,
)
from trajflow.calibration import (
    Scales,
    calibrate_scales,
    unhindered_ids,
)
from trajflow.contact import (
    FACES,
    AvoidedContact,
    Contact,
    avoided_contact_faces,
    contact_faces,
)
from trajflow.disturbance import (
    DisturbanceSet,
    disturbance_set,
    form_probability,
)
from trajflow.escape import (
    required_braking,
    virtual_clock,
)
from trajflow.hierarchy import (
    Hierarchy,
    build_hierarchy,
    closing_speed_at_minimum,
    plot_hierarchy,
)
from trajflow.margins import (
    lateral_margin,
)
from trajflow.process import (
    HYDEN_ZONE_WIDTH,
    Encounter,
    braking_onset,
    candidate_pairs,
    conflict_type,
    encounters,
    hyden_braking_limit,
    hyden_serious_conflict,
    hyden_severity_zone,
    hyden_uniform_severity_ta,
    hyden_zone_offset,
    observed_pet,
    pair_series,
    swedish_pair,
    tet_tit,
)
from trajflow.scenario import (
    ScenarioSummary,
    compare_scenarios,
    following_measures,
    summarize_scenario,
)
from trajflow.severity import (
    INJURY_COEFFICIENTS,
    MASS_RATIO_TO_CAR,
    delta_v,
    extended_closing_speed,
    extended_delta_v,
    injury_risk,
    reduced_velocity,
    safe_closing_speed,
)
from trajflow.ssm1d import (
    dcia,
    drac,
    mdrac,
    mpsd,
    psd,
    sdi,
    ttc_poly,
    ttcd,
)
from trajflow.stories import (
    Story,
    first_contact,
    overlap_rows,
    profile,
)
from trajflow.timetime import (
    Indicators,
    conflict_polygon,
    constraint_rows,
    indicators,
    indicators_rect,
)

__all__ = [
    "AvoidedContact",
    "ConflictBank",
    "Contact",
    "DisturbanceSet",
    "Encounter",
    "FACES",
    "HYDEN_ZONE_WIDTH",
    "Hierarchy",
    "INJURY_COEFFICIENTS",
    "Indicators",
    "MASS_RATIO_TO_CAR",
    "Scales",
    "ScenarioSummary",
    "Story",
    "available_banks",
    "avoided_contact_faces",
    "braking_onset",
    "build_hierarchy",
    "calibrate_scales",
    "candidate_pairs",
    "closing_speed_at_minimum",
    "compare_scenarios",
    "concat_banks",
    "conflict_polygon",
    "conflict_type",
    "constraint_rows",
    "contact_faces",
    "dcia",
    "delta_v",
    "disturbance_set",
    "drac",
    "encounters",
    "extended_closing_speed",
    "extended_delta_v",
    "extract_conflicts",
    "first_contact",
    "following_measures",
    "form_probability",
    "hyden_braking_limit",
    "hyden_serious_conflict",
    "hyden_severity_zone",
    "hyden_uniform_severity_ta",
    "hyden_zone_offset",
    "indicators",
    "indicators_rect",
    "injury_risk",
    "lateral_margin",
    "load_conflict_bank",
    "load_summary",
    "mdrac",
    "mpsd",
    "observed_pet",
    "overlap_rows",
    "pair_series",
    "plot_hierarchy",
    "profile",
    "psd",
    "reduced_velocity",
    "required_braking",
    "safe_closing_speed",
    "save_bank",
    "sdi",
    "summarize_scenario",
    "swedish_pair",
    "tet_tit",
    "ttc_poly",
    "ttcd",
    "unhindered_ids",
    "virtual_clock",
]
