r"""Car-following models with one interface, and their inputs from observed episodes.

>>> from trajflow.behavior.car_following import IDM, LeaderInput
>>> import numpy as np
>>> t = np.arange(0, 10, 0.1)
>>> leader = LeaderInput(t, 30 + 20 * t, np.full(t.size, 20.0))
>>> sim = IDM().simulate(leader, x0=0.0, v0=20.0)
>>> bool(sim.collided)
False

See :mod:`.base` for the quantities, sign conventions and update schemes, :mod:`.models` for the
models (IDM, Gipps, Newell, OVM), :mod:`.library` for more models (FVDM, GHR, IIDM, ACC,
Krauss, Van Aerde, nonlinear Newell), :mod:`.wiedemann` for the Wiedemann W-74 and W-99
action-point models, :mod:`.human` for the human-driver extensions (estimation errors,
temporal and multi-anticipation; the Human Driver Model), :mod:`.cellular` for the
Nagel-Schreckenberg automaton, :mod:`.episodes` for inputs built from
:func:`trajflow.following.following_pairs` and :mod:`.compare` for batch simulation and
observed-versus-simulated comparison, :mod:`.analysis` for equilibrium, fundamental diagram,
stability and fact sheets, :mod:`.simulation` for platoons, ring and open roads (with reaction
time and acceleration noise) and :mod:`.scenarios` for benchmark scenarios.
"""

from trajflow.behavior.car_following.analysis import (
    FREE_GAP,
    EquilibriumFD,
    FactSheet,
    LinearStability,
    PlatoonResponse,
    StabilityDiagram,
    desired_speed,
    equilibrium_fd,
    equilibrium_gap,
    equilibrium_speed,
    fact_sheet,
    has_acceleration,
    linear_stability,
    platoon_response,
    stability_diagram,
    transfer_function,
)
from trajflow.behavior.car_following.base import (
    GAP_FLOOR,
    SCHEMES,
    CarFollowingModel,
    LeaderInput,
    Param,
    Simulation,
    validate_model_class,
)
from trajflow.behavior.car_following.cellular import CASimulation, nagel_schreckenberg
from trajflow.behavior.car_following.compare import MEASURES, Comparison, compare, simulate_episodes
from trajflow.behavior.car_following.episodes import (
    RESAMPLING,
    EpisodeData,
    common_grid,
    episode_data,
    grid_step,
    resample,
    split_in_time,
)
from trajflow.behavior.car_following.human import HumanDriver, hdm
from trajflow.behavior.car_following.library import (
    ACC,
    FVDM,
    GHR,
    IIDM,
    Krauss,
    NewellNonlinear,
    VanAerde,
)
from trajflow.behavior.car_following.models import IDM, MODELS, OVM, Gipps, Newell, get_model
from trajflow.behavior.car_following.scenarios import (
    SCENARIOS,
    Scenario,
    run_scenarios,
    scenario_metrics,
)
from trajflow.behavior.car_following.simulation import (
    Noise,
    Platoon,
    RingSimulation,
    RoadSimulation,
    simulate_platoon,
    simulate_ring,
    simulate_road,
)
from trajflow.behavior.car_following.wiedemann import REGIMES, Wiedemann74, Wiedemann99

__all__ = [
    "HumanDriver",
    "NewellNonlinear",
    "REGIMES",
    "VanAerde",
    "Wiedemann74",
    "Wiedemann99",
    "hdm",
    "nagel_schreckenberg",
    "Krauss",
    "IIDM",
    "GHR",
    "FVDM",
    "CASimulation",
    "ACC",
    "CarFollowingModel",
    "Comparison",
    "EpisodeData",
    "EquilibriumFD",
    "FREE_GAP",
    "FactSheet",
    "GAP_FLOOR",
    "Gipps",
    "IDM",
    "LeaderInput",
    "LinearStability",
    "MEASURES",
    "MODELS",
    "Newell",
    "Noise",
    "OVM",
    "Param",
    "Platoon",
    "PlatoonResponse",
    "RESAMPLING",
    "RingSimulation",
    "RoadSimulation",
    "SCENARIOS",
    "SCHEMES",
    "Scenario",
    "Simulation",
    "StabilityDiagram",
    "common_grid",
    "compare",
    "desired_speed",
    "episode_data",
    "equilibrium_fd",
    "equilibrium_gap",
    "equilibrium_speed",
    "fact_sheet",
    "get_model",
    "grid_step",
    "has_acceleration",
    "linear_stability",
    "platoon_response",
    "resample",
    "run_scenarios",
    "scenario_metrics",
    "simulate_episodes",
    "simulate_platoon",
    "simulate_ring",
    "simulate_road",
    "split_in_time",
    "stability_diagram",
    "transfer_function",
    "validate_model_class",
]
