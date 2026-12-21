"""Build the P1-highD universe and freeze it (run once, before any data run; then commit).

Usage: ``python studies/p1_highd_ssm1d/make_universe.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from trajflow.experiments import Dimension, Universe, freeze  # noqa: E402

INDICATORS = {
    "ttc1": {"measure": "ttc1", "kind": "time", "critical": "below", "story": "constant speeds"},
    "ttc2": {"measure": "ttc2", "kind": "time", "critical": "below",
             "story": "constant accelerations"},
    "ttcd": {"measure": "ttcd", "kind": "time", "critical": "below", "story": "braking leader"},
    "drac": {"measure": "drac", "kind": "decel", "critical": "above", "story": "constant speeds"},
    "mdrac": {"measure": "mdrac", "kind": "decel", "critical": "above",
              "story": "constant speeds, follower reaction"},
    "psd": {"measure": "psd", "kind": "psd", "critical": "below", "story": "leader stopped"},
    "mpsd": {"measure": "mpsd", "kind": "psd", "critical": "below",
             "story": "leader stopped, follower reaction"},
}
PARAMS = {"p1": {"reaction": 1.0, "dec_l": 6.0, "dec_f": 6.0},
          "p2": {"reaction": 1.5, "dec_l": 4.0, "dec_f": 4.0}}
# levels from lenient (most pair-frames critical) to strict; time in s, decel in m/s^2, psd ratio
THRESHOLDS = {"L1": {"time": 3.0, "decel": 2.5, "psd": 1.5},
              "L2": {"time": 2.0, "decel": 3.35, "psd": 1.25},
              "L3": {"time": 1.5, "decel": 4.0, "psd": 1.0},
              "L4": {"time": 1.0, "decel": 5.0, "psd": 0.75}}


def universe() -> Universe:
    """The P1-highD universe (indicator x story parameters x threshold level)."""
    dims = [
        Dimension("indicator", INDICATORS, "Car-following measure (trajflow.ssm1d) and its story",
                  "P1 D1/D2 (1-D measures, following pairs only); Naseralavi et al. 2025, "
                  "doi:10.3390/futuretransp5030086"),
        Dimension("params", PARAMS, "Reaction time (s) and braking (m/s^2) of the story",
                  "P1 D2: (reaction, deceleration) in {(1.0, 6), (1.5, 4)}"),
        Dimension("threshold", THRESHOLDS, "Critical threshold level per kind of measure",
                  "P1 D3: TTC 1.0/1.5/2.0/3.0 s; DRAC 3.35 m/s^2 and neighbours; PSD < 1 "
                  "(cannot stop in time) and neighbours"),
    ]
    # measures without story parameters: p2 would duplicate p1
    exclude = [{"indicator": ["ttc1", "ttc2", "drac"], "params": ["p2"]}]
    return Universe(dims, exclude, name="p1-highd-ssm1d",
                    description="P1 first frozen universe: 1-D car-following measures on the 60 "
                    "highD recordings (6 sites, one freeway family). Fixed: provider's leader "
                    "(D6), no smoothing (D5), 1-s sampling; horizon (D4) has no effect for "
                    "thresholds <= 3 s. Aggregations (D7) are outcomes. Estimands E2-E4 per "
                    "outcome over sites; bootstrap over recordings within site.")


if __name__ == "__main__":
    print(freeze(universe(), HERE / "universe.yaml"))
