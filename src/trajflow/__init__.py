"""trajflow: trajectory-based traffic analysis, from surrogate safety to traffic flow.

The top level keeps the safety indicators of 0.1.0 (TTC, Time Advantage, T2 and Time Gap for
arbitrary approach angles, exact on a time-time conflict polygon); ``trajflow.safety`` gathers all
SSM modules. Other parts: ``catalog``/``datasets``/``io``/``quality``/``preprocessing``, ``context``
and ``maps``, ``flow``, ``behavior`` (car following, lane change, gap acceptance), ``fitting``,
``optim``, ``ml``, ``energy``; extension points in ``registry`` and ``testing``.
"""

from trajflow.disturbance import DisturbanceSet, disturbance_set, form_probability
from trajflow.geometry import rectangle, rectangle_corners
from trajflow.margins import lateral_margin
from trajflow.severity import delta_v, extended_delta_v
from trajflow.stories import Story, first_contact, profile
from trajflow.timetime import Indicators, conflict_polygon, indicators, indicators_rect

__version__ = "0.2.0"
__all__ = [
    "DisturbanceSet",
    "Indicators",
    "Story",
    "__version__",
    "conflict_polygon",
    "delta_v",
    "disturbance_set",
    "extended_delta_v",
    "first_contact",
    "form_probability",
    "indicators",
    "indicators_rect",
    "lateral_margin",
    "profile",
    "rectangle",
    "rectangle_corners",
]
