"""Smoothing of trajectories, causal or centred, before indicators are computed.

Video- and drone-based trajectories carry measurement noise, and velocities or accelerations
obtained from them carry more (NGSIM is the well-known case, see ``docs/ngsim_notes.md``). Two
choices are offered and the difference matters:

* ``causal=True`` (default): the smoothed value at time ``t`` uses only samples up to ``t``
  (a trailing mean). This is what an on-line indicator could have known, and what a *pre-onset*
  validation needs (no information from the future leaks into the indicator). Its price is a
  **lag** of ``(window - 1) / 2`` frames: the smoothed position trails the true one, and a
  time-to-collision computed from it is slightly late.
* ``causal=False``: a centred mean, no lag, but each value uses future samples. Fine for a
  description of what happened, not for questions about what could have been foreseen.

Three filters (:data:`SMOOTHERS`): the moving average, the exponential moving average
(:func:`sema`; symmetric or one-sided) and the Savitzky-Golay filter (:func:`savitzky_golay`;
centred only, positions and their derivative from one local polynomial). None is claimed to be
the best filter; all are simple, transparent baselines, and the package does not ship a filter
tuned to one data set. :func:`trajflow.quality.consistency` measures how far positions, speeds and
accelerations agree before and after smoothing.
"""

from __future__ import annotations

import numpy as np

from trajflow.geometry import FloatArray
from trajflow.trajectories import Trajectories

__all__ = ["SMOOTHERS", "moving_average", "savitzky_golay", "sema", "smooth_trajectories"]

#: Methods of :func:`smooth_trajectories`.
SMOOTHERS = ("moving_average", "sema", "savitzky_golay")


def moving_average(values: FloatArray, window: int = 5, causal: bool = True) -> FloatArray:
    """Mean over ``window`` samples of one series (equally spaced), same length as the input.

    With ``causal=True`` the value at ``i`` is the mean of samples ``i-window+1 .. i`` (fewer at
    the start of the series: the window is truncated, never padded). With ``causal=False`` it is
    the centred mean of ``i-h .. i+h`` (``window`` must then be odd; ``h = (window-1)//2``),
    truncated at both ends.

    Args:
        values: One-dimensional series.
        window: Number of samples (>= 1).
        causal: Trailing (``True``) or centred (``False``) window.

    Returns:
        The smoothed series.
    """
    v = np.asarray(values, dtype=float)
    if window < 1:
        raise ValueError("window must be at least 1")
    if not causal and window % 2 == 0:
        raise ValueError("a centred window must be odd")
    if window == 1 or v.size == 0:
        out0: FloatArray = v.copy()
        return out0
    c = np.concatenate(([0.0], np.cumsum(v)))
    i = np.arange(v.size)
    if causal:
        lo, hi = np.maximum(i - window + 1, 0), i + 1
    else:
        h = (window - 1) // 2
        lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, v.size)
    out: FloatArray = np.asarray((c[hi] - c[lo]) / (hi - lo), dtype=float)
    return out


def sema(values: FloatArray, dt: float, tau: float, causal: bool = False) -> FloatArray:
    r"""Exponential moving average with time constant ``tau`` (s) of an equally spaced series.

    ``causal=False``: the symmetric kernel ``exp(-|t_i - t_k| / tau)`` (the sEMA used by
    Thiemann, Treiber and Kesting, 2008, for NGSIM); ``causal=True``: the one-sided kernel over
    ``t_k <= t_i`` (a lag of about ``tau``). The kernel is truncated at ``3 tau`` and normalised
    over the samples that exist, so the ends are truncated, never padded.

    Args:
        values: One-dimensional series.
        dt: Sampling step (s, ``> 0``).
        tau: Time constant (s, ``> 0``).
        causal: One-sided (``True``) or symmetric (``False``) kernel.
    """
    v = np.asarray(values, dtype=float)
    if not (dt > 0 and tau > 0):
        raise ValueError("dt and tau must be > 0")
    if v.size == 0:
        empty: FloatArray = v.copy()
        return empty
    k = int(np.ceil(3.0 * tau / dt))
    lag = np.exp(-np.arange(k + 1) * dt / tau)
    ones = np.ones(v.size)
    if causal:
        out: FloatArray = np.convolve(v, lag)[: v.size] / np.convolve(ones, lag)[: v.size]
        return out
    w = np.r_[lag[:0:-1], lag]
    num, den = np.convolve(v, w), np.convolve(ones, w)
    sym: FloatArray = np.asarray(num[k : k + v.size] / den[k : k + v.size], dtype=float)
    return sym


def savitzky_golay(values: FloatArray, window: int = 11, order: int = 3, deriv: int = 0,
                   dt: float = 1.0) -> FloatArray:  # fmt: skip
    r"""Savitzky-Golay filter (centred local least-squares polynomial) of an equally spaced series.

    Each value (or its ``deriv``-th derivative, divided by ``dt^deriv``) comes from the polynomial
    of degree ``order`` fitted by least squares to the ``window`` samples centred on it; within
    ``window // 2`` samples of an end the polynomial of the first or last full window is used
    (no padding). Non-causal by construction. Implemented with numpy only.

    Raises:
        ValueError: ``window`` even or ``<= order``, ``deriv > order``, or the series shorter
            than ``window``.
    """
    v = np.asarray(values, dtype=float)
    if window % 2 == 0 or window <= order or order < 0 or not 0 <= deriv <= order or dt <= 0:
        raise ValueError("need an odd window > order >= deriv >= 0 and dt > 0")
    if v.size < window:
        raise ValueError(f"series of {v.size} samples is shorter than the window {window}")
    h = window // 2
    z = np.arange(-h, h + 1, dtype=float)
    pinv = np.linalg.pinv(np.vander(z, order + 1, increasing=True))  # rows: polynomial coefs

    def basis(at: FloatArray) -> FloatArray:  # d^deriv/dz^deriv of z^j at the offsets
        j = np.arange(order + 1)
        fac = np.array([np.prod(np.arange(jj - deriv + 1, jj + 1)) if jj >= deriv else 0.0
                        for jj in j])  # fmt: skip
        pw = np.maximum(j - deriv, 0)
        out_b: FloatArray = fac[None, :] * np.power(at[:, None], pw[None, :])
        return out_b

    centre = (basis(np.zeros(1)) @ pinv)[0]  # weights of the centre value
    out: FloatArray = np.empty(v.size)
    out[h : v.size - h] = np.convolve(v, centre[::-1], mode="valid")
    edge = basis(z) @ pinv  # value at each offset of a full window
    out[:h] = edge[:h] @ v[:window]
    out[v.size - h :] = edge[h + 1 :] @ v[-window:]
    res: FloatArray = out / dt**deriv
    return res


def smooth_trajectories(
    traj: Trajectories,
    window: int = 5,
    causal: bool = True,
    min_heading_speed: float = 1.0,
    method: str = "moving_average",
    tau: float = 0.5,
    order: int = 3,
) -> Trajectories:
    """Smooth the positions of every road user and re-derive velocity and heading from them.

    Positions ``x`` and ``y`` are smoothed with ``method``:

    * ``"moving_average"`` (:func:`moving_average`, ``window``);
    * ``"sema"`` (:func:`sema`, time constant ``tau`` in s; one-sided if ``causal``);
    * ``"savitzky_golay"`` (:func:`savitzky_golay`, ``window`` and ``order``; requires
      ``causal=False``); the velocity is then the filter's own first derivative, and tracks
      shorter than ``window`` are left unchanged (counted in ``meta``).

    For the other methods the velocity is the backward difference of the smoothed positions
    (``causal=True``: uses only the past) or the central difference (``causal=False``). The
    heading becomes the direction of that velocity where the speed is at least
    ``min_heading_speed`` and is kept from the input elsewhere. Sizes, classes, ids and extra
    columns are unchanged (an observed acceleration column is therefore *not* consistent with
    the smoothed velocity; derive it again if it matters). Rows need not be sorted; each road
    user's series is ordered by time and must be sampled at equal steps.

    Args:
        traj: Input trajectories.
        window: Number of samples (moving average, Savitzky-Golay; odd if centred).
        causal: See the module docstring.
        min_heading_speed: Speed (m/s) below which the input heading is kept.
        method: One of :data:`SMOOTHERS`.
        tau: Time constant of ``"sema"`` (s).
        order: Polynomial degree of ``"savitzky_golay"``.

    Returns:
        A new :class:`~trajflow.trajectories.Trajectories`; ``meta`` records the filter.
    """
    if method not in SMOOTHERS:
        raise ValueError(f"method must be one of {SMOOTHERS}")
    if method == "savitzky_golay" and causal:
        raise ValueError("the Savitzky-Golay filter is centred: pass causal=False")
    n = len(traj)
    x, y = traj.x.copy(), traj.y.copy()
    vx, vy, heading = traj.vx.copy(), traj.vy.copy(), traj.heading.copy()
    order_idx = np.lexsort((traj.t, traj.uid))
    us = traj.uid[order_idx]
    starts = np.flatnonzero(np.r_[True, us[1:] != us[:-1]])
    stops = np.r_[starts[1:], n]
    skipped = 0
    for s0, s1 in zip(starts, stops, strict=True):
        idx = order_idx[s0:s1]
        if idx.size < 2:
            continue
        t = traj.t[idx]
        if method == "savitzky_golay":
            if idx.size < window:
                skipped += 1
                continue
            dt = float(np.median(np.diff(t)))
            xs = savitzky_golay(traj.x[idx], window, order)
            ys = savitzky_golay(traj.y[idx], window, order)
            ax = savitzky_golay(traj.x[idx], window, order, 1, dt)
            ay = savitzky_golay(traj.y[idx], window, order, 1, dt)
        else:
            if method == "sema":
                dt = float(np.median(np.diff(t)))
                xs, ys = sema(traj.x[idx], dt, tau, causal), sema(traj.y[idx], dt, tau, causal)
            else:
                xs = moving_average(traj.x[idx], window, causal)
                ys = moving_average(traj.y[idx], window, causal)
            if causal:
                dts = np.diff(t)
                ax = np.r_[0.0, np.diff(xs) / dts]
                ay = np.r_[0.0, np.diff(ys) / dts]
                ax[0], ay[0] = ax[1], ay[1]
            else:
                ax, ay = np.gradient(xs, t), np.gradient(ys, t)
        moving = np.hypot(ax, ay) >= min_heading_speed
        x[idx], y[idx], vx[idx], vy[idx] = xs, ys, ax, ay
        heading[idx] = np.where(moving, np.arctan2(ay, ax), traj.heading[idx])
    meta = dict(traj.meta)
    filt: dict[str, object] = {"method": method, "causal": causal}
    if method == "sema":
        filt["tau"] = tau
    else:
        filt["window"] = window
    if method == "savitzky_golay":
        filt["order"], filt["unsmoothed_tracks"] = order, skipped
    meta["smoothing"] = filt
    return Trajectories(
        t=traj.t, uid=traj.uid, x=x, y=y, heading=heading, vx=vx, vy=vy, length=traj.length,
        width=traj.width, kind=traj.kind, source=traj.source, meta=meta,
        columns=dict(traj.columns),
    )  # fmt: skip
