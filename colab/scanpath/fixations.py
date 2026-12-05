"""
Find fixations from the raw gaze data (Time + GazeDirection X/Y/Z).
The IsFixation column from the Unity app is NOT used.

Method: I-VT (velocity threshold) with the usual clean-up steps
(as in the Tobii I-VT filter, Olsen 2012):

  1. Noise reduction: moving median over 3 samples on the gaze direction.
  2. Velocity: angle between the samples before and after, divided by the
     real time between them (from the Time column, not a fixed frame rate).
  3. Samples slower than the threshold (default 30 deg/s) are fixation
     samples. Gaps in time longer than 0.1 s break a fixation.
  4. Merge: two fixations closer than 75 ms in time and 0.5 deg in
     direction become one (a short blink or noise spike between them).
  5. Discard: fixations shorter than 60 ms are dropped.

Gaze direction is in world space, so a fixation means "the gaze stayed on
the same place in the room", even if the head moved a little.
"""

import numpy as np

DEFAULTS = {
    "velocity_threshold": 30.0,  # deg/s
    "median_window": 3,          # samples
    "max_time_gap": 0.1,         # s, longer gaps break a fixation
    "merge_max_time": 0.075,     # s
    "merge_max_angle": 0.5,      # deg
    "min_duration": 0.06,        # s
}


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n == 0] = 1
    return v / n


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _moving_median(d, window):
    if window <= 1 or len(d) < window:
        return d
    half = window // 2
    padded = np.pad(d, ((half, half), (0, 0)), mode="edge")
    stacked = np.stack([padded[i:i + len(d)] for i in range(window)], axis=0)
    return _unit(np.median(stacked, axis=0))


def angular_velocity(times, directions, median_window=3):
    """Gaze speed in deg/s for every sample."""
    d = _moving_median(_unit(np.asarray(directions, float)), median_window)
    t = np.asarray(times, float)
    n = len(t)
    vel = np.full(n, np.inf)
    if n < 2:
        return vel
    prev_idx = np.r_[0, np.arange(n - 1)]
    next_idx = np.r_[np.arange(1, n), n - 1]
    dt = t[next_idx] - t[prev_idx]
    ok = dt > 0
    vel[ok] = _angle_deg(d[prev_idx[ok]], d[next_idx[ok]]) / dt[ok]
    return vel


def detect_fixations(times, directions, **params):
    """
    Return a list of fixations. Each is a dict with:
      start_idx, end_idx (inclusive), start, end, duration (s),
      direction (mean unit vector)
    """
    p = {**DEFAULTS, **params}
    t = np.asarray(times, float)
    d = _unit(np.asarray(directions, float))
    n = len(t)
    if n == 0:
        return []

    vel = angular_velocity(t, d, p["median_window"])
    is_fix = vel < p["velocity_threshold"]
    step = np.median(np.diff(t)) if n > 1 else 1 / 90

    # Runs of fixation samples, broken by time gaps
    runs = []
    start = None
    for i in range(n):
        gap = i > 0 and (t[i] - t[i - 1]) > p["max_time_gap"]
        if start is not None and (not is_fix[i] or gap):
            runs.append([start, i - 1])
            start = None
        if is_fix[i] and start is None:
            start = i
    if start is not None:
        runs.append([start, n - 1])

    def mean_dir(r):
        return _unit(d[r[0]:r[1] + 1].mean(axis=0))

    # Merge close fixations
    merged = []
    for r in runs:
        if merged:
            last = merged[-1]
            time_gap = t[r[0]] - t[last[1]]
            if time_gap <= p["merge_max_time"] and \
                    _angle_deg(mean_dir(last), mean_dir(r)) <= p["merge_max_angle"]:
                last[1] = r[1]
                continue
        merged.append(list(r))

    # Discard short fixations
    out = []
    for s, e in merged:
        duration = t[e] - t[s] + step
        if duration < p["min_duration"]:
            continue
        out.append({
            "start_idx": s,
            "end_idx": e,
            "start": float(t[s]),
            "end": float(t[e]),
            "duration": float(duration),
            "direction": mean_dir([s, e]),
        })
    return out
