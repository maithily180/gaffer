"""
gaffer/analytics/ball_position.py
─────────────────────────────────────
One tiny shared lookup: resolve the ball's pitch position at an arbitrary
time from a bundle's cached ball_timeline ([time_s, x_m, y_m], v4.3), linearly
interpolating across gaps up to max_gap_s. Used by both gaffer/output/
tactical_video.py (the side-by-side video, per source frame) and
gaffer/viz/episode_cards.py (one lookup per episode) -- small but real
interpolation logic, worth one shared, tested implementation rather than two
copies that could drift.

Ball detections are far sparser than player detections (the ball is tiny and
often occluded -- see config.DETECTION_IMG_SIZE's v4.3 note), so unlike the
player-position "nearest sample" lookup, the ball benefits from interpolating
between the two straddling samples instead of snapping to whichever is
closer -- otherwise the dot visibly teleports between sparse detections
instead of tracking the ball's actual path.
"""

from __future__ import annotations

import numpy as np


def interpolated_ball_at(ball_timeline: list, t: float, max_gap_s: float
                         ) -> tuple[tuple[float, float], bool] | None:
    """((x_m, y_m), was_interpolated) at time t, or None if no ball sample is
    within max_gap_s on at least one side. was_interpolated is True when t
    falls strictly between two real samples (both within max_gap_s of t) --
    callers use this to draw interpolated points visually distinct (dimmer)
    from measured ones."""
    if not ball_timeline:
        return None
    times = np.asarray([r[0] for r in ball_timeline])
    i = int(np.searchsorted(times, t))
    prev_i = i - 1 if i - 1 >= 0 else None
    next_i = i if i < len(times) else None

    prev_ok = prev_i is not None and (t - times[prev_i]) <= max_gap_s
    next_ok = next_i is not None and (times[next_i] - t) <= max_gap_s

    if prev_ok and next_ok and prev_i != next_i:
        t0, x0, y0 = ball_timeline[prev_i]
        t1, x1, y1 = ball_timeline[next_i]
        frac = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        return (x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)), True
    if prev_ok:
        _, x, y = ball_timeline[prev_i]
        return (x, y), bool(t != times[prev_i])
    if next_ok:
        _, x, y = ball_timeline[next_i]
        return (x, y), bool(t != times[next_i])
    return None
