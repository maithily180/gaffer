"""
gaffer/output/tactical_video.py
─────────────────────────────────────
Side-by-side "footage | bird's-eye minimap" video, rendered straight from a
cached MatchBundle's position_timeline (v4.0 cache) -- NO second detection
pass, no homography at render time (the timeline is already in pitch metres,
and the minimap is pitch-space). Fast, cv2-only.

Honest about gaps: a source frame whose nearest tracked sample is more than
_MAX_GAP_S away shows an empty pitch + a "tracking gap" label instead of stale
dots -- the same "don't draw positions you don't have" principle as the v3.3
TRACKING LOST state.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gaffer import config
from gaffer.analytics.ball_position import interpolated_ball_at
from gaffer.calibration.pitch_model import PitchModel
from gaffer.video.loader import VideoLoader
from gaffer.video.writer import VideoWriter

_MAX_GAP_S = 0.4                       # nearest tracked sample must be within this
_MAX_BALL_GAP_S = 1.5                  # ball detections are sparser than player ones -- wider tolerance
_TEAM_CLR = {"teamA": config.TEAM_A_COLOR_BGR, "teamB": config.TEAM_B_COLOR_BGR}


def _samples_by_time(bundle) -> tuple[np.ndarray, dict[float, list]]:
    """(sorted unique timestamps, {t: [(team, x_m, y_m), ...]}) from the
    position_timeline rows [time_s, track_id, team, x_m, y_m]."""
    by_t: dict[float, list] = {}
    for t, _tid, team, x, y in bundle.run.position_timeline:
        by_t.setdefault(t, []).append((team, x, y))
    return np.array(sorted(by_t)), by_t


def render_side_by_side(bundle, clip_path, out_path: Path,
                        duration: float | None = None) -> Path | None:
    """Footage (left) beside the projected bird's-eye minimap (right), for the
    whole clip. Returns None if the bundle has no tracked positions."""
    times, by_t = _samples_by_time(bundle)
    if len(times) == 0:
        return None

    pm = PitchModel()
    pitch_base = pm.draw_pitch()
    ph, pw = pitch_base.shape[:2]

    loader = VideoLoader(str(clip_path))
    fps = loader.fps
    fw, fh = loader.width, loader.height
    n_total = loader.total_frames if duration is None else min(int(duration * fps), loader.total_frames)

    mini_w = int(pw * fh / ph)         # scale minimap to the footage height
    out_w, out_h = fw + mini_w, fh

    out_path = Path(out_path)
    with VideoWriter(out_path, fps=fps, width=out_w, height=out_h) as writer:
        for fidx, frame in loader.frames(start=0, count=n_total):
            t = fidx / fps
            i = int(np.searchsorted(times, t))
            nearest = min([j for j in (i - 1, i) if 0 <= j < len(times)],
                          key=lambda j: abs(times[j] - t), default=None)

            mini = pitch_base.copy()
            if nearest is not None and abs(times[nearest] - t) <= _MAX_GAP_S:
                for team, x, y in by_t[float(times[nearest])]:
                    cx, cy = pm.pitch_to_pixels(x, y)
                    clr = _TEAM_CLR.get(team, (160, 160, 160))
                    cv2.circle(mini, (cx, cy), 9, clr, -1)
                    cv2.circle(mini, (cx, cy), 9, (255, 255, 255), 1)
            else:
                cv2.putText(mini, "tracking gap", (pw // 2 - 90, ph // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 200), 2, cv2.LINE_AA)

            ball = interpolated_ball_at(bundle.run.ball_timeline, t, _MAX_BALL_GAP_S)
            if ball is not None:
                (bx, by), interpolated = ball
                bcx, bcy = pm.pitch_to_pixels(bx, by)
                clr = tuple(int(c * 0.55) for c in config.BALL_COLOR_BGR) if interpolated else config.BALL_COLOR_BGR
                cv2.circle(mini, (bcx, bcy), 5, clr, -1)
                cv2.circle(mini, (bcx, bcy), 5, (0, 0, 0), 1)

            mini = cv2.resize(mini, (mini_w, fh), interpolation=cv2.INTER_AREA)
            writer.write(np.hstack([frame, mini]))
    loader.close()
    return out_path
