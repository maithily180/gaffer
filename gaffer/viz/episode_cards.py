"""
gaffer/viz/episode_cards.py — per-episode minimap snapshots rendered purely
from the cached position_timeline (no video re-run): the tracked player
positions at the moment closest to the episode's midpoint, drawn on the
same PitchModel template every other Gaffer visual uses. The dashboard
wraps these in HTML cards with the episode's narrative/outcome text.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from gaffer import config
from gaffer.analytics.ball_position import interpolated_ball_at
from gaffer.calibration.pitch_model import PitchModel

_MAX_SNAP_GAP_S = 2.0   # midpoint must have tracked positions within this window
_MAX_BALL_GAP_S = 2.0   # ball detections are sparser -- same tolerance as the player snap
_TEAM_CLR = {"teamA": config.TEAM_A_COLOR_BGR, "teamB": config.TEAM_B_COLOR_BGR}


def render_episode_minimap(bundle, episode, out_path: Path,
                           pitch_model: PitchModel | None = None) -> Path | None:
    """Player positions at the episode's midpoint on the pitch template, or
    None if no tracked positions exist near that moment (honest gap, not an
    empty green rectangle pretending to be data)."""
    tl = bundle.run.position_timeline
    if not tl:
        return None
    mid = (episode.start_time_s + episode.end_time_s) / 2.0

    # nearest sampled timestamp to the midpoint, then every row at it
    nearest_t = min({r[0] for r in tl}, key=lambda t: abs(t - mid))
    if abs(nearest_t - mid) > _MAX_SNAP_GAP_S:
        return None
    rows = [r for r in tl if r[0] == nearest_t]

    pm = pitch_model or PitchModel()
    img = pm.draw_pitch()
    for _, tid, team, x, y in rows:
        cx, cy = pm.pitch_to_pixels(x, y)
        clr = _TEAM_CLR.get(team, (160, 160, 160))
        cv2.circle(img, (cx, cy), 9, clr, -1)
        cv2.circle(img, (cx, cy), 9, (255, 255, 255), 1)

    ball = interpolated_ball_at(bundle.run.ball_timeline, nearest_t, _MAX_BALL_GAP_S)
    if ball is not None:
        (bx, by), interpolated = ball
        bcx, bcy = pm.pitch_to_pixels(bx, by)
        clr = tuple(int(c * 0.55) for c in config.BALL_COLOR_BGR) if interpolated else config.BALL_COLOR_BGR
        cv2.circle(img, (bcx, bcy), 5, clr, -1)
        cv2.circle(img, (bcx, bcy), 5, (0, 0, 0), 1)

    label = f"Episode #{episode.episode_id}  t={nearest_t:.1f}s"
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (30, 30, 30), -1)
    cv2.putText(img, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (240, 240, 240), 1, cv2.LINE_AA)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return out_path
