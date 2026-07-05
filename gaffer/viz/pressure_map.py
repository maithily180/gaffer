"""
gaffer/viz/pressure_map.py — where pressing happened, from the bundle's
cached pressing_samples ([time_s, pressing_team, ball_x, ball_y, intensity]).
Marker size/opacity scale with pressing intensity (0-5 scale from
gaffer/analytics/pressing.py); color = the team applying the press.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gaffer.viz._common import PITCH_L, PITCH_W, TEAM_HEX, TEAM_LABEL, make_pitch, save_fig, to_mpl


def render_pressure_map(bundle, out_path: Path) -> Path | None:
    samples = bundle.run.pressing_samples
    if not samples:
        return None

    pitch = make_pitch()
    fig, ax = pitch.draw(figsize=(9, 6.2))
    for team in ("teamA", "teamB"):
        rows = [(x, y, i) for _, t, x, y, i in samples if t == team]
        if not rows:
            continue
        arr = np.asarray(rows, dtype=float)
        mx, my = to_mpl(arr[:, 0], arr[:, 1])
        inten = arr[:, 2]
        pitch.scatter(mx, my, ax=ax, s=25 + 45 * inten, color=TEAM_HEX[team],
                      alpha=0.35, edgecolors="none",
                      label=f"{TEAM_LABEL[team]} pressing ({len(rows)} samples)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2,
              fontsize=9, frameon=False)
    ax.set_title("Pressure map -- ball location while under press "
                 "(marker size = press intensity)", fontsize=12)
    return save_fig(fig, out_path)
