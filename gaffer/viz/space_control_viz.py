"""
gaffer/viz/space_control_viz.py — Voronoi space control over time + where on
the pitch each team dominated, from the bundle's space_control_timeline
([time_s, teamA_pct, teamB_pct, [[a,b] per third]]).

Thirds are in absolute pitch coordinates (left / middle / right), matching
the heatmaps' orientation -- deliberately NOT relabeled "defensive /
attacking", since attack direction isn't persisted and a wrong guess would
be a confident lie.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gaffer.viz._common import TEAM_A_HEX, TEAM_B_HEX, TEAM_HEX, TEAM_LABEL, plt, save_fig

_THIRD_NAMES = ["Left third", "Middle third", "Right third"]


def render_space_control(bundle, out_path: Path) -> Path | None:
    tl = bundle.run.space_control_timeline
    if not tl:
        return None

    times = np.array([r[0] for r in tl])
    a_pct = np.array([r[1] for r in tl])
    third_means = np.array([r[3] for r in tl], dtype=float).mean(axis=0)  # (3, 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4),
                                   gridspec_kw={"width_ratios": [2, 1]})

    # Left: control share over time (A above the line, B below)
    ax1.plot(times, a_pct, color=TEAM_A_HEX, lw=1.2)
    ax1.axhline(50, color="#999", lw=0.8, ls="--")
    ax1.fill_between(times, a_pct, 50, where=a_pct >= 50, color=TEAM_A_HEX, alpha=0.25)
    ax1.fill_between(times, a_pct, 50, where=a_pct < 50, color=TEAM_B_HEX, alpha=0.25)
    ax1.set_ylim(0, 100)
    ax1.set_xlim(times[0], times[-1])
    ax1.set_xlabel("match time (s)")
    ax1.set_ylabel("Team A space control (%)")
    ax1.set_title("Space control over time (Voronoi share)", fontsize=11)

    # Right: mean control by pitch third
    x = np.arange(3)
    width = 0.38
    ax2.bar(x - width / 2, third_means[:, 0], width, color=TEAM_A_HEX,
            label=TEAM_LABEL["teamA"], alpha=0.9)
    ax2.bar(x + width / 2, third_means[:, 1], width, color=TEAM_B_HEX,
            label=TEAM_LABEL["teamB"], alpha=0.9)
    ax2.set_xticks(x, _THIRD_NAMES, fontsize=9)
    ax2.set_ylabel("mean control (%)")
    ax2.set_title("Control by pitch third", fontsize=11)
    ax2.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    return save_fig(fig, out_path)
