"""
gaffer/viz/pass_network.py — pass network diagrams from the bundle's cached
PassEvent list (which carries real pitch coordinates for every pass).

Nodes: every player involved in >=1 completed pass, positioned at the mean
of their pass endpoints, sized by involvements, labeled with their trusted
role (or honest #track_id -- same label_for() rule as everywhere else).
Edges: line width scales with completed passes on that connection.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from gaffer.analytics.roles import label_for
from gaffer.viz._common import (
    PITCH_L, PITCH_W, TEAM_HEX, TEAM_LABEL, make_pitch, save_fig, to_mpl,
)


def render_pass_networks(bundle, out_path: Path) -> Path | None:
    """One pitch per team, side by side. None if no passes at all."""
    passes = bundle.run.passes
    if not passes:
        return None

    pitch = make_pitch()
    fig, axes = pitch.grid(ncols=2, nrows=1, title_height=0.15, endnote_height=0.02,
                           axis=False, figheight=5.6)

    for ax, team in zip(np.atleast_1d(axes["pitch"]).flat, ("teamA", "teamB")):
        team_passes = [p for p in passes if p.team == team]
        ax.set_title(f"{TEAM_LABEL[team]}  ({len(team_passes)} passes)",
                     fontsize=11, color=TEAM_HEX[team])
        if not team_passes:
            ax.text(PITCH_L / 2, PITCH_W / 2, "no completed passes detected",
                    ha="center", va="center", fontsize=9, color="#888")
            continue

        # node position = mean of all endpoints the player touched
        pos_sum: dict[int, list] = defaultdict(lambda: [0.0, 0.0, 0])
        edge_count: dict[tuple[int, int], int] = defaultdict(int)
        for p in team_passes:
            for tid, (px, py) in ((p.sender_id, p.sender_pos_m),
                                  (p.receiver_id, p.receiver_pos_m)):
                s = pos_sum[tid]
                s[0] += px
                s[1] += py
                s[2] += 1
            edge_count[(p.sender_id, p.receiver_id)] += 1

        node_pos = {tid: (s[0] / s[2], s[1] / s[2]) for tid, s in pos_sum.items()}
        max_edge = max(edge_count.values())
        for (a, b), n in edge_count.items():
            xa, ya = to_mpl(*node_pos[a])
            xb, yb = to_mpl(*node_pos[b])
            pitch.arrows(xa, ya, xb, yb, ax=ax, width=1.0 + 2.5 * n / max_edge,
                         headwidth=5, headlength=5, color=TEAM_HEX[team],
                         alpha=min(0.35 + 0.5 * n / max_edge, 0.9), zorder=2)
        for tid, (px, py) in node_pos.items():
            mx, my = to_mpl(px, py)
            involv = pos_sum[tid][2]
            pitch.scatter([mx], [my], ax=ax, s=140 + 60 * involv,
                          color=TEAM_HEX[team], edgecolors="white", linewidth=1.5,
                          alpha=0.95, zorder=3)
            ax.annotate(label_for(tid, bundle.run.roles), (mx, my),
                        ha="center", va="center", fontsize=7, color="white",
                        fontweight="bold", zorder=4)

    axes["title"].text(0.5, 0.75,
                       "Pass networks -- node size = involvements, arrow width = passes",
                       ha="center", va="center", fontsize=13)
    axes["title"].axis("off")
    return save_fig(fig, out_path)
