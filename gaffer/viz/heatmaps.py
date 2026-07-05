"""
gaffer/viz/heatmaps.py — team & per-player position heatmaps from the
bundle's cached position_timeline (no video re-run).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gaffer.analytics.roles import label_for
from gaffer.viz._common import (
    PITCH_L, PITCH_W, TEAM_HEX, TEAM_LABEL, make_pitch, save_fig, to_mpl, plt,
)

_MIN_POINTS_TEAM = 40      # below this a KDE is noise dressed as insight
_MIN_POINTS_PLAYER = 25


def _team_points(bundle, team: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [(r[3], r[4]) for r in bundle.run.position_timeline if r[2] == team]
    if not rows:
        return np.array([]), np.array([])
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def render_team_heatmaps(bundle, out_path: Path) -> Path | None:
    """Side-by-side occupancy heatmaps, one pitch per team."""
    data = {t: _team_points(bundle, t) for t in ("teamA", "teamB")}
    if all(len(x) < _MIN_POINTS_TEAM for x, _ in data.values()):
        return None

    pitch = make_pitch()
    fig, axes = pitch.grid(ncols=2, nrows=1, title_height=0.15, endnote_height=0.02,
                           axis=False, figheight=5.6)
    cmaps = {"teamA": "Reds", "teamB": "Blues"}
    for ax, team in zip(np.atleast_1d(axes["pitch"]).flat, ("teamA", "teamB")):
        x, y = data[team]
        if len(x) >= _MIN_POINTS_TEAM:
            mx, my = to_mpl(x, y)
            pitch.kdeplot(mx, my, ax=ax, fill=True, levels=60, cmap=cmaps[team],
                          cut=2, thresh=0.03, zorder=0.9)
        else:
            ax.text(PITCH_L / 2, PITCH_W / 2, "not enough tracked positions",
                    ha="center", va="center", fontsize=9, color="#888")
        ax.set_title(f"{TEAM_LABEL[team]} occupancy", fontsize=11, color=TEAM_HEX[team])
    axes["title"].text(0.5, 0.75, "Team heatmaps -- where each side spent the match",
                       ha="center", va="center", fontsize=13)
    axes["title"].axis("off")
    return save_fig(fig, out_path)


def render_player_heatmaps(bundle, out_path: Path, top_n: int = 8) -> Path | None:
    """Small-multiples heatmap grid for the N most-tracked players. Players
    are labeled with their best-known role where one is trusted, otherwise
    the honest #track_id (same label_for() fallback rule the pass network
    uses)."""
    per_track: dict[int, list] = {}
    team_of: dict[int, str] = {}
    for _, tid, team, x, y in bundle.run.position_timeline:
        per_track.setdefault(tid, []).append((x, y))
        team_of[tid] = team
    candidates = [(tid, pts) for tid, pts in per_track.items() if len(pts) >= _MIN_POINTS_PLAYER]
    if not candidates:
        return None
    candidates.sort(key=lambda kv: len(kv[1]), reverse=True)
    chosen = candidates[:top_n]

    ncols = 4
    nrows = int(np.ceil(len(chosen) / ncols))
    pitch = make_pitch()
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.0 * nrows))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(chosen):]:
        ax.axis("off")
    for ax, (tid, pts) in zip(axs, chosen):
        pitch.draw(ax=ax)
        arr = np.asarray(pts, dtype=float)
        mx, my = to_mpl(arr[:, 0], arr[:, 1])
        team = team_of.get(tid, "teamA")
        cmap = "Reds" if team == "teamA" else "Blues"
        try:
            pitch.kdeplot(mx, my, ax=ax, fill=True, levels=40, cmap=cmap,
                          cut=2, thresh=0.04, zorder=0.9)
        except Exception:
            pitch.scatter(mx, my, ax=ax, s=6, color=TEAM_HEX[team], alpha=0.4)
        label = label_for(tid, bundle.run.roles)
        ax.set_title(f"{label}  ({len(pts)} samples)", fontsize=9, color=TEAM_HEX[team])
    fig.suptitle("Player heatmaps -- most-tracked players", fontsize=13, y=1.0)
    fig.tight_layout()
    return save_fig(fig, out_path)
