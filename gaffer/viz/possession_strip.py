"""
gaffer/viz/possession_strip.py — the match as a single possession ribbon:
who had the ball, when, over the full clip. Rendered from the bundle's
run-length possession_timeline ([time_s, owner] recorded on change).
"""

from __future__ import annotations

from pathlib import Path

from gaffer.viz._common import CONTESTED_HEX, TEAM_HEX, TEAM_LABEL, plt, save_fig


def render_possession_strip(bundle, out_path: Path) -> Path | None:
    changes = bundle.run.possession_timeline
    duration = bundle.run.duration_s
    if not changes or not duration:
        return None

    fig, ax = plt.subplots(figsize=(12, 1.6))
    for i, (t0, owner) in enumerate(changes):
        t1 = changes[i + 1][0] if i + 1 < len(changes) else duration
        color = TEAM_HEX.get(owner, CONTESTED_HEX)
        ax.axvspan(t0, t1, color=color, alpha=0.92 if owner else 0.5)

    pct = bundle.possession or {}
    a_pct, b_pct = pct.get("teamA_pct"), pct.get("teamB_pct")
    title = "Possession timeline"
    if a_pct is not None and b_pct is not None:
        title += f"   |   Team A {a_pct:.0f}%  -  Team B {b_pct:.0f}%"
    ax.set_title(title, fontsize=12)
    ax.set_xlim(0, duration)
    ax.set_yticks([])
    ax.set_xlabel("match time (s)")
    for team in ("teamA", "teamB"):
        ax.plot([], [], color=TEAM_HEX[team], lw=6, label=TEAM_LABEL[team])
    ax.plot([], [], color=CONTESTED_HEX, lw=6, label="contested")
    ax.legend(loc="upper right", ncol=3, fontsize=8, frameon=False,
              bbox_to_anchor=(1.0, 1.45))
    return save_fig(fig, out_path)
