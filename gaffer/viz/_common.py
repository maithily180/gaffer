"""
gaffer/viz/_common.py — shared plumbing for the v4.0 visualization layer.

One place for: the mplsoccer pitch factory configured for Gaffer's
coordinate system, team colors derived from config (so viz can never drift
out of sync with the video overlays), and the y-axis flip.

Coordinate note: Gaffer's pitch coordinates (config.PITCH_KEYPOINTS) put
y=0 at the TOP touchline (image convention, same as the cv2 minimap);
mplsoccer's custom pitch puts y=0 at the BOTTOM. Every renderer must pass
coordinates through to_mpl() so all mplsoccer figures match the minimap's
orientation.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")   # headless -- must precede any pyplot import

import matplotlib.pyplot as plt  # noqa: E402
from mplsoccer import Pitch      # noqa: E402

from gaffer import config        # noqa: E402

PITCH_L = config.PITCH_LENGTH_M   # 105.0
PITCH_W = config.PITCH_WIDTH_M    # 68.0


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


TEAM_A_HEX = _bgr_to_hex(config.TEAM_A_COLOR_BGR)   # red
TEAM_B_HEX = _bgr_to_hex(config.TEAM_B_COLOR_BGR)   # blue
TEAM_HEX = {"teamA": TEAM_A_HEX, "teamB": TEAM_B_HEX}
TEAM_LABEL = {"teamA": "Team A", "teamB": "Team B"}
CONTESTED_HEX = "#b0b0b0"


def make_pitch(**kwargs) -> Pitch:
    """mplsoccer pitch in Gaffer's metre coordinate system (105 x 68)."""
    return Pitch(pitch_type="custom", pitch_length=PITCH_L, pitch_width=PITCH_W,
                 line_color="#555555", linewidth=1.2, **kwargs)


def to_mpl(x, y):
    """Gaffer pitch coords (y down from top touchline) -> mplsoccer custom
    coords (y up from bottom touchline). Works on scalars or numpy arrays."""
    return x, PITCH_W - y


def save_fig(fig, out_path, dpi: int = 130):
    from pathlib import Path
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
