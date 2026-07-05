"""
scripts/build_dashboard.py
─────────────────────────────────────
Gaffer v4.0 — build the match dashboard (single shareable index.html) for a
clip. Uses the cached MatchBundle when available; otherwise runs the full
pipeline first (~minutes).

Usage:
    uv run python scripts/build_dashboard.py data/test_clips/tactical_playlist_1.mp4
    uv run python scripts/build_dashboard.py clip.mp4 --force   # re-run detection
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gaffer import config
from gaffer.analyst.match_bundle import build_bundle
from gaffer.viz.dashboard import build_dashboard


def main() -> None:
    ap = argparse.ArgumentParser(description="Gaffer v4.0 — build the match dashboard")
    ap.add_argument("clip")
    ap.add_argument("--calib", default=None,
                     help="Calibration JSON (auto-detected from clip stem if omitted)")
    ap.add_argument("--out", default=None, help="Output directory (default outputs/dashboard/<stem>)")
    ap.add_argument("--force", action="store_true", help="bypass the bundle cache, re-run detection")
    args = ap.parse_args()

    clip_path = Path(args.clip)
    calib_path = Path(args.calib) if args.calib else config.DATA_DIR / "calibration" / f"{clip_path.stem}.json"
    out_dir = Path(args.out) if args.out else config.OUTPUTS_DIR / "dashboard" / clip_path.stem

    bundle = build_bundle(clip_path, calib_path, force=args.force)
    index = build_dashboard(bundle, out_dir)
    print(f"Dashboard: {index}")
    print("Open it by double-clicking the file -- it is fully self-contained.")


if __name__ == "__main__":
    main()
