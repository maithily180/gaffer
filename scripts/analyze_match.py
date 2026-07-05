"""
scripts/analyze_match.py
─────────────────────────────────────
Gaffer v4.0 — THE single entrypoint. Point it at a broadcast clip and it
runs the whole computer-vision pipeline (detection -> tracking -> team ID ->
ball -> calibration -> bird's-eye projection -> tactical analytics) and
produces one shareable match dashboard.

    uv run python scripts/analyze_match.py data/test_clips/tactical_playlist_1.mp4

Calibration: a clip needs a homography calibration (data/calibration/<stem>.json)
so player positions can be projected to the pitch. If one isn't found this
prints exactly how to make it (scripts/collect_calibration.py) rather than
guessing coordinates. The optional annotated bird's-eye video is a separate,
heavier render (scripts/render_analytics_demo.py) -- this command builds the
dashboard, which reuses the cached analysis instead of re-running detection.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gaffer import config
from gaffer.analyst.match_bundle import build_bundle
from gaffer.viz.dashboard import build_dashboard


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Gaffer v4.0 — analyze a football clip into a tactical dashboard")
    ap.add_argument("clip")
    ap.add_argument("--calib", default=None,
                     help="Calibration JSON (auto-detected from clip stem if omitted)")
    ap.add_argument("--out", default=None, help="Dashboard output dir (default outputs/dashboard/<stem>)")
    ap.add_argument("--force", action="store_true", help="re-run detection, bypass the analysis cache")
    args = ap.parse_args()

    clip_path = Path(args.clip)
    if not clip_path.exists():
        print(f"Clip not found: {clip_path}")
        sys.exit(1)

    calib_path = Path(args.calib) if args.calib else config.DATA_DIR / "calibration" / f"{clip_path.stem}.json"
    if not calib_path.exists():
        print(f"No calibration found for this clip at:\n  {calib_path}\n")
        print("Gaffer needs a one-time pitch calibration to project players onto the")
        print("pitch. Create it (a short interactive click-collection) with:\n")
        print(f'  uv run python scripts/collect_calibration.py "{clip_path}"\n')
        print("Then re-run this command. (See README -> Calibration.)")
        sys.exit(2)

    print(f"Analyzing {clip_path.name} ...")
    t0 = time.perf_counter()
    cache_hit = (config.ROOT / "gaffer" / "analyst" / "_cache" / f"{clip_path.stem}.json").exists() and not args.force
    bundle = build_bundle(clip_path, calib_path, force=args.force)
    print(f"  analysis {'loaded from cache' if cache_hit else 'complete'} "
          f"({time.perf_counter() - t0:.0f}s): "
          f"{len(bundle.run.episodes)} episodes, {bundle.match_report.total_passes} passes")

    out_dir = Path(args.out) if args.out else config.OUTPUTS_DIR / "dashboard" / clip_path.stem
    index = build_dashboard(bundle, out_dir)

    print(f"\nDashboard: {index}")
    print("  Open it by double-clicking -- it's a single self-contained file.")
    print(f"\nOptional annotated bird's-eye video:")
    print(f'  uv run python scripts/render_analytics_demo.py "{clip_path}"')


if __name__ == "__main__":
    main()
