"""
gaffer/calibration/web_calibration.py
─────────────────────────────────────
Pure, UI-agnostic pitch-calibration primitives -- the library home for the
logic that both the desktop click-collector (scripts/collect_calibration.py)
and the in-browser wizard (app/gradio_app.py) share. No cv2 window, no
Gradio: just functions over plain dicts, so the state machine is testable
without either front end.

The whole point of calibration: pick well-spread pitch landmarks whose world
coordinates we know (config.PITCH_KEYPOINTS), record where they land in the
image, and solve the homography that maps image pixels -> pitch metres. Every
downstream analytic (projection, minimap, space control, ...) rides on that H.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gaffer import config
from gaffer.calibration.homography import HomographyEstimator
from gaffer.calibration.pitch_model import PitchModel
from gaffer.video.loader import VideoLoader

GATE_PX = 10.0            # reprojection-error gate (mean px) -- below = trustworthy H
MIN_POINTS = 6           # fewer than this and H is poorly conditioned
_SHOT_CUT_THRESHOLD = 0.5

# Ordered so widely-separated, non-collinear, easy-to-identify points come
# FIRST (left penalty area leads, since most calibratable broadcast frames
# show a penalty area). CRITICAL: goal-line-only points (x=0) are collinear
# and give a degenerate H -- the box FRONT corners (x=16.5), six-yard front
# corners (x=5.5) and penalty spot (x=11) provide the x-spread that makes H
# well-conditioned.
LANDMARK_ORDER: list[str] = [
    "left_penalty_spot",
    "left_penalty_box_tr", "left_penalty_box_br",
    "left_six_yard_tr", "left_six_yard_br",
    "left_arc_apex",
    "left_penalty_box_tl", "left_penalty_box_bl",
    "left_six_yard_tl", "left_six_yard_bl",
    "left_corner_top", "left_corner_bottom",
    "left_goal_center",
    "center_spot", "halfway_line_top", "halfway_line_bottom",
    "right_penalty_spot", "right_penalty_box_tl", "right_penalty_box_tr",
    "right_penalty_box_br", "right_penalty_box_bl",
    "right_six_yard_tl", "right_six_yard_tr", "right_six_yard_br", "right_six_yard_bl",
    "right_arc_apex", "right_corner_top", "right_corner_bottom", "right_goal_center",
]

# only landmarks Gaffer actually has world coordinates for
_LANDMARKS = [n for n in LANDMARK_ORDER if n in config.PITCH_KEYPOINTS]
_ANCHOR_FIELDS = ("frame_idx", "image_points", "homography",
                  "reprojection_mean_px", "reprojection_max_px")


# ── Frames to calibrate ───────────────────────────────────────────────────────

def detect_shots(clip: str | Path) -> list[tuple[float, float]]:
    """[(start_s, end_s), ...] camera-cut boundaries via HSV-histogram
    Bhattacharyya distance every 3rd frame."""
    with VideoLoader(str(clip)) as v:
        fps = v.fps
        cuts: list[float] = []
        prev = None
        for fidx, frame in v.frames():
            if fidx % 3 != 0:
                continue
            hist = cv2.calcHist([cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)], [0, 1], None,
                               [50, 60], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > _SHOT_CUT_THRESHOLD:
                cuts.append(fidx / fps)
            prev = hist
        total_s = v.total_frames / fps
    bounds = [0.0, *cuts, total_s]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def detect_anchor_frames(clip: str | Path, max_anchors: int = 4,
                         min_shot_s: float = 1.5) -> list[int]:
    """Frame indices (one per distinct camera shot) to calibrate: the mid-frame
    of the longest shots, so each anchor sits inside a real tactical view. A
    single continuous clip returns one frame; a multi-shot clip returns up to
    max_anchors, which become the multi-anchor calibration."""
    shots = detect_shots(clip)
    with VideoLoader(str(clip)) as v:
        fps = v.fps
    long_shots = [(s, e) for (s, e) in shots if e - s >= min_shot_s] or shots
    long_shots.sort(key=lambda se: se[1] - se[0], reverse=True)
    chosen = sorted(long_shots[:max_anchors], key=lambda se: se[0])
    return [int(((s + e) / 2) * fps) for (s, e) in chosen]


def read_frame(clip: str | Path, frame_idx: int) -> tuple[np.ndarray, float]:
    with VideoLoader(str(clip)) as v:
        v.seek(frame_idx)
        ok, frame = v.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_idx}")
        return frame, v.fps


# ── Landmark state machine (operates on a {name: [x,y]} dict) ──────────────────

def next_landmark(placed: dict[str, list[int]], skipped: set[str]) -> str | None:
    """The next landmark to ask for: first in LANDMARK_ORDER not yet placed or
    skipped, or None when the walk is done."""
    for name in _LANDMARKS:
        if name not in placed and name not in skipped:
            return name
    return None


# ── Homography from placed points ─────────────────────────────────────────────

def compute_anchor(image_points: dict[str, list[int]]
                   ) -> tuple[np.ndarray | None, float | None, float | None, bool]:
    """(H, mean_px, max_px, valid). valid is True only with >=MIN_POINTS points,
    a non-degenerate H, AND mean reprojection < GATE_PX."""
    if len(image_points) < MIN_POINTS:
        return None, None, None, False
    names = list(image_points)
    img = np.array([image_points[n] for n in names], dtype=np.float32)
    world = np.array([config.PITCH_KEYPOINTS[n] for n in names], dtype=np.float32)
    est = HomographyEstimator()
    H, ok = est.compute(img, world)
    if H is None:
        return None, None, None, False
    mean_e, max_e, _ = est.reprojection_error(img, world, H)
    return H, float(mean_e), float(max_e), bool(ok and mean_e < GATE_PX)


# ── Reference diagram ─────────────────────────────────────────────────────────

_PM = PitchModel()
_PITCH_BASE = _PM.draw_pitch()


def reference_overlay(target: str | None, placed: dict[str, list[int]] | None = None) -> np.ndarray:
    """The top-down pitch with already-placed landmarks (green) and the current
    target (red cross+ring+label). tl/tr/bl/br follow this diagram's fixed
    convention, which need not match what looks like top/bottom under a
    broadcast camera -- so match by reading the real markings here, not by eye
    (this reference is what took redo calibration from 1/5 to 3/5 passing)."""
    ref = _PITCH_BASE.copy()
    for name in (placed or {}):
        if name in config.PITCH_KEYPOINTS:
            cv2.circle(ref, _PM.pitch_to_pixels(*_PM.world_point(name)), 7, (0, 200, 0), -1)
    if target is not None and target in config.PITCH_KEYPOINTS:
        tx, ty = _PM.pitch_to_pixels(*_PM.world_point(target))
        cv2.drawMarker(ref, (tx, ty), (0, 0, 255), cv2.MARKER_CROSS, 26, 3)
        cv2.circle(ref, (tx, ty), 16, (0, 0, 255), 2)
        cv2.putText(ref, target, (tx + 18, ty - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return ref


def annotate_frame(frame: np.ndarray, placed: dict[str, list[int]], target: str | None) -> np.ndarray:
    """The broadcast frame with placed points marked + a top banner naming the
    current target -- what the clickable image shows in the wizard."""
    disp = frame.copy()
    for name, (px, py) in placed.items():
        cv2.circle(disp, (int(px), int(py)), 5, (0, 255, 255), -1)
        cv2.putText(disp, name, (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
    banner = f"CLICK: {target}" if target else "(all landmarks placed)"
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(disp, f"{banner}    [{len(placed)} placed]", (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    return disp


# ── Multi-anchor payload ──────────────────────────────────────────────────────

def build_anchor(frame_idx: int, image_points: dict[str, list[int]]) -> dict | None:
    """One anchor dict (matching the on-disk shape), or None if the points
    don't pass the gate."""
    H, mean_e, max_e, valid = compute_anchor(image_points)
    if H is None:
        return None
    return {
        "frame_idx": frame_idx,
        "image_points": {k: [int(v[0]), int(v[1])] for k, v in image_points.items()},
        "homography": H.tolist(),
        "reprojection_mean_px": mean_e,
        "reprojection_max_px": max_e,
    }


def assemble_calibration(anchors: list[dict], clip_name: str, fps: float) -> dict:
    """The multi-anchor calibration payload HomographyManager.from_calibration()
    reads. For a fresh collection (unlike the CLI's --append, there's no
    previously-trusted anchor), primary_frame_idx -- the single static H the
    whole-match analytics pass rides on -- is the anchor with the LOWEST
    reprojection error, i.e. the most trustworthy H, not just the earliest."""
    anchors = sorted(anchors, key=lambda a: a["frame_idx"])
    if not anchors:
        return {"clip": clip_name, "fps": fps, "primary_frame_idx": None, "anchors": []}
    primary = min(anchors, key=lambda a: a.get("reprojection_mean_px", 1e9))
    return {
        "clip": clip_name,
        "fps": fps,
        "primary_frame_idx": primary["frame_idx"],
        "anchors": anchors,
    }
