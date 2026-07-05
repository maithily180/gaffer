"""
gaffer/calibration/keypoint_calibrator.py
─────────────────────────────────────────
Automatic per-frame pitch calibration via a YOLO-pose pitch-keypoint model
(v4.1 -- the enabler that removes manual click-calibration and lets any clip
be analyzed). Detects named pitch landmarks in each frame, matches them to
their known world coordinates, and solves a homography with the SAME
HomographyEstimator the manual path uses -- so everything downstream
(projection, minimap, analytics, confidence states) is unchanged; only where
H comes from differs.

Status: SHIPPED READY, activates when weights exist at
config.PITCH_KEYPOINTS_MODEL_PATH (weights/pitch_keypoints.pt). Until then
KeypointCalibrator.available is False and the pipeline keeps using manual
calibration -- import and construction never fail just because the model
isn't trained yet. Train it with notebooks/06_pitch_keypoints.ipynb.

Single source of truth for the keypoint layout: PITCH_KEYPOINT_NAMES below.
The training notebook labels its dataset in exactly this order, so the
model's keypoint index i always corresponds to PITCH_KEYPOINT_NAMES[i] --
the index->world mapping is a contract, not a guess against an unknown
model's layout.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gaffer import config
from gaffer.calibration.homography import HomographyEstimator

# The ordered landmark set the pose model is trained to detect. Kept in a
# fixed, explicit order (NOT dict-iteration order) because the model's output
# keypoint index must map to a stable world point. Every name must exist in
# config.PITCH_KEYPOINTS.
PITCH_KEYPOINT_NAMES: list[str] = [
    "left_corner_top", "left_corner_bottom",
    "right_corner_top", "right_corner_bottom",
    "left_penalty_spot", "right_penalty_spot", "center_spot",
    "left_goal_center", "right_goal_center",
    "halfway_line_top", "halfway_line_bottom",
    "left_penalty_box_tl", "left_penalty_box_tr", "left_penalty_box_br", "left_penalty_box_bl",
    "right_penalty_box_tl", "right_penalty_box_tr", "right_penalty_box_br", "right_penalty_box_bl",
    "left_six_yard_tl", "left_six_yard_tr", "left_six_yard_br", "left_six_yard_bl",
    "right_six_yard_tl", "right_six_yard_tr", "right_six_yard_br", "right_six_yard_bl",
    "left_arc_apex", "right_arc_apex",
]

# world (metres) for each index, resolved once
_KEYPOINT_WORLD = np.array([config.PITCH_KEYPOINTS[n] for n in PITCH_KEYPOINT_NAMES],
                           dtype=np.float32)

_DEFAULT_WEIGHTS = getattr(config, "PITCH_KEYPOINTS_MODEL_PATH",
                           config.ROOT / "weights" / "pitch_keypoints.pt")


class KeypointCalibrator:
    """Per-frame homography from detected pitch keypoints. Never raises on
    construction if the model isn't present -- check .available first."""

    def __init__(self, weights_path: str | Path | None = None,
                 conf_thresh: float = 0.5, min_points: int = 5):
        self.weights_path = Path(weights_path or _DEFAULT_WEIGHTS)
        self.conf_thresh = conf_thresh
        self.min_points = min_points
        self._est = HomographyEstimator()
        self._model = None
        if self.weights_path.exists():
            try:
                from ultralytics import YOLO
                self._model = YOLO(str(self.weights_path))
            except Exception:
                self._model = None   # ultralytics missing or bad weights -> stay unavailable

    @property
    def available(self) -> bool:
        return self._model is not None

    def estimate(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, int]:
        """(H, n_points_used) for this frame, or (None, 0) if too few
        confident, well-spread keypoints to trust a homography. Same
        <4-points / collinear rejection the manual path enforces, plus a
        confidence gate on the detections themselves."""
        if self._model is None:
            return None, 0

        res = self._model.predict(frame_bgr, verbose=False)[0]
        if res.keypoints is None or res.keypoints.xy is None or len(res.keypoints.xy) == 0:
            return None, 0

        xy = res.keypoints.xy[0].cpu().numpy()          # (K, 2) pixels
        conf = (res.keypoints.conf[0].cpu().numpy() if res.keypoints.conf is not None
                else np.ones(len(xy), dtype=np.float32))
        k = min(len(xy), len(_KEYPOINT_WORLD))
        keep = (conf[:k] >= self.conf_thresh) & (xy[:k, 0] > 0) & (xy[:k, 1] > 0)
        if keep.sum() < self.min_points:
            return None, 0

        image_pts = xy[:k][keep]
        world_pts = _KEYPOINT_WORLD[:k][keep]
        H, valid = self._est.compute(image_pts, world_pts)
        if H is None or not valid:
            return None, 0
        return H, int(keep.sum())
