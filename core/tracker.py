"""Persistent multi-object tracker supporting ByteTrack and BoT-SORT.

Designed to work seamlessly with ONNX Runtime detections as well as PyTorch
detections, with Kalman-filtered bounding box prediction, two-stage high/low
confidence Hungarian association, optional camera-motion compensation (BoT-SORT),
and optional HSV appearance Re-ID matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from core.data_models import Detection, ObjectCategory, PositionStatus, TrackedObject
from utils.geometry import bbox_bottom_center, compute_iou_matrix
from utils.logger import get_logger

logger = get_logger("tracker")


class _BoxKalmanFilter:
    """Constant-velocity Kalman filter for bounding box [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox: Tuple[float, float, float, float]) -> None:
        cx, cy, w, h = self._xyxy_to_cxcywh(bbox)
        self.x = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 50.0, 50.0])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.25, 0.25, 0.1, 0.1])
        self.R = np.diag([4.0, 4.0, 6.0, 6.0])

    @staticmethod
    def _xyxy_to_cxcywh(bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox
        w = max(2.0, x2 - x1)
        h = max(2.0, y2 - y1)
        return (x1 + w * 0.5, y1 + h * 0.5, w, h)

    def predict(self) -> Tuple[float, float, float, float]:
        self.x = self.F @ self.x
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.get_xyxy()

    def update(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        z = np.array(self._xyxy_to_cxcywh(bbox), dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return self.get_xyxy()

    def apply_camera_homography(self, homography: np.ndarray) -> None:
        """Warp predicted box center using inter-frame camera homography (BoT-SORT CMC)."""
        pt = np.array([[[self.x[0], self.x[1]]]], dtype=np.float32)
        warped = cv2.perspectiveTransform(pt, homography.astype(np.float32))[0, 0]
        if np.all(np.isfinite(warped)):
            self.x[0] = float(warped[0])
            self.x[1] = float(warped[1])

    def get_xyxy(self) -> Tuple[float, float, float, float]:
        cx, cy, w, h = self.x[:4]
        return (
            float(cx - w * 0.5),
            float(cy - h * 0.5),
            float(cx + w * 0.5),
            float(cy + h * 0.5),
        )


def _extract_appearance_feature(
    frame_bgr: Optional[np.ndarray],
    bbox: Tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    """Extract normalized HSV color histogram from upper-body crop for lightweight Re-ID."""
    if frame_bgr is None:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))
    if (x2 - x1) < 6 or (y2 - y1) < 10:
        return None
    # Focus on torso region to reduce background grass
    ty1 = y1 + int(0.15 * (y2 - y1))
    ty2 = y1 + int(0.60 * (y2 - y1))
    tx1 = x1 + int(0.15 * (x2 - x1))
    tx2 = x2 - int(0.15 * (x2 - x1))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return (hist / norm).astype(np.float32)


@dataclass
class _TrackState:
    """Internal state for a single tracked entity."""

    track_id: int
    kf: _BoxKalmanFilter
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    category: ObjectCategory
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    feature: Optional[np.ndarray] = None
    history_image: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=120))


class MultiObjectTracker:
    """Configurable ByteTrack / BoT-SORT multi-object tracker."""

    def __init__(
        self,
        algorithm: str = "bytetrack",
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        max_history_length: int = 120,
        reid_enabled: bool = False,
        appearance_weight: float = 0.25,
    ) -> None:
        self.algorithm = algorithm.lower()
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.track_buffer = int(track_buffer)
        self.max_history_length = int(max_history_length)
        self.reid_enabled = bool(reid_enabled)
        self.appearance_weight = float(appearance_weight)

        self._next_id: int = 1
        self._tracks: Dict[int, _TrackState] = {}
        self._history_archive: Dict[int, Deque[Tuple[float, float]]] = {}

    def reset(self) -> None:
        """Reset all active tracks and ID counters."""
        self._next_id = 1
        self._tracks.clear()
        self._history_archive.clear()

    def set_algorithm(self, algorithm: str, reid_enabled: Optional[bool] = None) -> None:
        self.algorithm = algorithm.lower()
        if reid_enabled is not None:
            self.reid_enabled = bool(reid_enabled)
        logger.info(
            "Tracker configured: algorithm=%s, reid=%s",
            self.algorithm,
            self.reid_enabled,
        )

    def get_track_history(self, track_id: int) -> List[Tuple[float, float]]:
        """Return image-space ground-contact trajectory for a track ID."""
        if track_id in self._tracks:
            return list(self._tracks[track_id].history_image)
        if track_id in self._history_archive:
            return list(self._history_archive[track_id])
        return []

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[np.ndarray] = None,
        camera_homography: Optional[np.ndarray] = None,
    ) -> List[TrackedObject]:
        """Update tracker with non-ball detections (players, goalkeepers, referees).

        Ball detections are handled by the dedicated BallTracker module, so they
        are excluded here if passed in.
        """
        non_ball = [d for d in detections if d.category != ObjectCategory.BALL]

        # 1. Predict all existing tracks (with BoT-SORT camera motion compensation if enabled)
        use_cmc = self.algorithm == "botsort" and camera_homography is not None
        for trk in self._tracks.values():
            if use_cmc and camera_homography is not None:
                trk.kf.apply_camera_homography(camera_homography)
            trk.bbox = trk.kf.predict()
            trk.age += 1
            trk.time_since_update += 1

        # 2. Partition detections into high- and low-confidence sets (ByteTrack two-stage)
        high_dets = [d for d in non_ball if d.confidence >= self.track_high_thresh]
        low_dets = [
            d
            for d in non_ball
            if self.track_low_thresh <= d.confidence < self.track_high_thresh
        ]

        use_reid = self.algorithm == "botsort" or self.reid_enabled
        high_feats = (
            [_extract_appearance_feature(frame_bgr, d.bbox) for d in high_dets]
            if use_reid
            else [None] * len(high_dets)
        )

        active_ids = list(self._tracks.keys())

        # Stage 1: Match active tracks to high-confidence detections
        matched_t1, unmatched_tracks, unmatched_high = self._associate(
            active_ids,
            high_dets,
            high_feats,
            iou_gate=1.0 - self.match_thresh,
            use_appearance=use_reid,
        )

        for tid, det_idx in matched_t1:
            self._update_track(self._tracks[tid], high_dets[det_idx], high_feats[det_idx])

        # Stage 2: Match remaining recently-seen tracks to low-confidence detections
        remaining_recent = [
            tid for tid in unmatched_tracks if self._tracks[tid].time_since_update <= 3
        ]
        matched_t2, _, _ = self._associate(
            remaining_recent,
            low_dets,
            [None] * len(low_dets),
            iou_gate=0.15,
            use_appearance=False,
        )
        for tid, det_idx in matched_t2:
            self._update_track(self._tracks[tid], low_dets[det_idx], None)

        # Stage 3: Spawn new tracks from unmatched high-confidence detections
        for det_idx in unmatched_high:
            det = high_dets[det_idx]
            if det.confidence >= self.new_track_thresh:
                self._create_track(det, high_feats[det_idx])

        # Stage 4: Prune stale tracks safely
        stale_ids = [
            tid
            for tid, trk in self._tracks.items()
            if trk.time_since_update > self.track_buffer
        ]
        for tid in stale_ids:
            self._history_archive[tid] = self._tracks[tid].history_image
            del self._tracks[tid]

        # Build output TrackedObjects for currently observed tracks
        results: List[TrackedObject] = []
        for tid, trk in self._tracks.items():
            if trk.time_since_update == 0:
                gp = bbox_bottom_center(trk.bbox)
                results.append(
                    TrackedObject(
                        track_id=tid,
                        bbox=trk.bbox,
                        confidence=trk.confidence,
                        class_id=trk.class_id,
                        class_name=trk.class_name,
                        category=trk.category,
                        ground_point=gp,
                        position_status=PositionStatus.OBSERVED,
                        trail_image=list(trk.history_image),
                    )
                )
        return results

    def _associate(
        self,
        track_ids: List[int],
        detections: List[Detection],
        det_features: List[Optional[np.ndarray]],
        iou_gate: float,
        use_appearance: bool,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not detections:
            return [], list(track_ids), list(range(len(detections)))

        trk_boxes = np.array([self._tracks[tid].bbox for tid in track_ids], dtype=np.float32)
        det_boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        iou_mat = compute_iou_matrix(trk_boxes, det_boxes)
        cost_mat = 1.0 - iou_mat

        # Penalize cross-category mismatch (e.g., referee vs player)
        for i, tid in enumerate(track_ids):
            t_cat = self._tracks[tid].category
            for j, det in enumerate(detections):
                if t_cat != det.category and {t_cat, det.category} != {
                    ObjectCategory.PLAYER,
                    ObjectCategory.GOALKEEPER,
                }:
                    cost_mat[i, j] += 0.5

        if use_appearance:
            w_app = max(0.0, min(0.5, self.appearance_weight))
            for i, tid in enumerate(track_ids):
                t_feat = self._tracks[tid].feature
                if t_feat is None:
                    continue
                for j, d_feat in enumerate(det_features):
                    if d_feat is None:
                        continue
                    cos_dist = float(1.0 - np.clip(np.dot(t_feat, d_feat), -1.0, 1.0))
                    cost_mat[i, j] = (1.0 - w_app) * cost_mat[i, j] + w_app * cos_dist

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matched: List[Tuple[int, int]] = []
        matched_rows = set()
        matched_cols = set()

        max_cost = 1.0 - max(0.05, iou_gate)
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= max(0.05, iou_gate) and cost_mat[r, c] <= max_cost + 0.15:
                matched.append((track_ids[r], int(c)))
                matched_rows.add(r)
                matched_cols.add(c)

        unmatched_tracks = [track_ids[i] for i in range(len(track_ids)) if i not in matched_rows]
        unmatched_dets = [j for j in range(len(detections)) if j not in matched_cols]
        return matched, unmatched_tracks, unmatched_dets

    def _create_track(
        self, det: Detection, feat: Optional[np.ndarray]
    ) -> _TrackState:
        tid = self._next_id
        self._next_id += 1
        kf = _BoxKalmanFilter(det.bbox)
        hist: Deque[Tuple[float, float]] = deque(maxlen=self.max_history_length)
        hist.append(bbox_bottom_center(det.bbox))
        trk = _TrackState(
            track_id=tid,
            kf=kf,
            bbox=det.bbox,
            confidence=det.confidence,
            class_id=det.class_id,
            class_name=det.class_name,
            category=det.category,
            feature=feat,
            history_image=hist,
        )
        self._tracks[tid] = trk
        return trk

    @staticmethod
    def _update_track(
        trk: _TrackState, det: Detection, feat: Optional[np.ndarray]
    ) -> None:
        trk.bbox = trk.kf.update(det.bbox)
        trk.confidence = det.confidence
        trk.class_id = det.class_id
        trk.class_name = det.class_name
        trk.category = det.category
        trk.hits += 1
        trk.time_since_update = 0
        trk.history_image.append(bbox_bottom_center(trk.bbox))
        if feat is not None:
            if trk.feature is None:
                trk.feature = feat
            else:
                blended = 0.8 * trk.feature + 0.2 * feat
                norm = float(np.linalg.norm(blended))
                if norm > 1e-6:
                    trk.feature = (blended / norm).astype(np.float32)
