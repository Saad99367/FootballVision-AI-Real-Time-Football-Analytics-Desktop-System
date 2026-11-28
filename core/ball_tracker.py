"""Dedicated Kalman-filter ball tracker with motion validation and short-gap interpolation."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple
import numpy as np

from core.data_models import BallState, Detection, ObjectCategory, PositionStatus
from core.pitch_mapper import AutomaticPitchMapper
from utils.geometry import bbox_center, euclidean_distance


class BallTracker:
    """Tracks the football using a 2D constant-velocity Kalman Filter."""

    def __init__(
        self,
        max_prediction_frames: int = 15,
        max_jump_px_per_frame: float = 220.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
        min_confidence: float = 0.06,
        trail_length: int = 25,
    ) -> None:
        self.max_prediction_frames = max(1, int(max_prediction_frames))
        self.max_jump_px_per_frame = float(max_jump_px_per_frame)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self.min_confidence = float(min_confidence)
        self.trail_length = int(trail_length)

        self._initialized: bool = False
        self._x = np.zeros(4, dtype=np.float64)  # [px, py, vx, vy]
        self._P = np.eye(4, dtype=np.float64) * 50.0
        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.92, 0.0],
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=np.float64,
        )
        self._H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        self._Q = np.eye(4, dtype=np.float64) * self.process_noise
        self._R = np.eye(2, dtype=np.float64) * self.measurement_noise

        self._frames_since_observed: int = 0
        self._last_bbox: Optional[Tuple[float, float, float, float]] = None
        self._last_conf: float = 0.0
        self._trail_image: Deque[Tuple[float, float]] = deque(maxlen=self.trail_length)
        self._trail_pitch: Deque[Tuple[float, float]] = deque(maxlen=self.trail_length)

    def reset(self) -> None:
        """Reset Kalman state and ball trails (e.g. on seek or camera cut)."""
        self._initialized = False
        self._x = np.zeros(4, dtype=np.float64)
        self._P = np.eye(4, dtype=np.float64) * 50.0
        self._frames_since_observed = 0
        self._last_bbox = None
        self._last_conf = 0.0
        self._trail_image.clear()
        self._trail_pitch.clear()

    def _predict_kf(self) -> Tuple[float, float]:
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        return (float(self._x[0]), float(self._x[1]))

    def _update_kf(self, meas: Tuple[float, float]) -> Tuple[float, float]:
        z = np.array([meas[0], meas[1]], dtype=np.float64)
        y = z - self._H @ self._x
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)
        self._x = self._x + K @ y
        self._P = (np.eye(4) - K @ self._H) @ self._P
        return (float(self._x[0]), float(self._x[1]))

    @property
    def roi_recovery_center(self) -> Optional[Tuple[float, float]]:
        """Return ROI center on throttled missed frames (0, 2, 4) to save GPU budget."""
        if self._initialized and self._frames_since_observed in (0, 2, 4):
            return (float(self._x[0]), float(self._x[1]))
        return None

    def update(
        self,
        detections: List[Detection],
        pitch_mapper: Optional[AutomaticPitchMapper] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        camera_dx: float = 0.0,
        camera_dy: float = 0.0,
        scene_cut: bool = False,
    ) -> BallState:
        """Update ball state from current frame detections."""
        if scene_cut:
            self.reset()

        ball_dets = [
            d
            for d in detections
            if d.category == ObjectCategory.BALL and d.confidence >= self.min_confidence
        ]

        predicted_pos: Optional[Tuple[float, float]] = None
        if self._initialized:
            self._x[0] += camera_dx
            self._x[1] += camera_dy
            predicted_pos = self._predict_kf()

        chosen: Optional[Detection] = None
        if ball_dets:
            if not self._initialized or predicted_pos is None:
                chosen = max(ball_dets, key=lambda d: d.confidence)
            else:
                res_scale = (float(frame_shape[1]) / 640.0) if frame_shape is not None else 1.0
                allowed_jump = (
                    self.max_jump_px_per_frame
                    * max(1.0, res_scale)
                    * max(1, self._frames_since_observed + 1)
                )
                candidates = []
                for det in ball_dets:
                    c = bbox_center(det.bbox)
                    dist = euclidean_distance(c, predicted_pos)
                    if dist <= allowed_jump:
                        candidates.append((dist - 40.0 * det.confidence, det))
                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    chosen = candidates[0][1]
                elif self._frames_since_observed >= 2:
                    best = max(ball_dets, key=lambda d: d.confidence)
                    if best.confidence >= max(0.12, self.min_confidence):
                        chosen = best
                        self._initialized = False

        if chosen is not None:
            meas_pt = bbox_center(chosen.bbox)
            if not self._initialized:
                self._x = np.array([meas_pt[0], meas_pt[1], 0.0, 0.0], dtype=np.float64)
                self._P = np.eye(4, dtype=np.float64) * 20.0
                self._initialized = True
                pos_px = meas_pt
            else:
                pos_px = self._update_kf(meas_pt)

            self._frames_since_observed = 0
            self._last_bbox = chosen.bbox
            self._last_conf = chosen.confidence
            pitch_pos = (
                pitch_mapper.image_to_pitch(pos_px, frame_shape)
                if pitch_mapper is not None and frame_shape is not None
                else None
            )
            self._trail_image.append(pos_px)
            if pitch_pos is not None:
                self._trail_pitch.append(pitch_pos)

            return BallState(
                bbox=chosen.bbox,
                image_position=pos_px,
                pitch_position=pitch_pos,
                confidence=chosen.confidence,
                status=PositionStatus.OBSERVED,
                frames_since_observed=0,
                velocity_px=(float(self._x[2]), float(self._x[3])),
                is_valid=True,
                trail_pitch=list(self._trail_pitch),
                trail_image=list(self._trail_image),
            )

        if self._initialized and predicted_pos is not None:
            self._frames_since_observed += 1
            if self._frames_since_observed <= self.max_prediction_frames:
                pitch_pos = (
                    pitch_mapper.image_to_pitch(predicted_pos, frame_shape)
                    if pitch_mapper is not None and frame_shape is not None
                    else None
                )
                decay = max(
                    0.05,
                    1.0 - self._frames_since_observed / float(self.max_prediction_frames + 1),
                )
                self._trail_image.append(predicted_pos)
                if pitch_pos is not None:
                    self._trail_pitch.append(pitch_pos)

                pred_bbox = None
                if self._last_bbox is not None:
                    w = self._last_bbox[2] - self._last_bbox[0]
                    h = self._last_bbox[3] - self._last_bbox[1]
                    pred_bbox = (
                        predicted_pos[0] - w * 0.5,
                        predicted_pos[1] - h * 0.5,
                        predicted_pos[0] + w * 0.5,
                        predicted_pos[1] + h * 0.5,
                    )

                return BallState(
                    bbox=pred_bbox,
                    image_position=predicted_pos,
                    pitch_position=pitch_pos,
                    confidence=self._last_conf * decay,
                    status=PositionStatus.PREDICTED,
                    frames_since_observed=self._frames_since_observed,
                    velocity_px=(float(self._x[2]), float(self._x[3])),
                    is_valid=True,
                    trail_pitch=list(self._trail_pitch),
                    trail_image=list(self._trail_image),
                )
            self._initialized = False

        return BallState(
            is_valid=False,
            frames_since_observed=self._frames_since_observed,
            trail_pitch=list(self._trail_pitch),
            trail_image=list(self._trail_image),
        )

    @staticmethod
    def interpolate_short_gaps(
        positions: List[Optional[Tuple[float, float]]],
        max_gap: int = 10,
    ) -> List[Tuple[Optional[Tuple[float, float]], PositionStatus]]:
        """Offline short-gap linear interpolation for missing ball positions."""
        n = len(positions)
        out: List[Tuple[Optional[Tuple[float, float]], PositionStatus]] = [
            (p, PositionStatus.OBSERVED if p is not None else PositionStatus.PREDICTED)
            for p in positions
        ]
        i = 0
        while i < n:
            if positions[i] is not None:
                i += 1
                continue
            start = i - 1
            j = i
            while j < n and positions[j] is None:
                j += 1
            gap_len = j - i
            if start >= 0 and j < n and gap_len <= max_gap:
                p0 = positions[start]
                p1 = positions[j]
                assert p0 is not None and p1 is not None
                for k in range(1, gap_len + 1):
                    t = k / float(gap_len + 1)
                    interp = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
                    out[start + k] = (interp, PositionStatus.INTERPOLATED)
            i = j
        return out
