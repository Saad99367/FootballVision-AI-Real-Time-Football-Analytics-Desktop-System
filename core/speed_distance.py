"""Automatic per-frame camera-compensated player speed and distance estimator.

Works reliably on every frame without manual pitch calibration by:
1. Warping each tracked player's recent ground-contact positions through the
   estimated inter-frame camera transform (removing camera pan/tilt/zoom).
2. Measuring displacement over a sliding multi-frame window (~5 frames) to
   suppress single-frame bounding-box jitter.
3. Converting pixel displacement to meters using the perspective-aware local
   pixels-per-meter scale from AutomaticPitchMapper.
4. Applying EMA smoothing, stationary deadband filtering, and realistic
   physiological speed capping (36 km/h).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import math
import numpy as np

from core.data_models import (
    CameraMotion,
    ObjectCategory,
    PlayerStats,
    TrackedObject,
)
from core.pitch_mapper import AutomaticPitchMapper
from utils.geometry import ema_point


@dataclass
class _TrackMotionHistory:
    # Each entry stores (timestamp_sec, ground_x_px, ground_y_px, bbox_h_px)
    # All coordinates are kept aligned in the CURRENT frame's pixel space via camera warp!
    points: Deque[Tuple[float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=8)
    )
    smoothed_pitch: Optional[Tuple[float, float]] = None
    smoothed_speed_kmh: float = 0.0
    speed_sum: float = 0.0
    speed_samples: int = 0
    in_sprint: bool = False
    trail_pitch: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=40))


def _warp_point_homography(
    x: float, y: float, H: np.ndarray
) -> Tuple[float, float]:
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(w) < 1e-8:
        return (x, y)
    nx = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    ny = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    return (float(nx), float(ny))


class SpeedDistanceEstimator:
    """Computes real-time speed (km/h) and distance (m) per player on every frame."""

    def __init__(
        self,
        window_frames: int = 5,
        ema_alpha: float = 0.30,
        max_plausible_speed_kmh: float = 36.0,
        stationary_deadband_kmh: float = 1.0,
        max_gap_seconds: float = 0.60,
        sprint_threshold_kmh: float = 24.0,
        trail_length: int = 35,
    ) -> None:
        self.window_frames = max(2, int(window_frames))
        self.ema_alpha = float(ema_alpha)
        self.max_plausible_speed_kmh = float(max_plausible_speed_kmh)
        self.stationary_deadband_kmh = float(stationary_deadband_kmh)
        self.max_gap_seconds = float(max_gap_seconds)
        self.sprint_threshold_kmh = float(sprint_threshold_kmh)
        self.trail_length = int(trail_length)

        self._history: Dict[int, _TrackMotionHistory] = {}
        self._stats: Dict[int, PlayerStats] = {}
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        self._history.clear()
        self._stats.clear()
        self._last_timestamp = None

    def notify_discontinuity(self) -> None:
        """Clear pixel buffers on seek or broadcast camera cut to avoid bogus spikes."""
        for hist in self._history.values():
            hist.points.clear()
            hist.in_sprint = False
        self._last_timestamp = None

    def get_all_stats(self) -> Dict[int, PlayerStats]:
        return dict(self._stats)

    def update(
        self,
        tracks: List[TrackedObject],
        timestamp_sec: float,
        frame_height: int,
        pitch_mapper: AutomaticPitchMapper,
        camera_motion: Optional[CameraMotion] = None,
    ) -> Dict[int, PlayerStats]:
        """Estimate speed (km/h) and distance (m) for every tracked player in the current frame."""
        scene_cut = bool(camera_motion is not None and camera_motion.scene_cut)
        if scene_cut:
            self.notify_discontinuity()

        frame_dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = timestamp_sec - self._last_timestamp
            if 1e-4 < raw_dt <= self.max_gap_seconds:
                frame_dt = raw_dt
            elif raw_dt > self.max_gap_seconds or raw_dt <= 0.0:
                self.notify_discontinuity()
        self._last_timestamp = timestamp_sec

        # 1. Warp all historical pixel positions into the current frame's coordinates.
        # If camera motion estimation failed on this frame (non-first frame), do NOT
        # inject raw uncompensated camera pan into player speeds!
        has_valid_cam = bool(
            camera_motion is not None
            and camera_motion.valid
            and camera_motion.homography is not None
        )
        if has_valid_cam:
            H_cam = camera_motion.homography
            assert H_cam is not None
            for hist in self._history.values():
                if not hist.points:
                    continue
                warped_pts: Deque[Tuple[float, float, float, float]] = deque(
                    maxlen=hist.points.maxlen
                )
                for ts, px, py, bh in hist.points:
                    wx, wy = _warp_point_homography(px, py, H_cam)
                    warped_pts.append((ts, wx, wy, bh))
                hist.points = warped_pts

        active_ids = set()
        for trk in tracks:
            if trk.category == ObjectCategory.BALL:
                continue

            tid = trk.track_id
            active_ids.add(tid)

            if tid not in self._stats:
                self._stats[tid] = PlayerStats(
                    track_id=tid,
                    category=trk.category,
                    team=trk.team,
                )
            if tid not in self._history:
                self._history[tid] = _TrackMotionHistory(
                    points=deque(maxlen=self.window_frames + 2),
                    trail_pitch=deque(maxlen=self.trail_length),
                )

            st = self._stats[tid]
            hist = self._history[tid]
            st.team = trk.team
            st.category = trk.category
            st.frames_tracked += 1
            st.last_seen_timestamp = timestamp_sec

            # Smooth 2D pitch coordinates for clean tactical map trails
            if trk.pitch_position is not None:
                smooth_p = ema_point(hist.smoothed_pitch, trk.pitch_position, alpha=0.35)
                hist.smoothed_pitch = smooth_p
                trk.smoothed_pitch_position = smooth_p
                hist.trail_pitch.append(smooth_p)
                trk.trail_pitch = list(hist.trail_pitch)
                st.last_pitch_position = smooth_p

            gx, gy = trk.ground_point
            bh = max(4.0, trk.bbox[3] - trk.bbox[1])

            # Check for occlusion gap on this specific track
            if hist.points and (timestamp_sec - hist.points[-1][0]) > self.max_gap_seconds:
                hist.points.clear()
                hist.in_sprint = False

            # Only update velocity when camera motion was validly compensated (or first sample)
            if has_valid_cam or not hist.points:
                hist.points.append((timestamp_sec, gx, gy, bh))

            # Estimate speed only after at least 4 camera-compensated samples (eliminates
            # bogus 20+ km/h spikes on brand-new tracks from 1-frame bbox edge jitter!)
            min_samples = min(4, self.window_frames)
            if has_valid_cam and len(hist.points) >= min_samples:
                idx_ref = max(0, len(hist.points) - self.window_frames)
                ref_ts, ref_x, ref_y, ref_bh = hist.points[idx_ref]
                dt_win = timestamp_sec - ref_ts

                if 0.08 <= dt_win <= self.max_gap_seconds * 2.0:
                    dx_px = gx - ref_x
                    dy_px = gy - ref_y
                    mid_y = 0.5 * (gy + ref_y)
                    mid_bh = 0.5 * (bh + ref_bh)
                    dx_m, dy_m = pitch_mapper.pixel_displacement_to_meters(
                        dx_px, dy_px, foot_y=mid_y, frame_height=frame_height, bbox_height_px=mid_bh
                    )
                    dist_win_m = math.hypot(dx_m, dy_m)
                    inst_speed_kmh = (dist_win_m / dt_win) * 3.6

                    if inst_speed_kmh <= self.max_plausible_speed_kmh:
                        if inst_speed_kmh < self.stationary_deadband_kmh:
                            inst_speed_kmh = 0.0

                        a = self.ema_alpha
                        hist.smoothed_speed_kmh = (
                            a * inst_speed_kmh + (1.0 - a) * hist.smoothed_speed_kmh
                        )
                        if hist.smoothed_speed_kmh < 0.4:
                            hist.smoothed_speed_kmh = 0.0

                        st.current_speed_kmh = hist.smoothed_speed_kmh
                        hist.speed_sum += st.current_speed_kmh
                        hist.speed_samples += 1
                        st.avg_speed_kmh = hist.speed_sum / hist.speed_samples
                        if st.current_speed_kmh > st.max_speed_kmh:
                            st.max_speed_kmh = st.current_speed_kmh

                        # Integrate distance smoothly from filtered velocity * frame_dt
                        if frame_dt > 0.0 and st.current_speed_kmh > 0.0:
                            st.total_distance_m += (st.current_speed_kmh / 3.6) * frame_dt

                        # Sprint counter with hysteresis
                        if not hist.in_sprint and st.current_speed_kmh >= self.sprint_threshold_kmh:
                            hist.in_sprint = True
                            st.sprint_count += 1
                        elif hist.in_sprint and st.current_speed_kmh < (self.sprint_threshold_kmh - 3.0):
                            hist.in_sprint = False

            trk.speed_kmh = st.current_speed_kmh
            trk.total_distance_m = st.total_distance_m

        # Prune stale motion history dicts so memory never grows unbounded on long matches
        if len(self._history) > 250:
            stale = [
                tid
                for tid in list(self._history.keys())
                if tid not in active_ids
                and (timestamp_sec - self._stats[tid].last_seen_timestamp) > 30.0
            ]
            for tid in stale:
                del self._history[tid]

        return dict(self._stats)
