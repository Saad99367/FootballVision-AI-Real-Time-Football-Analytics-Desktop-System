"""Automatic broadcast turf filter, perspective scale estimator, and 2D pitch mapper.

Solves three real broadcast-video problems without manual pitch calibration:
1. On-Pitch Filtering: builds a fast green-turf pitch mask so coaches in the
   concrete technical area, spectators in the stands, and cameramen are NEVER
   tracked as football players or referees.
2. Perspective-Aware Scale: fits player pixel height h(y) = a*y + b (1.78 m
   adult reference) across pitch depth y so local pixels-per-meter is accurate.
3. Realistic 2D Camera-Window Projection: instead of stretching a zoomed
   half-pitch camera across all 105 meters, detects whether the left or right
   pitch edge is visible and tracks camera pan smoothly across the 105 x 68 m pitch.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import numpy as np

from core.data_models import CameraMotion, Detection, ObjectCategory, TrackedObject


class AutomaticPitchMapper:
    """Zero-calibration turf filter, perspective scale estimator, and 2D pitch mapper."""

    def __init__(
        self,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
        avg_player_height_m: float = 1.78,
        vertical_foreshortening: float = 1.9,
        ema_alpha: float = 0.12,
    ) -> None:
        self.pitch_length_m = float(pitch_length_m)
        self.pitch_width_m = float(pitch_width_m)
        self.avg_player_height_m = float(avg_player_height_m)
        self.vertical_foreshortening = float(vertical_foreshortening)
        self.ema_alpha = float(ema_alpha)

        # Perspective scale model: h_px(y) = slope * y + intercept
        self._slope: Optional[float] = None
        self._intercept: Optional[float] = None
        self._default_ppm: Optional[float] = None

        # Downscaled (160x90) playable turf mask & detected pitch boundaries
        self._turf_mask_small: Optional[np.ndarray] = None
        self._turf_top_norm: float = 0.20
        self._turf_bottom_norm: float = 0.90
        self._left_edge_visible: bool = False
        self._right_edge_visible: bool = False
        self._left_turf_norm: float = 0.0
        self._right_turf_norm: float = 1.0

        # Smooth camera window center on the 105 m pitch (starts at midfield 52.5 m)
        self._cam_center_x_m: float = self.pitch_length_m * 0.5
        self._visible_span_x_m: float = 55.0
        self._frame_count: int = 0

    def reset(self) -> None:
        self._slope = None
        self._intercept = None
        self._default_ppm = None
        self._turf_mask_small = None
        self._turf_top_norm = 0.20
        self._turf_bottom_norm = 0.90
        self._left_edge_visible = False
        self._right_edge_visible = False
        self._left_turf_norm = 0.0
        self._right_turf_norm = 1.0
        self._cam_center_x_m = self.pitch_length_m * 0.5
        self._visible_span_x_m = 55.0
        self._frame_count = 0

    def update_turf_mask(self, frame_bgr: np.ndarray, force: bool = False) -> None:
        """Detect the main connected green playing field mask (fast 160x90 operation, <0.15ms)."""
        if not force and self._turf_mask_small is not None and (self._frame_count % 8) != 0:
            return

        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        raw_green = (
            (hsv[:, :, 0] >= 28)
            & (hsv[:, :, 0] <= 90)
            & (hsv[:, :, 1] >= 40)
            & (hsv[:, :, 2] >= 35)
        ).astype(np.uint8) * 255

        # Morphological close + largest connected component isolates the pitch from crowd/banners
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7))
        closed = cv2.morphologyEx(raw_green, cv2.MORPH_CLOSE, k_close)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if num_labels <= 1:
            return
        # Pick largest foreground component
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + int(np.argmax(areas))
        if int(areas[largest - 1]) < 160 * 90 * 0.15:
            return

        pitch_bin = (labels == largest).astype(np.uint8) * 255
        # Convex hull fills white lines, penalty spots, and players standing inside the pitch cleanly
        contours, _ = cv2.findContours(pitch_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        hull_mask = np.zeros((90, 160), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull, 255)
        self._turf_mask_small = hull_mask

        # Measure vertical turf bounds
        row_cov = (hull_mask > 0).mean(axis=1)
        rows = np.where(row_cov >= 0.25)[0]
        if len(rows) >= 12:
            top = float(rows[0]) / 90.0
            bot = float(rows[-1]) / 90.0
            a = 0.25
            self._turf_top_norm = a * top + (1.0 - a) * self._turf_top_norm
            self._turf_bottom_norm = a * bot + (1.0 - a) * self._turf_bottom_norm

        # Measure horizontal turf edges in the lower-mid band (avoids perspective trapezoid top corners)
        r0 = int(rows[0] + 0.40 * (rows[-1] - rows[0])) if len(rows) >= 12 else 36
        r1 = int(rows[0] + 0.85 * (rows[-1] - rows[0])) if len(rows) >= 12 else 75
        mid_band = hull_mask[r0:r1, :] > 0
        if mid_band.size > 0:
            col_cov = mid_band.mean(axis=0)
            cols = np.where(col_cov >= 0.45)[0]
            if len(cols) >= 20:
                left_c = float(cols[0]) / 160.0
                right_c = float(cols[-1]) / 160.0
                self._left_turf_norm = left_c
                self._right_turf_norm = right_c
                self._left_edge_visible = left_c > 0.08
                self._right_edge_visible = right_c < 0.92

    def is_on_pitch(
        self,
        ground_point: Tuple[float, float],
        frame_shape: Tuple[int, int],
        margin_px_small: int = 2,
    ) -> bool:
        """Return True if ground_point lies on the detected playable green pitch (filters out coaches/crowd)."""
        if self._turf_mask_small is None:
            return True
        fh, fw = frame_shape
        if fh <= 1 or fw <= 1:
            return True
        sx = int(np.clip(round(ground_point[0] / fw * 159.0), 0, 159))
        sy = int(np.clip(round(ground_point[1] / fh * 89.0), 0, 89))

        x0 = max(0, sx - margin_px_small)
        x1 = min(160, sx + margin_px_small + 1)
        y0 = max(0, sy - margin_px_small)
        y1 = min(90, sy + margin_px_small + 1)
        patch = self._turf_mask_small[y0:y1, x0:x1]
        return bool(np.any(patch > 0))

    def filter_on_pitch_detections(
        self,
        detections: List[Detection],
        frame_shape: Tuple[int, int],
    ) -> List[Detection]:
        """Filter out off-pitch coaches, cameramen, and spectators while keeping players & ball."""
        if self._turf_mask_small is None:
            return detections
        filtered: List[Detection] = []
        fh, fw = frame_shape
        for d in detections:
            if d.category == ObjectCategory.BALL:
                # Ball can be airborne slightly above far touchline; keep within generous top margin
                cx, cy = d.center
                if cy >= max(0.0, (self._turf_top_norm - 0.14) * fh):
                    filtered.append(d)
                continue
            # Players, goalkeepers, referees must have feet inside the playable green turf hull
            if self.is_on_pitch(d.bottom_center, frame_shape, margin_px_small=2):
                filtered.append(d)
        return filtered

    def update(
        self,
        frame_bgr: np.ndarray,
        tracks: List[TrackedObject],
        camera_motion: Optional[CameraMotion] = None,
    ) -> None:
        """Update perspective player-height model and smooth 2D pitch camera window."""
        scene_cut = bool(camera_motion is not None and camera_motion.scene_cut)
        if scene_cut:
            self._slope = None
            self._intercept = None
            self._default_ppm = None
            self._cam_center_x_m = self.pitch_length_m * 0.5

        h, w = frame_bgr.shape[:2]
        if h <= 1 or w <= 1:
            return

        self.update_turf_mask(frame_bgr, force=scene_cut)
        self._frame_count += 1

        # 1. Fit robust player pixel-height vs foot-y perspective gradient
        ys: List[float] = []
        hs: List[float] = []
        for trk in tracks:
            if trk.category not in (
                ObjectCategory.PLAYER,
                ObjectCategory.GOALKEEPER,
                ObjectCategory.REFEREE,
            ):
                continue
            x1, y1, x2, y2 = trk.bbox
            bh = y2 - y1
            bw = x2 - x1
            if bh < max(10.0, h * 0.035) or bh > h * 0.45:
                continue
            aspect = bh / max(bw, 1.0)
            if aspect < 1.1 or aspect > 4.8:
                continue
            ys.append(float(y2))
            hs.append(float(bh))

        if hs:
            hs_arr = np.asarray(hs, dtype=np.float64)
            ys_arr = np.asarray(ys, dtype=np.float64)
            med_h = float(np.median(hs_arr))
            inliers = np.abs(hs_arr - med_h) <= max(6.0, 0.35 * med_h)
            hs_in = hs_arr[inliers]
            ys_in = ys_arr[inliers]

            if len(hs_in) > 0:
                new_default_ppm = float(np.median(hs_in)) / self.avg_player_height_m
                if self._default_ppm is None:
                    self._default_ppm = new_default_ppm
                else:
                    a = self.ema_alpha
                    self._default_ppm = a * new_default_ppm + (1.0 - a) * self._default_ppm

                if len(ys_in) >= 5 and (float(ys_in.max() - ys_in.min()) >= h * 0.12):
                    slope, _ = np.polyfit(ys_in, hs_in, 1)
                    slope = float(np.clip(slope, 0.0, 0.25))
                    intercept = float(np.median(hs_in) - slope * float(np.median(ys_in)))
                    if self._slope is None or self._intercept is None:
                        self._slope = slope
                        self._intercept = intercept
                    else:
                        a = self.ema_alpha
                        self._slope = a * slope + (1.0 - a) * self._slope
                        self._intercept = a * intercept + (1.0 - a) * self._intercept

        # 2. Estimate realistic horizontal pitch span visible in camera (meters)
        # Wide broadcast TV cameras typically cover 55..95 m across the frame width.
        mid_ppm = self.pixels_per_meter_at(h * 0.55, h)
        est_span = float(np.clip((w / max(mid_ppm, 1.0)) * 1.45, 58.0, self.pitch_length_m))
        self._visible_span_x_m = 0.15 * est_span + 0.85 * self._visible_span_x_m

        # 3. Smoothly track camera pan across the 105 m pitch
        if camera_motion is not None and camera_motion.valid and not scene_cut:
            pan_m = -float(camera_motion.dx) / max(mid_ppm, 1.0)
            self._cam_center_x_m += pan_m

        # Soft-anchor using visible goalkeeper side or visible pitch edges
        half_span = self._visible_span_x_m * 0.5
        gks = [t for t in tracks if t.category == ObjectCategory.GOALKEEPER]
        if gks:
            gk_x_norm = gks[0].ground_point[0] / float(w)
            if gk_x_norm > 0.65:
                target_cx = self.pitch_length_m - half_span
                self._cam_center_x_m = 0.12 * target_cx + 0.88 * self._cam_center_x_m
            elif gk_x_norm < 0.35:
                target_cx = half_span
                self._cam_center_x_m = 0.12 * target_cx + 0.88 * self._cam_center_x_m
        elif self._right_edge_visible and not self._left_edge_visible:
            target_cx = self.pitch_length_m - half_span
            self._cam_center_x_m = 0.10 * target_cx + 0.90 * self._cam_center_x_m
        elif self._left_edge_visible and not self._right_edge_visible:
            target_cx = half_span
            self._cam_center_x_m = 0.10 * target_cx + 0.90 * self._cam_center_x_m

        self._cam_center_x_m = float(
            np.clip(self._cam_center_x_m, half_span, self.pitch_length_m - half_span)
        )

    def pixels_per_meter_at(
        self,
        foot_y: float,
        frame_height: int,
        bbox_height_px: Optional[float] = None,
    ) -> float:
        """Return estimated horizontal pixels-per-meter at vertical image coordinate foot_y."""
        if self._slope is not None and self._intercept is not None:
            est_h = self._slope * float(foot_y) + self._intercept
        elif self._default_ppm is not None:
            est_h = self._default_ppm * self.avg_player_height_m
        elif bbox_height_px is not None and bbox_height_px > 6.0:
            est_h = float(bbox_height_px)
        else:
            est_h = max(14.0, frame_height * 0.085)

        min_h = max(8.0, frame_height * 0.03)
        max_h = max(30.0, frame_height * 0.40)
        est_h = float(np.clip(est_h, min_h, max_h))
        return est_h / self.avg_player_height_m

    def pixel_displacement_to_meters(
        self,
        dx_px: float,
        dy_px: float,
        foot_y: float,
        frame_height: int,
        bbox_height_px: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Convert camera-compensated ground pixel displacement to real-world (dx_m, dy_m)."""
        ppm_x = self.pixels_per_meter_at(foot_y, frame_height, bbox_height_px)
        dx_m = float(dx_px) / max(ppm_x, 1.0)
        dy_m = (float(dy_px) * self.vertical_foreshortening) / max(ppm_x, 1.0)
        return (dx_m, dy_m)

    def image_to_pitch(
        self,
        point_px: Tuple[float, float],
        frame_shape: Tuple[int, int],
    ) -> Tuple[float, float]:
        """Project an image ground-contact point cleanly into 2D pitch coordinates (meters)."""
        fh, fw = float(frame_shape[0]), float(frame_shape[1])
        top_y = self._turf_top_norm * fh
        bot_y = self._turf_bottom_norm * fh
        span_y = max(1.0, bot_y - top_y)

        # Vertical depth [0 = far touchline, 1 = near touchline]
        ny = float(np.clip((point_px[1] - top_y) / span_y, 0.03, 0.97))
        y_m = ny * self.pitch_width_m

        # Perspective-corrected horizontal position inside the visible camera window
        nx_centered = (point_px[0] / max(fw, 1.0)) - 0.5
        # Farther players cover slightly more horizontal ground per pixel
        persp_scale = 1.0 + 0.22 * (1.0 - ny)
        x_m = self._cam_center_x_m + nx_centered * self._visible_span_x_m * persp_scale
        x_m = float(np.clip(x_m, 2.0, self.pitch_length_m - 2.0))
        return (x_m, y_m)
