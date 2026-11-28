"""Camera motion estimation using Shi-Tomasi features, Lucas-Kanade optical flow, and RANSAC."""

from __future__ import annotations

from typing import List, Optional, Tuple
import math
import cv2
import numpy as np

from core.data_models import CameraMotion, Detection
from utils.logger import get_logger

logger = get_logger("camera_motion")


class CameraMotionEstimator:
    """Estimates inter-frame camera pan/tilt/zoom and detects broadcast camera cuts."""

    def __init__(
        self,
        enabled: bool = True,
        max_corners: int = 250,
        quality_level: float = 0.01,
        min_distance: int = 12,
        block_size: int = 7,
        lk_win_size: int = 21,
        lk_max_level: int = 3,
        ransac_reproj_threshold: float = 3.0,
        min_inliers: int = 12,
        transform_type: str = "affine",
        scene_cut_hist_threshold: float = 0.45,
        scene_cut_inlier_ratio: float = 0.20,
        mask_dilation_px: int = 12,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.block_size = int(block_size)
        self.lk_params = dict(
            winSize=(int(lk_win_size), int(lk_win_size)),
            maxLevel=int(lk_max_level),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.ransac_reproj_threshold = float(ransac_reproj_threshold)
        self.min_inliers = int(min_inliers)
        self.transform_type = transform_type.lower()
        self.scene_cut_hist_threshold = float(scene_cut_hist_threshold)
        self.scene_cut_inlier_ratio = float(scene_cut_inlier_ratio)
        self.mask_dilation_px = int(mask_dilation_px)

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset cached previous frame state (e.g., on seek, stop, or camera cut)."""
        self._prev_gray = None
        self._prev_hist = None

    @staticmethod
    def _compute_hsv_hist(frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist

    def _build_background_mask(
        self,
        shape_hw: Tuple[int, int],
        exclude_bboxes: List[Tuple[float, float, float, float]],
    ) -> np.ndarray:
        """Mask out moving players, referees, goalkeepers, and ball so only background is tracked."""
        h, w = shape_hw
        mask = np.full((h, w), 255, dtype=np.uint8)
        pad = self.mask_dilation_px
        for x1, y1, x2, y2 in exclude_bboxes:
            ix1 = max(0, int(x1) - pad)
            iy1 = max(0, int(y1) - pad)
            ix2 = min(w, int(x2) + pad)
            iy2 = min(h, int(y2) + pad)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def estimate(
        self,
        frame_bgr: np.ndarray,
        detections: Optional[List[Detection]] = None,
        exclude_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> CameraMotion:
        """Estimate camera motion between previous frame and current frame."""
        if not self.enabled:
            return CameraMotion(valid=False)

        # 1. Downscale large frames to <=480px wide for fast optical flow across 360p/720p/1080p/4K
        h, w = frame_bgr.shape[:2]
        flow_scale = min(1.0, 480.0 / float(w)) if w > 480 else 1.0
        if flow_scale < 1.0:
            small_bgr = cv2.resize(
                frame_bgr, (int(round(w * flow_scale)), int(round(h * flow_scale))), interpolation=cv2.INTER_AREA
            )
            curr_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        curr_hist = self._compute_hsv_hist(frame_bgr)

        if self._prev_gray is None or self._prev_gray.shape != curr_gray.shape:
            self._prev_gray = curr_gray
            self._prev_hist = curr_hist
            return CameraMotion(valid=False)

        # 2. Histogram-based broadcast camera cut check
        hist_corr = 1.0
        if self._prev_hist is not None:
            hist_corr = float(
                cv2.compareHist(self._prev_hist, curr_hist, cv2.HISTCMP_CORREL)
            )
        if hist_corr < self.scene_cut_hist_threshold:
            logger.info("Broadcast camera cut detected (hist_corr=%.3f)", hist_corr)
            self._prev_gray = curr_gray
            self._prev_hist = curr_hist
            return CameraMotion(scene_cut=True, valid=False)

        # 3. Build foreground exclusion mask (scaled to flow resolution)
        boxes: List[Tuple[float, float, float, float]] = []
        if detections:
            boxes.extend(
                (b[0] * flow_scale, b[1] * flow_scale, b[2] * flow_scale, b[3] * flow_scale)
                for b in (d.bbox for d in detections)
            )
        if exclude_bboxes:
            boxes.extend(
                (b[0] * flow_scale, b[1] * flow_scale, b[2] * flow_scale, b[3] * flow_scale)
                for b in exclude_bboxes
            )
        bg_mask = self._build_background_mask(curr_gray.shape, boxes)

        # 3. Shi-Tomasi corners on previous frame background
        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=bg_mask,
            blockSize=self.block_size,
        )
        if prev_pts is None or len(prev_pts) < self.min_inliers:
            self._prev_gray = curr_gray
            self._prev_hist = curr_hist
            return CameraMotion(valid=False)

        # 4. Lucas-Kanade sparse optical flow
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, prev_pts, None, **self.lk_params
        )
        if curr_pts is None or status is None:
            self._prev_gray = curr_gray
            self._prev_hist = curr_hist
            return CameraMotion(valid=False)

        good_mask = status.flatten() == 1
        inv_scale = 1.0 / flow_scale
        good_prev = prev_pts[good_mask].reshape(-1, 2) * inv_scale
        good_curr = curr_pts[good_mask].reshape(-1, 2) * inv_scale

        if len(good_prev) < self.min_inliers:
            self._prev_gray = curr_gray
            self._prev_hist = curr_hist
            return CameraMotion(valid=False)

        # 5. RANSAC robust transform estimation (scale threshold cleanly for 720p/1080p/4K)
        H_mat: Optional[np.ndarray] = None
        inliers = 0
        dx, dy, scale, rot_deg = 0.0, 0.0, 1.0, 0.0
        reproj_thresh = self.ransac_reproj_threshold * max(1.0, float(w) / 640.0)

        if self.transform_type == "homography" and len(good_prev) >= 8:
            H_est, inlier_mask = cv2.findHomography(
                good_prev,
                good_curr,
                cv2.RANSAC,
                reproj_thresh,
            )
            if H_est is not None and inlier_mask is not None:
                inliers = int(inlier_mask.sum())
                H_mat = H_est.astype(np.float64)
                dx = float(H_mat[0, 2])
                dy = float(H_mat[1, 2])
                scale = float(math.hypot(H_mat[0, 0], H_mat[1, 0]))
                rot_deg = float(math.degrees(math.atan2(H_mat[1, 0], H_mat[0, 0])))
        else:
            M_est, inlier_mask = cv2.estimateAffinePartial2D(
                good_prev,
                good_curr,
                method=cv2.RANSAC,
                ransacReprojThreshold=reproj_thresh,
            )
            if M_est is not None and inlier_mask is not None:
                inliers = int(inlier_mask.sum())
                H_mat = np.eye(3, dtype=np.float64)
                H_mat[:2, :] = M_est
                dx = float(M_est[0, 2])
                dy = float(M_est[1, 2])
                scale = float(math.hypot(M_est[0, 0], M_est[1, 0]))
                rot_deg = float(math.degrees(math.atan2(M_est[1, 0], M_est[0, 0])))

        inlier_ratio = float(inliers) / float(max(1, len(good_prev)))
        self._prev_gray = curr_gray
        self._prev_hist = curr_hist

        if H_mat is None or inliers < self.min_inliers:
            return CameraMotion(
                inlier_count=inliers,
                inlier_ratio=inlier_ratio,
                scene_cut=inlier_ratio < self.scene_cut_inlier_ratio,
                valid=False,
            )

        if inlier_ratio < self.scene_cut_inlier_ratio:
            logger.info("Broadcast camera cut detected via low RANSAC inlier ratio (%.2f)", inlier_ratio)
            return CameraMotion(
                inlier_count=inliers,
                inlier_ratio=inlier_ratio,
                scene_cut=True,
                valid=False,
            )

        return CameraMotion(
            dx=dx,
            dy=dy,
            scale=scale,
            rotation_deg=rot_deg,
            homography=H_mat,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            scene_cut=False,
            valid=True,
        )
