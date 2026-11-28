"""Streamlined, real-time football analytics processing pipeline (zero manual calibration)."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional
import numpy as np
import yaml

from core.ball_tracker import BallTracker
from core.camera_motion import CameraMotionEstimator
from core.data_models import CameraMotion, FrameResult, ObjectCategory
from core.detector import FootballDetector, ModelInfo
from core.heatmap_generator import HeatmapGenerator
from core.pitch_mapper import AutomaticPitchMapper
from core.possession_analyzer import BallPossessionAnalyzer
from core.speed_distance import SpeedDistanceEstimator
from core.team_classifier import TeamClassifier
from core.tracker import MultiObjectTracker
from utils.exporters import AnalyticsExporter
from utils.logger import get_logger
from visualization.annotations import AnnotationRenderer
from visualization.pitch_renderer import PitchRenderer
from visualization.tactical_map import TacticalMapRenderer

logger = get_logger("pipeline")


def load_settings(config_path: str = "configs/settings.yaml") -> Dict[str, Any]:
    """Load YAML application configuration with safe defaults."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class FootballAnalyticsPipeline:
    """Coordinates detection, tracking, camera compensation, team ID, speed, possession, and rendering."""

    def __init__(self, config_path: str = "configs/settings.yaml") -> None:
        self.config_path = config_path
        self.config: Dict[str, Any] = load_settings(config_path)
        self._lock = threading.RLock()

        model_cfg = self.config.get("model", {})
        tracker_cfg = self.config.get("tracker", {})
        team_cfg = self.config.get("team_classifier", {})
        cam_cfg = self.config.get("camera_motion", {})
        pitch_cfg = self.config.get("pitch", {})
        ball_cfg = self.config.get("ball_tracker", {})
        poss_cfg = self.config.get("possession", {})
        spd_cfg = self.config.get("speed_distance", {})
        vis_cfg = self.config.get("visualization", {})
        app_cfg = self.config.get("app", {})

        # Prefer primary ONNX model (models/best.onnx)
        weights_path = model_cfg.get("weights_path", "models/best.onnx")
        if not os.path.exists(weights_path):
            fallback = model_cfg.get("fallback_weights_path", "models/best.pt")
            if os.path.exists(fallback):
                weights_path = fallback

        raw_map = model_cfg.get(
            "class_mapping", {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
        )
        class_mapping = {int(k): str(v) for k, v in raw_map.items()}

        self.detector = FootballDetector(
            weights_path=weights_path if os.path.exists(weights_path) else "",
            backend=model_cfg.get("backend", "auto"),
            device=model_cfg.get("device", "auto"),
            fp16=bool(model_cfg.get("fp16", True)),
            imgsz=int(model_cfg.get("imgsz", 640)),
            conf_threshold=float(model_cfg.get("conf_threshold", 0.25)),
            ball_conf_threshold=float(model_cfg.get("ball_conf_threshold", 0.06)),
            iou_threshold=float(model_cfg.get("iou_threshold", 0.45)),
            max_detections=int(model_cfg.get("max_detections", 100)),
            fallback_class_mapping=class_mapping,
        )

        self.tracker = MultiObjectTracker(
            algorithm=tracker_cfg.get("algorithm", "bytetrack"),
            track_high_thresh=float(tracker_cfg.get("track_high_thresh", 0.45)),
            track_low_thresh=float(tracker_cfg.get("track_low_thresh", 0.10)),
            new_track_thresh=float(tracker_cfg.get("new_track_thresh", 0.50)),
            match_thresh=float(tracker_cfg.get("match_thresh", 0.80)),
            track_buffer=int(tracker_cfg.get("track_buffer", 30)),
            max_history_length=int(tracker_cfg.get("max_history_length", 60)),
            reid_enabled=bool(tracker_cfg.get("reid_enabled", False)),
            appearance_weight=float(tracker_cfg.get("appearance_weight", 0.25)),
        )

        self.team_classifier = TeamClassifier(
            color_space=team_cfg.get("color_space", "LAB"),
            min_players_to_fit=int(team_cfg.get("min_players_to_fit", 4)),
            history_votes=int(team_cfg.get("history_votes", 15)),
            min_confidence=float(team_cfg.get("min_confidence", 0.55)),
            grass_hue_min=int(team_cfg.get("grass_hue_min", 30)),
            grass_hue_max=int(team_cfg.get("grass_hue_max", 90)),
            grass_sat_min=int(team_cfg.get("grass_sat_min", 35)),
            grass_val_min=int(team_cfg.get("grass_val_min", 30)),
            upper_body_top_ratio=float(team_cfg.get("upper_body_top_ratio", 0.12)),
            upper_body_bottom_ratio=float(team_cfg.get("upper_body_bottom_ratio", 0.55)),
            upper_body_side_margin=float(team_cfg.get("upper_body_side_margin", 0.20)),
        )

        self.camera_motion = CameraMotionEstimator(
            enabled=bool(cam_cfg.get("enabled", True)),
            max_corners=int(cam_cfg.get("max_corners", 220)),
            quality_level=float(cam_cfg.get("quality_level", 0.01)),
            min_distance=int(cam_cfg.get("min_distance", 12)),
            block_size=int(cam_cfg.get("block_size", 7)),
            lk_win_size=int(cam_cfg.get("lk_win_size", 21)),
            lk_max_level=int(cam_cfg.get("lk_max_level", 3)),
            ransac_reproj_threshold=float(cam_cfg.get("ransac_reproj_threshold", 3.0)),
            min_inliers=int(cam_cfg.get("min_inliers", 12)),
            transform_type=cam_cfg.get("transform_type", "affine"),
            scene_cut_hist_threshold=float(cam_cfg.get("scene_cut_hist_threshold", 0.45)),
            scene_cut_inlier_ratio=float(cam_cfg.get("scene_cut_inlier_ratio", 0.20)),
            mask_dilation_px=int(cam_cfg.get("mask_dilation_px", 12)),
        )

        pitch_len = float(pitch_cfg.get("length_m", 105.0))
        pitch_wid = float(pitch_cfg.get("width_m", 68.0))
        self.pitch_mapper = AutomaticPitchMapper(
            pitch_length_m=pitch_len,
            pitch_width_m=pitch_wid,
            avg_player_height_m=float(pitch_cfg.get("avg_player_height_m", 1.78)),
            vertical_foreshortening=float(pitch_cfg.get("vertical_foreshortening", 2.0)),
        )

        self.ball_tracker = BallTracker(
            max_prediction_frames=int(ball_cfg.get("max_prediction_frames", 15)),
            max_jump_px_per_frame=float(ball_cfg.get("max_jump_px_per_frame", 220.0)),
            process_noise=float(ball_cfg.get("process_noise", 1e-2)),
            measurement_noise=float(ball_cfg.get("measurement_noise", 1e-1)),
            min_confidence=float(ball_cfg.get("min_confidence", 0.06)),
            trail_length=int(vis_cfg.get("trail_length", 25)),
        )

        self.possession = BallPossessionAnalyzer(
            max_distance_px=float(poss_cfg.get("max_distance_px", 55.0)),
            min_possession_frames=int(poss_cfg.get("min_possession_frames", 4)),
            hysteresis_frames=int(poss_cfg.get("hysteresis_frames", 5)),
            release_frames=int(poss_cfg.get("release_frames", 6)),
            min_ball_confidence=float(poss_cfg.get("min_ball_confidence", 0.06)),
        )

        self.speed_distance = SpeedDistanceEstimator(
            window_frames=int(spd_cfg.get("window_frames", 5)),
            ema_alpha=float(spd_cfg.get("ema_alpha", 0.30)),
            max_plausible_speed_kmh=float(spd_cfg.get("max_plausible_speed_kmh", 36.0)),
            stationary_deadband_kmh=float(spd_cfg.get("stationary_deadband_kmh", 1.0)),
            max_gap_seconds=float(spd_cfg.get("max_gap_seconds", 0.60)),
            sprint_threshold_kmh=float(spd_cfg.get("sprint_threshold_kmh", 24.0)),
            trail_length=int(vis_cfg.get("trail_length", 30)),
        )

        self.heatmap_generator = HeatmapGenerator(
            pitch_length_m=pitch_len,
            pitch_width_m=pitch_wid,
            grid_x=105,
            grid_y=68,
            blur_sigma=2.5,
        )

        self.pitch_renderer = PitchRenderer(
            width_px=int(vis_cfg.get("tactical_map_width", 840)),
            height_px=int(vis_cfg.get("tactical_map_height", 560)),
            pitch_length_m=pitch_len,
            pitch_width_m=pitch_wid,
        )

        self.tactical_map_renderer = TacticalMapRenderer(
            pitch_renderer=self.pitch_renderer,
            show_trails=bool(vis_cfg.get("show_trails", True)),
            show_heatmaps=bool(vis_cfg.get("show_heatmaps", False)),
        )

        team_colors = {
            "team_a": tuple(team_cfg.get("team_a_color_bgr", [235, 130, 50])),
            "team_b": tuple(team_cfg.get("team_b_color_bgr", [65, 65, 235])),
            "referee": tuple(team_cfg.get("referee_color_bgr", [40, 215, 245])),
            "gk_a": tuple(team_cfg.get("goalkeeper_a_color_bgr", [245, 200, 60])),
            "gk_b": tuple(team_cfg.get("goalkeeper_b_color_bgr", [180, 90, 245])),
            "unknown": tuple(team_cfg.get("unknown_color_bgr", [180, 180, 180])),
        }
        self.annotation_renderer = AnnotationRenderer(
            show_bboxes=bool(vis_cfg.get("show_bboxes", False)),
            show_ellipses=bool(vis_cfg.get("show_ellipses", True)),
            show_ids=bool(vis_cfg.get("show_ids", True)),
            show_speed_distance=bool(vis_cfg.get("show_speed_distance", True)),
            show_trails=bool(vis_cfg.get("show_trails", True)),
            show_fps=bool(vis_cfg.get("show_fps", True)),
            team_colors=team_colors,
        )

        self.exporter = AnalyticsExporter(output_dir=app_cfg.get("output_dir", "outputs"))

        self.record_analytics: bool = True
        self._last_camera_motion = CameraMotion()
        self._ema_inf_fps: float = 0.0
        self._ema_e2e_fps: float = 0.0

    def reset_session(self) -> None:
        """Reset per-match state while keeping the loaded ONNX/YOLO model in memory."""
        with self._lock:
            self.tracker.reset()
            self.team_classifier.reset()
            self.camera_motion.reset()
            self.pitch_mapper.reset()
            self.ball_tracker.reset()
            self.possession.reset()
            self.speed_distance.reset()
            self.heatmap_generator.reset()
            self.exporter.reset()
            self._last_camera_motion = CameraMotion()
            self._ema_inf_fps = 0.0
            self._ema_e2e_fps = 0.0

    def load_model(self, weights_path: str) -> ModelInfo:
        with self._lock:
            return self.detector.load_model(weights_path)

    def set_tracker_algorithm(self, algorithm: str, reid_enabled: Optional[bool] = None) -> None:
        with self._lock:
            self.tracker.set_algorithm(algorithm, reid_enabled=reid_enabled)

    def set_visualization_flags(
        self,
        show_bboxes: Optional[bool] = None,
        show_speed_distance: Optional[bool] = None,
        show_trails: Optional[bool] = None,
        show_heatmaps: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if show_bboxes is not None:
                self.annotation_renderer.show_bboxes = bool(show_bboxes)
            if show_speed_distance is not None:
                self.annotation_renderer.show_speed_distance = bool(show_speed_distance)
            if show_trails is not None:
                self.annotation_renderer.show_trails = bool(show_trails)
                self.tactical_map_renderer.show_trails = bool(show_trails)
            if show_heatmaps is not None:
                self.tactical_map_renderer.show_heatmaps = bool(show_heatmaps)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
    ) -> FrameResult:
        """Execute the streamlined, zero-calibration analytics pipeline on a single frame."""
        t_start = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]

        with self._lock:
            # 1. YOLO object detection + on-pitch turf filtering (excludes coaches/crowd/cameramen)
            t_inf_start = time.perf_counter()
            raw_detections = self.detector.detect(frame_bgr)
            inf_dt = max(1e-6, time.perf_counter() - t_inf_start)
            inst_inf_fps = 1.0 / inf_dt
            self._ema_inf_fps = (
                inst_inf_fps
                if self._ema_inf_fps <= 0.0
                else 0.2 * inst_inf_fps + 0.8 * self._ema_inf_fps
            )

            self.pitch_mapper.update_turf_mask(frame_bgr)
            detections = self.pitch_mapper.filter_on_pitch_detections(raw_detections, (fh, fw))

            # 2. Persistent multi-object tracking (ByteTrack / BoT-SORT)
            tracks = self.tracker.update(
                detections,
                frame_bgr=frame_bgr,
                camera_homography=(
                    self._last_camera_motion.homography
                    if self._last_camera_motion.valid
                    else None
                ),
            )

            # 3. Camera motion estimation (masking ALL detected moving people/ball)
            cam = self.camera_motion.estimate(frame_bgr, detections=raw_detections)
            self._last_camera_motion = cam

            # 4. Automatic perspective scale & camera-window 2D pitch mapping
            self.pitch_mapper.update(frame_bgr, tracks, camera_motion=cam)
            for trk in tracks:
                trk.pitch_position = self.pitch_mapper.image_to_pitch(
                    trk.ground_point, (fh, fw)
                )

            # 5. Jersey-color team classification (upper-chest shirt only)
            self.team_classifier.classify_tracks(frame_bgr, tracks)
            dyn_colors = self.team_classifier.get_team_display_colors()

            # 6. Ball tracking (with throttled zoomed ROI recovery if full-frame missed ball)
            has_ball_det = any(d.category == ObjectCategory.BALL for d in detections)
            ball_input_dets = detections
            if not has_ball_det and not cam.scene_cut:
                roi_center = self.ball_tracker.roi_recovery_center
                if roi_center is not None:
                    roi_balls = self.detector.detect_ball_in_roi(frame_bgr, roi_center)
                    if roi_balls:
                        ball_input_dets = detections + roi_balls

            ball_state = self.ball_tracker.update(
                ball_input_dets,
                pitch_mapper=self.pitch_mapper,
                frame_shape=(fh, fw),
                camera_dx=cam.dx if cam.valid else 0.0,
                camera_dy=cam.dy if cam.valid else 0.0,
                scene_cut=cam.scene_cut,
            )

            # 7. Estimated ball possession (strictly observed ball + confident teams)
            poss_state = self.possession.update(
                ball_state, tracks, timestamp_sec=timestamp_sec
            )

            # 8. Automatic camera-compensated player speed & distance on EVERY frame
            player_stats = self.speed_distance.update(
                tracks=tracks,
                timestamp_sec=timestamp_sec,
                frame_height=fh,
                pitch_mapper=self.pitch_mapper,
                camera_motion=cam,
            )

            # 9. Team pitch density heatmaps
            self.heatmap_generator.update(tracks)

            # 10. End-to-end FPS
            e2e_dt = max(1e-6, time.perf_counter() - t_start)
            inst_e2e_fps = 1.0 / e2e_dt
            self._ema_e2e_fps = (
                inst_e2e_fps
                if self._ema_e2e_fps <= 0.0
                else 0.2 * inst_e2e_fps + 0.8 * self._ema_e2e_fps
            )

            # 11. Render broadcast-style video annotations & 2D tactical map
            annotated = self.annotation_renderer.render(
                frame_bgr=frame_bgr,
                tracks=tracks,
                ball=ball_state,
                inference_fps=self._ema_inf_fps,
                end_to_end_fps=self._ema_e2e_fps,
                dynamic_team_colors=dyn_colors,
            )
            tactical_map = self.tactical_map_renderer.render(
                tracks=tracks,
                ball=ball_state,
                heatmap_generator=self.heatmap_generator,
                dynamic_team_colors=dyn_colors,
            )

            max_spd = max((s.max_speed_kmh for s in player_stats.values()), default=0.0)
            player_cnt = sum(
                1
                for t in tracks
                if t.category in (ObjectCategory.PLAYER, ObjectCategory.GOALKEEPER)
            )

            result = FrameResult(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                original_frame=frame_bgr,
                annotated_frame=annotated,
                tactical_map_frame=tactical_map,
                tracks=tracks,
                ball=ball_state,
                camera_motion=cam,
                possession=poss_state,
                player_stats=player_stats,
                inference_fps=self._ema_inf_fps,
                end_to_end_fps=self._ema_e2e_fps,
                max_player_speed_kmh=max_spd,
                tracked_player_count=player_cnt,
            )

            if self.record_analytics:
                self.exporter.record_frame(result)

            return result
