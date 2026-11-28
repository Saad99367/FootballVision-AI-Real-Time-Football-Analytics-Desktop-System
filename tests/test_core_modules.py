"""Unit tests for core FootballVision AI modules (zero manual calibration)."""

from __future__ import annotations

import math
import cv2
import numpy as np

from core.ball_tracker import BallTracker
from core.camera_motion import CameraMotionEstimator
from core.data_models import (
    BallState,
    CameraMotion,
    Detection,
    ObjectCategory,
    PositionStatus,
    TeamLabel,
    TrackedObject,
)
from core.detector import map_class_name_to_category, parse_class_names_metadata
from core.pitch_mapper import AutomaticPitchMapper
from core.possession_analyzer import BallPossessionAnalyzer
from core.speed_distance import SpeedDistanceEstimator
from core.team_classifier import TeamClassifier
from core.tracker import MultiObjectTracker
from utils.geometry import bbox_bottom_center, bbox_center, clip_bbox, compute_iou, nms_boxes


def test_class_name_mapping_dynamic() -> None:
    assert map_class_name_to_category("player") == ObjectCategory.PLAYER
    assert map_class_name_to_category("Footballer") == ObjectCategory.PLAYER
    assert map_class_name_to_category("goalkeeper") == ObjectCategory.GOALKEEPER
    assert map_class_name_to_category("GK") == ObjectCategory.GOALKEEPER
    assert map_class_name_to_category("Referee") == ObjectCategory.REFEREE
    assert map_class_name_to_category("ball") == ObjectCategory.BALL
    assert map_class_name_to_category("corner_flag") == ObjectCategory.UNKNOWN

    parsed = parse_class_names_metadata("{0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}")
    assert parsed == {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}

    fallback = parse_class_names_metadata(None, {7: "player", 9: "ball"})
    assert fallback == {7: "player", 9: "ball"}


def test_bbox_geometry_and_nms() -> None:
    box = (10.0, 20.0, 50.0, 100.0)
    assert bbox_center(box) == (30.0, 60.0)
    assert bbox_bottom_center(box) == (30.0, 100.0)
    assert clip_bbox((-5.0, -2.0, 700.0, 400.0), 640, 360) == (0.0, 0.0, 639.0, 359.0)
    assert math.isclose(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
    assert math.isclose(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    boxes = np.array([[10, 10, 50, 50], [12, 12, 51, 51], [200, 200, 240, 240]], dtype=np.float32)
    scores = np.array([0.9, 0.7, 0.8], dtype=np.float32)
    keep = nms_boxes(boxes, scores, iou_threshold=0.45)
    assert set(keep.tolist()) == {0, 2}


def test_automatic_pitch_mapper_perspective_and_bounds() -> None:
    # Green pitch frame with nearer players taller than farther players
    frame = np.full((360, 640, 3), (40, 140, 45), dtype=np.uint8)
    tracks = []
    for idx, (y_foot, h_px) in enumerate(
        [(100, 24), (140, 30), (190, 36), (240, 42), (290, 48), (320, 52)]
    ):
        x = 100 + idx * 80
        tracks.append(
            TrackedObject(
                track_id=idx + 1,
                bbox=(x - 8, y_foot - h_px, x + 8, y_foot),
                confidence=0.9,
                class_id=2,
                class_name="player",
                category=ObjectCategory.PLAYER,
                ground_point=(float(x), float(y_foot)),
            )
        )

    mapper = AutomaticPitchMapper()
    mapper.update(frame, tracks)

    ppm_far = mapper.pixels_per_meter_at(100.0, 360)
    ppm_near = mapper.pixels_per_meter_at(320.0, 360)
    assert ppm_near > ppm_far

    p_m = mapper.image_to_pitch((320.0, 180.0), (360, 640))
    assert 0.0 <= p_m[0] <= 105.0
    assert 0.0 <= p_m[1] <= 68.0

    # Verify off-pitch coach/spectator filtering when top stands are grey and bottom is green pitch
    split_frame = np.full((360, 640, 3), (70, 70, 75), dtype=np.uint8)
    split_frame[100:310, :] = (40, 145, 45)  # green pitch band only
    mapper.reset()
    mapper.update_turf_mask(split_frame, force=True)
    on_pitch_det = Detection((300, 180, 320, 240), 0.9, 2, "player", ObjectCategory.PLAYER)
    crowd_det = Detection((300, 10, 320, 50), 0.9, 2, "player", ObjectCategory.PLAYER)
    coach_det = Detection((300, 315, 320, 355), 0.9, 3, "referee", ObjectCategory.REFEREE)
    kept = mapper.filter_on_pitch_detections([on_pitch_det, crowd_det, coach_det], (360, 640))
    assert len(kept) == 1 and kept[0] is on_pitch_det


def test_per_frame_speed_ground_truth_and_camera_pan_immunity() -> None:
    """Validate synthetic running speed (18 km/h) AND zero false speed under pure camera panning."""
    frame = np.full((360, 640, 3), (40, 140, 45), dtype=np.uint8)
    mapper = AutomaticPitchMapper(avg_player_height_m=1.78)
    # Fixed player height 35.6 px => exact 20.0 px/m
    bbox_h = 35.6
    ppm = bbox_h / 1.78  # 20.0 px/m

    est = SpeedDistanceEstimator(
        window_frames=4,
        ema_alpha=1.0,  # disable EMA lag for exact ground-truth verification
        max_plausible_speed_kmh=36.0,
        stationary_deadband_kmh=0.5,
    )

    # 1. Player #1 runs horizontally at 5.0 m/s (= 18.0 km/h) = 100 px/s (= 10 px per 0.1s frame)
    #    Player #2 stands still on the pitch while camera pans +15 px/frame to the right!
    H_pan = np.array([[1.0, 0.0, 15.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pan = CameraMotion(dx=15.0, dy=0.0, homography=H_pan, valid=True)

    p1_x = 100.0
    p2_x = 200.0
    stats = {}
    for i in range(15):
        ts = i * 0.1
        if i > 0:
            # Both shift +15 px from camera pan; Player #1 also moves +10 px (0.5 m) on turf
            p1_x += 15.0 + 0.5 * ppm
            p2_x += 15.0

        t1 = TrackedObject(
            1, (p1_x - 8, 200 - bbox_h, p1_x + 8, 200), 0.9, 2, "player",
            ObjectCategory.PLAYER, (p1_x, 200.0), pitch_position=(50.0, 34.0), team=TeamLabel.TEAM_A,
        )
        t2 = TrackedObject(
            2, (p2_x - 8, 200 - bbox_h, p2_x + 8, 200), 0.9, 2, "player",
            ObjectCategory.PLAYER, (p2_x, 200.0), pitch_position=(60.0, 34.0), team=TeamLabel.TEAM_B,
        )
        mapper.update(frame, [t1, t2])
        stats = est.update(
            [t1, t2],
            timestamp_sec=ts,
            frame_height=360,
            pitch_mapper=mapper,
            camera_motion=cam_pan if i > 0 else CameraMotion(),
        )

    assert math.isclose(stats[1].current_speed_kmh, 18.0, abs_tol=0.6)
    assert stats[1].total_distance_m > 6.0
    # Stationary Player #2 must read 0.0 km/h despite 15 px/frame camera panning!
    assert math.isclose(stats[2].current_speed_kmh, 0.0, abs_tol=0.1)
    assert math.isclose(stats[2].total_distance_m, 0.0, abs_tol=0.05)

    # 2. Scene cut resets displacement buffer cleanly (no spike across jump)
    prev_dist = stats[1].total_distance_m
    t1_cut = TrackedObject(
        1, (500, 160, 516, 200), 0.9, 2, "player",
        ObjectCategory.PLAYER, (508.0, 200.0), team=TeamLabel.TEAM_A,
    )
    stats = est.update(
        [t1_cut],
        timestamp_sec=1.5,
        frame_height=360,
        pitch_mapper=mapper,
        camera_motion=CameraMotion(scene_cut=True, valid=False),
    )
    assert math.isclose(stats[1].total_distance_m, prev_dist, abs_tol=1e-6)


def test_team_classification_and_overrides() -> None:
    frame = np.full((360, 640, 3), (40, 145, 45), dtype=np.uint8)
    tracks = []
    for idx in range(3):
        x1 = 40 + idx * 70
        cv2.rectangle(frame, (x1, 100), (x1 + 36, 200), (230, 50, 30), -1)
        tracks.append(
            TrackedObject(idx + 1, (x1, 100, x1 + 36, 200), 0.9, 2, "player", ObjectCategory.PLAYER, (x1 + 18, 200))
        )
    for idx in range(3):
        x1 = 300 + idx * 70
        cv2.rectangle(frame, (x1, 100), (x1 + 36, 200), (30, 40, 235), -1)
        tracks.append(
            TrackedObject(idx + 10, (x1, 100, x1 + 36, 200), 0.9, 2, "player", ObjectCategory.PLAYER, (x1 + 18, 200))
        )
    cv2.rectangle(frame, (540, 100), (576, 200), (30, 230, 240), -1)
    tracks.append(
        TrackedObject(99, (540, 100, 576, 200), 0.9, 3, "referee", ObjectCategory.REFEREE, (558, 200))
    )

    clf = TeamClassifier(min_players_to_fit=4, history_votes=3, min_confidence=0.55)
    clf.classify_tracks(frame, tracks)

    blue_teams = {tracks[i].team for i in range(3)}
    red_teams = {tracks[i].team for i in range(3, 6)}
    assert len(blue_teams) == 1 and len(red_teams) == 1 and blue_teams != red_teams
    assert tracks[6].team == TeamLabel.REFEREE


def test_ball_tracker_prediction_expiry_and_interpolation() -> None:
    bt = BallTracker(max_prediction_frames=3, min_confidence=0.06)
    det = Detection(bbox=(100, 100, 112, 112), confidence=0.8, class_id=0, class_name="ball", category=ObjectCategory.BALL)
    s0 = bt.update([det])
    assert s0.is_valid and s0.status == PositionStatus.OBSERVED

    for _ in range(3):
        sp = bt.update([])
        assert sp.is_valid and sp.status == PositionStatus.PREDICTED

    assert not bt.update([]).is_valid

    raw = [(0.0, 0.0), None, None, (30.0, 15.0)]
    interp = BallTracker.interpolate_short_gaps(raw, max_gap=4)
    assert interp[1][1] == PositionStatus.INTERPOLATED
    assert math.isclose(interp[1][0][0], 10.0, abs_tol=1e-5)


def test_ball_possession_thresholds_and_hysteresis() -> None:
    pa = BallPossessionAnalyzer(
        max_distance_px=55.0,
        min_possession_frames=2,
        hysteresis_frames=2,
        release_frames=2,
    )
    p1 = TrackedObject(1, (90, 160, 110, 200), 0.9, 2, "player", ObjectCategory.PLAYER, (100.0, 200.0), team=TeamLabel.TEAM_A, team_confidence=0.9)
    p2 = TrackedObject(2, (390, 160, 410, 200), 0.9, 2, "player", ObjectCategory.PLAYER, (400.0, 200.0), team=TeamLabel.TEAM_B, team_confidence=0.9)

    far_ball = BallState(image_position=(250.0, 50.0), confidence=0.8, is_valid=True, frames_since_observed=0)
    assert pa.update(far_ball, [p1, p2], timestamp_sec=0.1).current_player_id is None

    near_p1 = BallState(image_position=(105.0, 198.0), confidence=0.8, is_valid=True, frames_since_observed=0)
    pa.update(near_p1, [p1, p2], timestamp_sec=0.2)
    st = pa.update(near_p1, [p1, p2], timestamp_sec=0.3)
    assert st.current_player_id == 1 and st.current_team == TeamLabel.TEAM_A and p1.has_possession

    near_p2 = BallState(image_position=(404.0, 196.0), confidence=0.8, is_valid=True, frames_since_observed=0)
    pa.update(near_p2, [p1, p2], timestamp_sec=0.4)
    st = pa.update(near_p2, [p1, p2], timestamp_sec=0.5)
    assert st.current_player_id == 2 and st.current_team == TeamLabel.TEAM_B and st.possession_changes == 1


def test_tracker_persistence_and_stale_cleanup() -> None:
    tracker = MultiObjectTracker(algorithm="bytetrack", track_buffer=3, new_track_thresh=0.4)
    d1 = Detection((100, 100, 140, 180), 0.9, 2, "player", ObjectCategory.PLAYER)
    t0 = tracker.update([d1])
    assert len(t0) == 1
    tid = t0[0].track_id

    d2 = Detection((104, 101, 144, 181), 0.88, 2, "player", ObjectCategory.PLAYER)
    t1 = tracker.update([d2])
    assert len(t1) == 1 and t1[0].track_id == tid
    assert len(tracker.get_track_history(tid)) == 2

    for _ in range(5):
        assert len(tracker.update([])) == 0


def test_camera_motion_and_scene_cut() -> None:
    est = CameraMotionEstimator(min_inliers=10)
    rng = np.random.default_rng(42)
    base = cv2.GaussianBlur(rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8), (3, 3), 1.0)
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 6], [0, 1, -3]]), (320, 240))

    est.estimate(base)
    motion = est.estimate(shifted)
    assert motion.valid and not motion.scene_cut
    assert abs(motion.dx - 6.0) < 1.5 and abs(motion.dy - (-3.0)) < 1.5

    cut_frame = np.full((240, 320, 3), (240, 10, 10), dtype=np.uint8)
    assert est.estimate(cut_frame).scene_cut
