"""Integration tests for video timestamps, bounded exports, heatmaps, and real ONNX inference."""

from __future__ import annotations

import json
import os
import tempfile
import numpy as np
import pytest

from core.data_models import (
    BallState,
    CameraMotion,
    FrameResult,
    ObjectCategory,
    PlayerStats,
    PossessionState,
    TeamLabel,
    TrackedObject,
)
from core.heatmap_generator import HeatmapGenerator
from utils.exporters import AnalyticsExporter, combine_video_and_tactical
from utils.video_utils import VideoSource
from visualization.pitch_renderer import PitchRenderer


def _find_sample_video() -> str | None:
    for name in ("speed.mp4", "match.mp4", "match1.mp4"):
        p = os.path.join("videos", name)
        if os.path.exists(p):
            return p
    return None


def test_video_source_monotonic_timestamps() -> None:
    video_path = _find_sample_video()
    if video_path is None:
        pytest.skip("No sample video found in videos/")

    src = VideoSource(video_path)
    meta = src.open()
    assert meta.width > 0 and meta.height > 0 and meta.fps > 1.0

    timestamps = []
    for _ in range(15):
        ok, frame, idx, ts = src.read()
        assert ok and frame is not None
        timestamps.append(ts)
    src.release()

    for i in range(1, len(timestamps)):
        assert timestamps[i] > timestamps[i - 1]


def test_export_csv_json_bounded_memory_and_heatmap_png() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        exp = AnalyticsExporter(output_dir=tmpdir, max_records=1000)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        pitch = PitchRenderer(420, 280).render_base_pitch()

        trk = TrackedObject(
            track_id=7,
            bbox=(100, 100, 140, 190),
            confidence=0.92,
            class_id=2,
            class_name="player",
            category=ObjectCategory.PLAYER,
            ground_point=(120.0, 190.0),
            pitch_position=(50.0, 34.0),
            team=TeamLabel.TEAM_A,
            speed_kmh=19.5,
            total_distance_m=42.3,
        )
        pstat = PlayerStats(
            track_id=7,
            team=TeamLabel.TEAM_A,
            current_speed_kmh=19.5,
            avg_speed_kmh=15.0,
            max_speed_kmh=22.4,
            total_distance_m=42.3,
            sprint_count=1,
            frames_tracked=50,
            last_seen_timestamp=2.0,
        )
        res = FrameResult(
            frame_index=10,
            timestamp_sec=0.4,
            original_frame=frame,
            annotated_frame=frame,
            tactical_map_frame=pitch,
            tracks=[trk],
            ball=BallState(image_position=(125, 185), pitch_position=(51.0, 34.0), confidence=0.8, is_valid=True),
            camera_motion=CameraMotion(dx=1.2, dy=-0.4, valid=True),
            possession=PossessionState(team_a_pct=60.0, team_b_pct=40.0),
            player_stats={7: pstat},
            max_player_speed_kmh=22.4,
            tracked_player_count=1,
        )
        exp.record_frame(res)

        f_csv = exp.export_frame_tracking_csv()
        p_csv = exp.export_player_stats_csv()
        m_json = exp.export_match_summary_json()

        assert os.path.exists(f_csv) and os.path.getsize(f_csv) > 20
        assert os.path.exists(p_csv) and os.path.getsize(p_csv) > 20
        assert os.path.exists(m_json)
        with open(m_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["possession_estimate"]["team_a_pct"] == 60.0
        assert len(summary["players"]) == 1

        hm_gen = HeatmapGenerator()
        hm_gen.update([trk])
        hm = hm_gen.get_player_heatmap(7)
        assert hm is not None
        hm_img = HeatmapGenerator.render_overlay(pitch, hm)
        hm_png = exp.export_heatmap_png(hm_img, "player_7_heatmap.png")
        assert os.path.exists(hm_png) and os.path.getsize(hm_png) > 100

        combined = combine_video_and_tactical(frame, pitch)
        assert combined.shape == (360, 640 + 420, 3)


def test_pipeline_auto_speed_and_tactical_map_end_to_end() -> None:
    video_path = _find_sample_video()
    if video_path is None:
        pytest.skip("No sample video found in videos/")

    from core.pipeline import FootballAnalyticsPipeline

    pipeline = FootballAnalyticsPipeline(config_path="configs/settings.yaml")
    if pipeline.detector.model_info is None:
        pytest.skip("No model weights available")
    assert pipeline.detector.model_info.backend in ("onnxruntime", "ultralytics")

    src = VideoSource(video_path)
    src.open()
    last_res = None
    for _ in range(15):
        ok, frame, idx, ts = src.read()
        if not ok:
            break
        last_res = pipeline.process_frame(frame, idx, ts)
    src.release()

    assert last_res is not None
    assert last_res.annotated_frame is not None
    assert last_res.tactical_map_frame is not None
    assert np.isfinite(last_res.inference_fps) and last_res.inference_fps > 0.0
    assert np.isfinite(last_res.end_to_end_fps) and last_res.end_to_end_fps > 0.0
    assert last_res.tracked_player_count > 0
    # Verify finite, physically plausible speed & distance on all tracked players
    for trk in last_res.tracks:
        assert np.isfinite(trk.speed_kmh) and 0.0 <= trk.speed_kmh <= 36.5
        assert np.isfinite(trk.total_distance_m) and trk.total_distance_m >= 0.0
        if trk.pitch_position is not None:
            assert 0.0 <= trk.pitch_position[0] <= 105.0
            assert 0.0 <= trk.pitch_position[1] <= 68.0
    assert last_res.max_player_speed_kmh >= 0.0 and last_res.max_player_speed_kmh <= 36.5
