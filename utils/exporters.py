"""Export utilities for CSV, JSON, PNG heatmaps, and MP4 videos with bounded memory."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
from typing import Any, Deque, Dict, Optional
import cv2
import numpy as np
import pandas as pd

from core.data_models import FrameResult, PlayerStats
from utils.logger import get_logger
from utils.video_utils import create_video_writer

logger = get_logger("exporters")


class AnalyticsExporter:
    """Accumulates bounded frame tracking records and exports CSV, JSON, PNG, and MP4."""

    def __init__(self, output_dir: str = "outputs", max_records: int = 60000) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Bounded ring buffer prevents unbounded RAM growth on long 90-minute match videos
        self._frame_records: Deque[Dict[str, Any]] = deque(maxlen=max(1000, int(max_records)))
        self._latest_player_stats: Dict[int, PlayerStats] = {}
        self._latest_summary: Dict[str, Any] = {}
        self._annotated_writer: Optional[cv2.VideoWriter] = None
        self._annotated_size: Optional[tuple[int, int]] = None
        self._tactical_writer: Optional[cv2.VideoWriter] = None
        self._combined_writer: Optional[cv2.VideoWriter] = None
        self._combined_size: Optional[tuple[int, int]] = None

    def reset(self) -> None:
        """Clear accumulated export buffers and close any open video writers."""
        self.close_video_writers()
        self._frame_records.clear()
        self._latest_player_stats.clear()
        self._latest_summary.clear()

    def start_video_recording(
        self,
        fps: float,
        video_size: tuple[int, int],
        tactical_size: tuple[int, int],
        prefix: str = "match",
        record_annotated: bool = True,
        record_tactical: bool = False,
        record_combined: bool = False,
    ) -> Dict[str, str]:
        """Initialize MP4 writers for annotated, tactical, and/or combined streams."""
        self.close_video_writers()
        paths: Dict[str, str] = {}
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if record_annotated:
            p = str(self.output_dir / f"{prefix}_annotated.mp4")
            self._annotated_writer = create_video_writer(p, video_size[0], video_size[1], fps)
            self._annotated_size = video_size
            paths["annotated"] = p

        if record_tactical:
            p = str(self.output_dir / f"{prefix}_tactical.mp4")
            self._tactical_writer = create_video_writer(p, tactical_size[0], tactical_size[1], fps)
            paths["tactical"] = p

        if record_combined:
            p = str(self.output_dir / f"{prefix}_combined.mp4")
            comb_w = video_size[0] + tactical_size[0]
            comb_h = max(video_size[1], tactical_size[1])
            self._combined_writer = create_video_writer(p, comb_w, comb_h, fps)
            self._combined_size = (comb_w, comb_h)
            paths["combined"] = p

        return paths

    def record_frame(self, result: FrameResult) -> None:
        """Record per-frame tracking rows and write frames to any active video writers."""
        for track in result.tracks:
            self._frame_records.append(
                {
                    "frame_index": result.frame_index,
                    "timestamp_sec": round(result.timestamp_sec, 4),
                    "track_id": track.track_id,
                    "category": track.category.value,
                    "team": track.team.value,
                    "confidence": round(track.confidence, 4),
                    "x1": round(track.bbox[0], 2),
                    "y1": round(track.bbox[1], 2),
                    "x2": round(track.bbox[2], 2),
                    "y2": round(track.bbox[3], 2),
                    "pitch_x_m": (
                        round(track.pitch_position[0], 2)
                        if track.pitch_position is not None
                        else None
                    ),
                    "pitch_y_m": (
                        round(track.pitch_position[1], 2)
                        if track.pitch_position is not None
                        else None
                    ),
                    "speed_kmh": round(track.speed_kmh, 2),
                    "total_distance_m": round(track.total_distance_m, 2),
                    "has_possession": track.has_possession,
                }
            )

        if result.ball.is_valid and result.ball.image_position is not None:
            self._frame_records.append(
                {
                    "frame_index": result.frame_index,
                    "timestamp_sec": round(result.timestamp_sec, 4),
                    "track_id": -1,
                    "category": "ball",
                    "team": "Ball",
                    "confidence": round(result.ball.confidence, 4),
                    "x1": round(result.ball.bbox[0], 2) if result.ball.bbox else None,
                    "y1": round(result.ball.bbox[1], 2) if result.ball.bbox else None,
                    "x2": round(result.ball.bbox[2], 2) if result.ball.bbox else None,
                    "y2": round(result.ball.bbox[3], 2) if result.ball.bbox else None,
                    "pitch_x_m": (
                        round(result.ball.pitch_position[0], 2)
                        if result.ball.pitch_position is not None
                        else None
                    ),
                    "pitch_y_m": (
                        round(result.ball.pitch_position[1], 2)
                        if result.ball.pitch_position is not None
                        else None
                    ),
                    "speed_kmh": 0.0,
                    "total_distance_m": 0.0,
                    "has_possession": False,
                }
            )

        self._latest_player_stats = dict(result.player_stats)
        self._latest_summary = {
            "last_frame_index": result.frame_index,
            "match_duration_sec": round(result.timestamp_sec, 3),
            "tracked_players_total": len(result.player_stats),
            "max_player_speed_kmh": round(result.max_player_speed_kmh, 2),
            "possession_estimate": {
                "team_a_pct": round(result.possession.team_a_pct, 2),
                "team_b_pct": round(result.possession.team_b_pct, 2),
                "team_a_seconds": round(result.possession.team_a_seconds, 2),
                "team_b_seconds": round(result.possession.team_b_seconds, 2),
                "unknown_seconds": round(result.possession.unknown_seconds, 2),
                "possession_changes": result.possession.possession_changes,
            },
        }

        if self._annotated_writer is not None and result.annotated_frame is not None:
            af = result.annotated_frame
            if self._annotated_size is not None and (af.shape[1], af.shape[0]) != self._annotated_size:
                af = cv2.resize(af, self._annotated_size, interpolation=cv2.INTER_AREA)
            self._annotated_writer.write(af)

        if self._tactical_writer is not None and result.tactical_map_frame is not None:
            self._tactical_writer.write(result.tactical_map_frame)

        if (
            self._combined_writer is not None
            and result.annotated_frame is not None
            and result.tactical_map_frame is not None
        ):
            combined = combine_video_and_tactical(
                result.annotated_frame, result.tactical_map_frame
            )
            if self._combined_size is not None and (combined.shape[1], combined.shape[0]) != self._combined_size:
                combined = cv2.resize(combined, self._combined_size, interpolation=cv2.INTER_AREA)
            self._combined_writer.write(combined)

    def close_video_writers(self) -> None:
        for attr in ("_annotated_writer", "_tactical_writer", "_combined_writer"):
            writer = getattr(self, attr)
            if writer is not None:
                writer.release()
                setattr(self, attr, None)

    def export_frame_tracking_csv(self, path: Optional[str] = None) -> str:
        out_path = path or str(self.output_dir / "frame_tracking.csv")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(list(self._frame_records))
        df.to_csv(out_path, index=False)
        logger.info("Exported frame tracking CSV (%d rows) -> %s", len(df), out_path)
        return out_path

    def export_player_stats_csv(self, path: Optional[str] = None) -> str:
        out_path = path or str(self.output_dir / "player_stats.csv")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for tid, st in sorted(self._latest_player_stats.items()):
            rows.append(
                {
                    "track_id": tid,
                    "category": st.category.value,
                    "team": st.team.value,
                    "avg_speed_kmh": round(st.avg_speed_kmh, 2),
                    "max_speed_kmh": round(st.max_speed_kmh, 2),
                    "total_distance_m": round(st.total_distance_m, 2),
                    "sprint_count": st.sprint_count,
                    "frames_tracked": st.frames_tracked,
                    "last_seen_sec": round(st.last_seen_timestamp, 2),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        logger.info("Exported player stats CSV (%d players) -> %s", len(df), out_path)
        return out_path

    def export_match_summary_json(self, path: Optional[str] = None) -> str:
        out_path = path or str(self.output_dir / "match_summary.json")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self._latest_summary)
        payload["players"] = [
            {
                "track_id": tid,
                "team": st.team.value,
                "category": st.category.value,
                "avg_speed_kmh": round(st.avg_speed_kmh, 2),
                "max_speed_kmh": round(st.max_speed_kmh, 2),
                "total_distance_m": round(st.total_distance_m, 2),
                "sprint_count": st.sprint_count,
            }
            for tid, st in sorted(self._latest_player_stats.items())
        ]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Exported match summary JSON -> %s", out_path)
        return out_path

    def export_heatmap_png(self, image_bgr: np.ndarray, filename: str) -> str:
        out_path = (
            filename
            if os.path.isabs(filename)
            else str(self.output_dir / filename)
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path, image_bgr)
        logger.info("Exported heatmap PNG -> %s", out_path)
        return out_path


def combine_video_and_tactical(
    video_frame: np.ndarray,
    tactical_frame: np.ndarray,
) -> np.ndarray:
    """Side-by-side composition of annotated video and 2D tactical map."""
    vh, vw = video_frame.shape[:2]
    th, tw = tactical_frame.shape[:2]
    out_h = max(vh, th)
    canvas = np.full((out_h, vw + tw, 3), (18, 22, 28), dtype=np.uint8)
    y_v = (out_h - vh) // 2
    y_t = (out_h - th) // 2
    canvas[y_v : y_v + vh, 0:vw] = video_frame
    canvas[y_t : y_t + th, vw : vw + tw] = tactical_frame
    return canvas
