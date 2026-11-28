"""Shared strongly-typed data structures for the FootballVision AI pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class ObjectCategory(str, Enum):
    """Canonical object categories mapped dynamically from YOLO model.names."""

    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    BALL = "ball"
    UNKNOWN = "unknown"


class TeamLabel(str, Enum):
    """Logical team assignment."""

    TEAM_A = "Team A"
    TEAM_B = "Team B"
    REFEREE = "Referee"
    UNKNOWN = "Unknown"


class PositionStatus(str, Enum):
    """Distinguishes directly observed positions from predicted/interpolated ones."""

    OBSERVED = "observed"
    PREDICTED = "predicted"
    INTERPOLATED = "interpolated"


@dataclass
class Detection:
    """Single object detection output from YOLO (ONNX or PyTorch)."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    confidence: float
    class_id: int
    class_name: str
    category: ObjectCategory

    @property
    def bottom_center(self) -> Tuple[float, float]:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, float(y2))

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class TrackedObject:
    """Tracked entity with persistent tracking ID, team, pitch position, and speed."""

    track_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    category: ObjectCategory
    ground_point: Tuple[float, float]  # (x, y) bottom-center in image pixels
    pitch_position: Optional[Tuple[float, float]] = None  # (x_m, y_m) on 2D pitch
    smoothed_pitch_position: Optional[Tuple[float, float]] = None
    team: TeamLabel = TeamLabel.UNKNOWN
    team_confidence: float = 0.0
    jersey_color_bgr: Optional[Tuple[int, int, int]] = None
    speed_kmh: float = 0.0
    total_distance_m: float = 0.0
    has_possession: bool = False
    position_status: PositionStatus = PositionStatus.OBSERVED
    is_manual_team: bool = False
    trail_pitch: List[Tuple[float, float]] = field(default_factory=list)
    trail_image: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class BallState:
    """Tracked ball state including observed vs predicted status."""

    bbox: Optional[Tuple[float, float, float, float]] = None
    image_position: Optional[Tuple[float, float]] = None
    pitch_position: Optional[Tuple[float, float]] = None
    confidence: float = 0.0
    status: PositionStatus = PositionStatus.OBSERVED
    frames_since_observed: int = 0
    velocity_px: Tuple[float, float] = (0.0, 0.0)
    is_valid: bool = False
    trail_pitch: List[Tuple[float, float]] = field(default_factory=list)
    trail_image: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class CameraMotion:
    """Estimated inter-frame camera motion."""

    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    rotation_deg: float = 0.0
    homography: Optional[np.ndarray] = None  # 3x3 prev->curr image transform
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    scene_cut: bool = False
    valid: bool = False


@dataclass
class PossessionState:
    """Current and cumulative estimated ball possession statistics."""

    current_player_id: Optional[int] = None
    current_team: TeamLabel = TeamLabel.UNKNOWN
    team_a_seconds: float = 0.0
    team_b_seconds: float = 0.0
    unknown_seconds: float = 0.0
    team_a_pct: float = 0.0
    team_b_pct: float = 0.0
    possession_changes: int = 0
    is_contested: bool = False
    confidence: float = 0.0


@dataclass
class PlayerStats:
    """Cumulative kinematic metrics for a single tracked player."""

    track_id: int
    category: ObjectCategory = ObjectCategory.PLAYER
    team: TeamLabel = TeamLabel.UNKNOWN
    current_speed_kmh: float = 0.0
    avg_speed_kmh: float = 0.0
    max_speed_kmh: float = 0.0
    total_distance_m: float = 0.0
    sprint_count: int = 0
    frames_tracked: int = 0
    last_seen_timestamp: float = 0.0
    last_pitch_position: Optional[Tuple[float, float]] = None


@dataclass
class FrameResult:
    """Shared per-frame result object consumed by renderers, GUI, and exporters."""

    frame_index: int
    timestamp_sec: float
    original_frame: np.ndarray
    annotated_frame: Optional[np.ndarray] = None
    tactical_map_frame: Optional[np.ndarray] = None
    tracks: List[TrackedObject] = field(default_factory=list)
    ball: BallState = field(default_factory=BallState)
    camera_motion: CameraMotion = field(default_factory=CameraMotion)
    possession: PossessionState = field(default_factory=PossessionState)
    player_stats: Dict[int, PlayerStats] = field(default_factory=dict)
    inference_fps: float = 0.0
    end_to_end_fps: float = 0.0
    max_player_speed_kmh: float = 0.0
    tracked_player_count: int = 0
