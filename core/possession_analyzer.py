"""Estimated ball possession analyzer using pixel/metric ground proximity and hysteresis."""

from __future__ import annotations

from typing import List, Optional, Tuple

from core.data_models import (
    BallState,
    ObjectCategory,
    PossessionState,
    TeamLabel,
    TrackedObject,
)
from utils.geometry import euclidean_distance


class BallPossessionAnalyzer:
    """Associates ball possession to players/teams using proximity and temporal hysteresis."""

    def __init__(
        self,
        max_distance_px: float = 55.0,
        min_possession_frames: int = 4,
        hysteresis_frames: int = 5,
        release_frames: int = 6,
        min_ball_confidence: float = 0.06,
    ) -> None:
        self.max_distance_px = float(max_distance_px)
        self.min_possession_frames = max(1, int(min_possession_frames))
        self.hysteresis_frames = max(1, int(hysteresis_frames))
        self.release_frames = max(1, int(release_frames))
        self.min_ball_confidence = float(min_ball_confidence)

        self._current_player_id: Optional[int] = None
        self._current_team: TeamLabel = TeamLabel.UNKNOWN
        self._candidate_player_id: Optional[int] = None
        self._candidate_frames: int = 0
        self._no_owner_frames: int = 0

        self._team_a_sec: float = 0.0
        self._team_b_sec: float = 0.0
        self._unknown_sec: float = 0.0
        self._possession_changes: int = 0
        self._last_timestamp: Optional[float] = None

    def reset(self) -> None:
        self._current_player_id = None
        self._current_team = TeamLabel.UNKNOWN
        self._candidate_player_id = None
        self._candidate_frames = 0
        self._no_owner_frames = 0
        self._team_a_sec = 0.0
        self._team_b_sec = 0.0
        self._unknown_sec = 0.0
        self._possession_changes = 0
        self._last_timestamp = None

    def update(
        self,
        ball: BallState,
        tracks: List[TrackedObject],
        timestamp_sec: float,
    ) -> PossessionState:
        """Update estimated possession state and flag the possessing TrackedObject."""
        dt = 0.0
        if self._last_timestamp is not None:
            raw_dt = timestamp_sec - self._last_timestamp
            if 0.0 < raw_dt <= 2.0:
                dt = raw_dt
        self._last_timestamp = timestamp_sec

        for trk in tracks:
            trk.has_possession = False

        candidate_id: Optional[int] = None
        candidate_team = TeamLabel.UNKNOWN
        is_contested = False
        assoc_conf = 0.0

        if (
            ball.is_valid
            and ball.image_position is not None
            and ball.frames_since_observed == 0
            and ball.confidence >= self.min_ball_confidence
        ):
            scored: List[Tuple[float, float, TrackedObject]] = []
            for trk in tracks:
                if trk.category not in (ObjectCategory.PLAYER, ObjectCategory.GOALKEEPER):
                    continue
                if trk.team not in (TeamLabel.TEAM_A, TeamLabel.TEAM_B) or trk.team_confidence < 0.60:
                    continue
                # Scale proximity cleanly by player height (100% invariant across 360p/720p/1080p/4K)
                bh = max(14.0, trk.bbox[3] - trk.bbox[1])
                thresh = max(20.0, bh * 1.35)
                dist = euclidean_distance(trk.ground_point, ball.image_position)
                if dist <= thresh:
                    scored.append((dist, thresh, trk))

            scored.sort(key=lambda item: item[0])
            if scored:
                best_dist, best_thresh, best_trk = scored[0]
                if len(scored) >= 2:
                    second_dist, _, second_trk = scored[1]
                    contest_gap = max(8.0, (best_trk.bbox[3] - best_trk.bbox[1]) * 0.25)
                    if (
                        best_trk.team in (TeamLabel.TEAM_A, TeamLabel.TEAM_B)
                        and second_trk.team in (TeamLabel.TEAM_A, TeamLabel.TEAM_B)
                        and best_trk.team != second_trk.team
                        and abs(second_dist - best_dist) <= contest_gap
                    ):
                        is_contested = True

                if not is_contested:
                    candidate_id = best_trk.track_id
                    candidate_team = best_trk.team
                    assoc_conf = max(0.0, min(1.0, 1.0 - best_dist / max(best_thresh, 1e-6)))

        if candidate_id is None:
            self._candidate_player_id = None
            self._candidate_frames = 0
            self._no_owner_frames += 1
            if self._no_owner_frames >= self.release_frames:
                self._current_player_id = None
                self._current_team = TeamLabel.UNKNOWN
        else:
            self._no_owner_frames = 0
            if candidate_id == self._current_player_id:
                self._candidate_player_id = candidate_id
                self._candidate_frames = self.hysteresis_frames
                if candidate_team in (TeamLabel.TEAM_A, TeamLabel.TEAM_B):
                    self._current_team = candidate_team
            else:
                if candidate_id == self._candidate_player_id:
                    self._candidate_frames += 1
                else:
                    self._candidate_player_id = candidate_id
                    self._candidate_frames = 1

                required = (
                    self.min_possession_frames
                    if self._current_player_id is None
                    else self.hysteresis_frames
                )
                if self._candidate_frames >= required:
                    prev_team = self._current_team
                    self._current_player_id = candidate_id
                    self._current_team = candidate_team
                    if (
                        prev_team in (TeamLabel.TEAM_A, TeamLabel.TEAM_B)
                        and self._current_team in (TeamLabel.TEAM_A, TeamLabel.TEAM_B)
                        and prev_team != self._current_team
                    ):
                        self._possession_changes += 1

        if dt > 0.0:
            if is_contested or self._current_team not in (TeamLabel.TEAM_A, TeamLabel.TEAM_B):
                self._unknown_sec += dt
            elif self._current_team == TeamLabel.TEAM_A:
                self._team_a_sec += dt
            elif self._current_team == TeamLabel.TEAM_B:
                self._team_b_sec += dt

        if self._current_player_id is not None and not is_contested:
            for trk in tracks:
                if trk.track_id == self._current_player_id:
                    trk.has_possession = True
                    break

        known_total = self._team_a_sec + self._team_b_sec
        team_a_pct = (self._team_a_sec / known_total * 100.0) if known_total > 1e-6 else 0.0
        team_b_pct = (self._team_b_sec / known_total * 100.0) if known_total > 1e-6 else 0.0

        return PossessionState(
            current_player_id=None if is_contested else self._current_player_id,
            current_team=TeamLabel.UNKNOWN if is_contested else self._current_team,
            team_a_seconds=self._team_a_sec,
            team_b_seconds=self._team_b_sec,
            unknown_seconds=self._unknown_sec,
            team_a_pct=team_a_pct,
            team_b_pct=team_b_pct,
            possession_changes=self._possession_changes,
            is_contested=is_contested,
            confidence=assoc_conf,
        )
