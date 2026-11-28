"""Real-time high-resolution synchronized 2D tactical map renderer."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from core.data_models import (
    BallState,
    ObjectCategory,
    PositionStatus,
    TeamLabel,
    TrackedObject,
)
from core.heatmap_generator import HeatmapGenerator
from visualization.pitch_renderer import PitchRenderer


TEAM_A_BGR = (215, 160, 75)      # Broadcast Steel-Blue
TEAM_B_BGR = (245, 248, 250)     # Crisp White
REFEREE_BGR = (40, 220, 248)     # Yellow
GK_BGR = (145, 235, 145)         # Light Green
UNKNOWN_BGR = (180, 185, 195)
BALL_BGR = (60, 240, 90)         # Bright Green-White Ball
POSSESSION_BGR = (45, 55, 245)   # Red Halo


class TacticalMapRenderer:
    """Renders tracked players, ball, trails, and optional heatmaps on the 2D pitch."""

    def __init__(
        self,
        pitch_renderer: PitchRenderer,
        show_trails: bool = False,
        show_heatmaps: bool = False,
    ) -> None:
        self.pitch_renderer = pitch_renderer
        self.show_trails = bool(show_trails)
        self.show_heatmaps = bool(show_heatmaps)

    @staticmethod
    def _marker_color(
        trk: TrackedObject,
        dynamic_team_colors: Optional[Dict[TeamLabel, Tuple[int, int, int]]] = None,
    ) -> Tuple[int, int, int]:
        if trk.category == ObjectCategory.REFEREE:
            return REFEREE_BGR
        if trk.category == ObjectCategory.GOALKEEPER:
            return GK_BGR
        if dynamic_team_colors and trk.team in dynamic_team_colors:
            return dynamic_team_colors[trk.team]
        if trk.team == TeamLabel.TEAM_A:
            return TEAM_A_BGR
        if trk.team == TeamLabel.TEAM_B:
            return TEAM_B_BGR
        return UNKNOWN_BGR

    def render(
        self,
        tracks: List[TrackedObject],
        ball: BallState,
        heatmap_generator: Optional[HeatmapGenerator] = None,
        dynamic_team_colors: Optional[Dict[TeamLabel, Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """Render synchronized 2D tactical pitch for the current frame."""
        canvas = self.pitch_renderer.render_base_pitch()
        s = max(1.0, self.pitch_renderer.width_px / 420.0)
        line_w = max(1, int(round(s)))

        if self.show_heatmaps and heatmap_generator is not None:
            hm_a = heatmap_generator.get_team_heatmap(TeamLabel.TEAM_A)
            hm_b = heatmap_generator.get_team_heatmap(TeamLabel.TEAM_B)
            hm = None
            if hm_a is not None and hm_b is not None:
                hm = np.maximum(hm_a, hm_b)
            elif hm_a is not None:
                hm = hm_a
            elif hm_b is not None:
                hm = hm_b
            if hm is not None:
                canvas = HeatmapGenerator.render_overlay(
                    canvas, hm, alpha=0.50, roi=self.pitch_renderer.get_pitch_roi()
                )

        # Draw movement trails while rejecting discontinuous jumps (> 8 meters)
        if self.show_trails:
            for trk in tracks:
                if not trk.trail_pitch or len(trk.trail_pitch) < 2:
                    continue
                color = self._marker_color(trk, dynamic_team_colors)
                recent = trk.trail_pitch[-20:]
                for i in range(1, len(recent)):
                    p0, p1 = recent[i - 1], recent[i]
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 8.0:
                        continue
                    cv2.line(
                        canvas,
                        self.pitch_renderer.pitch_to_canvas(p0[0], p0[1]),
                        self.pitch_renderer.pitch_to_canvas(p1[0], p1[1]),
                        color,
                        line_w,
                        cv2.LINE_AA,
                    )

            if ball.is_valid and len(ball.trail_pitch) >= 2:
                recent_b = ball.trail_pitch[-16:]
                for i in range(1, len(recent_b)):
                    p0, p1 = recent_b[i - 1], recent_b[i]
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 14.0:
                        continue
                    cv2.line(
                        canvas,
                        self.pitch_renderer.pitch_to_canvas(p0[0], p0[1]),
                        self.pitch_renderer.pitch_to_canvas(p1[0], p1[1]),
                        (210, 240, 210),
                        line_w,
                        cv2.LINE_AA,
                    )

        # Draw visible on-pitch players, goalkeepers, and referees
        for trk in tracks:
            pos = trk.smoothed_pitch_position or trk.pitch_position
            if pos is None:
                continue
            cx, cy = self.pitch_renderer.pitch_to_canvas(pos[0], pos[1])
            color = self._marker_color(trk, dynamic_team_colors)

            if trk.has_possession:
                cv2.circle(
                    canvas, (cx, cy), int(round(10 * s)), POSSESSION_BGR, max(2, line_w), cv2.LINE_AA
                )

            if trk.category == ObjectCategory.GOALKEEPER:
                d = int(round(7 * s))
                diamond = np.array(
                    [[cx, cy - d], [cx + d, cy], [cx, cy + d], [cx - d, cy]],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [diamond], color, cv2.LINE_AA)
                cv2.polylines(canvas, [diamond], True, (20, 25, 30), line_w, cv2.LINE_AA)
            else:
                radius = int(round((5.5 if trk.category == ObjectCategory.REFEREE else 6.5) * s))
                cv2.circle(canvas, (cx, cy), radius, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), radius, (20, 25, 30), line_w, cv2.LINE_AA)

            id_txt = str(trk.track_id)
            font_sc = 0.34 * s
            tx = cx + int(round(8 * s))
            ty = cy + int(round(4 * s))
            cv2.putText(
                canvas, id_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (12, 16, 20), max(2, int(round(2.2 * s))), cv2.LINE_AA
            )
            cv2.putText(
                canvas, id_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (248, 250, 255), line_w, cv2.LINE_AA
            )

        # Draw ball marker
        if ball.is_valid and ball.pitch_position is not None:
            bx, by = self.pitch_renderer.pitch_to_canvas(
                ball.pitch_position[0], ball.pitch_position[1]
            )
            br = int(round(5.0 * s))
            if ball.status == PositionStatus.OBSERVED:
                cv2.circle(canvas, (bx, by), br, BALL_BGR, -1, cv2.LINE_AA)
                cv2.circle(canvas, (bx, by), br + 1, (15, 20, 24), line_w, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (bx, by), br + 1, (80, 210, 255), line_w, cv2.LINE_AA)

        return canvas
