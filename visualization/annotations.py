"""Clean HD broadcast-style video annotation renderer matching the reference image.

Upscales low-resolution (e.g. 360p) frames cleanly to 720p HD before drawing
overlays so ellipses, compact ID rectangles, triangles, and stacked speed/distance
readouts are razor-sharp and never chunky or overlapping.
"""

from __future__ import annotations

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


def _contrast_text_color(bg_bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Return crisp black text on light/pastel badges, white text on dark badges."""
    lum = 0.114 * bg_bgr[0] + 0.587 * bg_bgr[1] + 0.299 * bg_bgr[2]
    return (15, 18, 22) if lum >= 120 else (248, 250, 255)


class AnnotationRenderer:
    """Draws minimal, crisp HD broadcast-style overlays matching the reference aesthetic."""

    def __init__(
        self,
        show_bboxes: bool = False,
        show_ellipses: bool = True,
        show_ids: bool = True,
        show_speed_distance: bool = True,
        show_trails: bool = False,
        show_fps: bool = True,
        team_colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> None:
        self.show_bboxes = bool(show_bboxes)
        self.show_ellipses = bool(show_ellipses)
        self.show_ids = bool(show_ids)
        self.show_speed_distance = bool(show_speed_distance)
        self.show_trails = bool(show_trails)
        self.show_fps = bool(show_fps)

        self.colors = team_colors or {
            "team_a": (240, 175, 75),     # Crisp sky-blue
            "team_b": (248, 250, 252),    # Crisp white
            "referee": (65, 225, 250),    # Bright yellow
            "gk": (145, 235, 145),        # Crisp light-green
            "unknown": (215, 220, 225),
        }

    def _color_for_track(
        self,
        trk: TrackedObject,
        dynamic_team_colors: Optional[Dict[TeamLabel, Tuple[int, int, int]]] = None,
    ) -> Tuple[int, int, int]:
        if trk.category == ObjectCategory.REFEREE:
            return self.colors["referee"]
        if trk.category == ObjectCategory.GOALKEEPER:
            return self.colors.get("gk", (145, 235, 145))
        if dynamic_team_colors and trk.team in dynamic_team_colors:
            return dynamic_team_colors[trk.team]
        if trk.team == TeamLabel.TEAM_A:
            return self.colors["team_a"]
        if trk.team == TeamLabel.TEAM_B:
            return self.colors["team_b"]
        return self.colors["unknown"]

    def render(
        self,
        frame_bgr: np.ndarray,
        tracks: List[TrackedObject],
        ball: BallState,
        inference_fps: float = 0.0,
        end_to_end_fps: float = 0.0,
        dynamic_team_colors: Optional[Dict[TeamLabel, Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """Render sharp HD overlays onto frame_bgr (upscaling 360p -> 720p for crisp typography)."""
        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w < 960:
            scale = 1280.0 / float(orig_w)
            out = cv2.resize(
                frame_bgr,
                (int(round(orig_w * scale)), int(round(orig_h * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            scale = 1.0
            out = frame_bgr.copy()

        # Keep visual typography & markers proportional on 720p, 1080p, and 4K
        ui_s = max(1.0, out.shape[1] / 1280.0)
        id_font = 0.38 * ui_s
        spd_font = 0.34 * ui_s
        line_h = int(round(12 * ui_s))

        # 1. Optional trails (off by default to keep frame uncluttered)
        if self.show_trails:
            for trk in tracks:
                if len(trk.trail_image) < 2:
                    continue
                color = self._color_for_track(trk, dynamic_team_colors)
                pts = [
                    (int(round(p[0] * scale)), int(round(p[1] * scale)))
                    for p in trk.trail_image[-18:]
                ]
                for i in range(1, len(pts)):
                    cv2.line(out, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        # 2. Clean ellipses, compact ID rectangles, and stacked 2-line speed & distance
        # Draw far players first, near players on top (natural depth ordering)
        ordered_tracks = sorted(tracks, key=lambda t: t.bbox[3])
        placed_text_boxes: List[Tuple[int, int, int, int]] = []

        for trk in ordered_tracks:
            color = self._color_for_track(trk, dynamic_team_colors)
            x1 = int(round(trk.bbox[0] * scale))
            y1 = int(round(trk.bbox[1] * scale))
            x2 = int(round(trk.bbox[2] * scale))
            y2 = int(round(trk.bbox[3] * scale))
            w = max(18, x2 - x1)
            cx = (x1 + x2) // 2

            if self.show_bboxes:
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

            # Crisp wide ellipse at feet (reference image style)
            rx = max(int(round(16 * ui_s)), min(int(round(36 * ui_s)), int(round(w * 0.68))))
            ry = max(int(round(5 * ui_s)), int(round(rx * 0.34)))
            if self.show_ellipses:
                cv2.ellipse(
                    out,
                    center=(cx, y2),
                    axes=(rx, ry),
                    angle=0.0,
                    startAngle=-45,
                    endAngle=235,
                    color=color,
                    thickness=max(2, int(round(1.6 * ui_s))),
                    lineType=cv2.LINE_AA,
                )

            # Compact rectangular ID badge centered on bottom of ellipse (reference image style)
            badge_bottom = y2 + ry
            if self.show_ids:
                label = str(trk.track_id)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, id_font, 1)
                pad_x = int(round(5 * ui_s))
                pad_y = int(round(3 * ui_s))
                bx1 = cx - tw // 2 - pad_x
                bx2 = cx + tw // 2 + pad_x
                by1 = y2 + ry - th // 2 - pad_y
                by2 = by1 + th + pad_y * 2
                cv2.rectangle(out, (bx1, by1), (bx2, by2), color, -1)
                txt_col = _contrast_text_color(color)
                cv2.putText(
                    out,
                    label,
                    (cx - tw // 2, by2 - pad_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    id_font,
                    txt_col,
                    1,
                    cv2.LINE_AA,
                )
                badge_bottom = by2

            # Clean stacked two-line speed & distance text (reference image style, collision-checked)
            if self.show_speed_distance and trk.category in (
                ObjectCategory.PLAYER,
                ObjectCategory.GOALKEEPER,
            ):
                spd_str = f"{trk.speed_kmh:.2f} km/h"
                dst_str = f"{trk.total_distance_m:.2f} m"
                (sw, _), _ = cv2.getTextSize(spd_str, cv2.FONT_HERSHEY_SIMPLEX, spd_font, 1)
                (dw, _), _ = cv2.getTextSize(dst_str, cv2.FONT_HERSHEY_SIMPLEX, spd_font, 1)
                max_w = max(sw, dw)
                tx_box = (
                    cx - max_w // 2,
                    badge_bottom + 2,
                    cx + max_w // 2,
                    badge_bottom + line_h * 2 + 2,
                )

                overlaps = False
                for px1, py1, px2, py2 in placed_text_boxes:
                    if not (tx_box[2] < px1 or tx_box[0] > px2 or tx_box[3] < py1 or tx_box[1] > py2):
                        overlaps = True
                        break

                if not overlaps:
                    placed_text_boxes.append(tx_box)
                    y_l1 = badge_bottom + line_h
                    y_l2 = badge_bottom + line_h * 2
                    cv2.putText(
                        out,
                        spd_str,
                        (cx - sw // 2, y_l1),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        spd_font,
                        (12, 15, 18),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        out,
                        dst_str,
                        (cx - dw // 2, y_l2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        spd_font,
                        (12, 15, 18),
                        1,
                        cv2.LINE_AA,
                    )

            # Bright red inverted triangle above ball carrier (reference image style)
            if trk.has_possession:
                self._draw_triangle(
                    out, cx, max(18, y1 - int(round(6 * ui_s))), size=int(round(8 * ui_s)), color=(35, 35, 235)
                )

        # 3. Bright green inverted triangle with crisp black outline above the ball (reference image style)
        if ball.is_valid and ball.image_position is not None:
            bx = int(round(ball.image_position[0] * scale))
            by_top = (
                int(round(ball.bbox[1] * scale))
                if ball.bbox is not None
                else int(round((ball.image_position[1] - 6) * scale))
            )
            tri_col = (50, 225, 65) if ball.status == PositionStatus.OBSERVED else (70, 200, 255)
            self._draw_triangle(
                out, bx, max(16, by_top - int(round(4 * ui_s))), size=int(round(8 * ui_s)), color=tri_col
            )

        # 4. Minimal top-left FPS pill
        if self.show_fps:
            fps_txt = f"FPS: {end_to_end_fps:4.1f}"
            (fw_t, fh_t), _ = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (14, 14), (30 + fw_t, 30 + fh_t), (14, 18, 24), -1)
            cv2.putText(
                out,
                fps_txt,
                (22, 22 + fh_t),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 244, 252),
                1,
                cv2.LINE_AA,
            )

        return out

    @staticmethod
    def _draw_triangle(
        img: np.ndarray,
        tip_x: int,
        tip_y: int,
        size: int,
        color: Tuple[int, int, int],
    ) -> None:
        pts = np.array(
            [
                [tip_x, tip_y],
                [tip_x - size, tip_y - int(size * 1.45)],
                [tip_x + size, tip_y - int(size * 1.45)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (10, 12, 14), 2, cv2.LINE_AA)
