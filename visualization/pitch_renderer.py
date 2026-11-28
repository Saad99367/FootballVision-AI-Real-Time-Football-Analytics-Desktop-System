"""Top-down 2D football pitch renderer with cached canvas and metric coordinate mapping."""

from __future__ import annotations

from typing import Optional, Tuple
import cv2
import numpy as np


class PitchRenderer:
    """Renders a clean, broadcast-style top-down football pitch."""

    def __init__(
        self,
        width_px: int = 440,
        height_px: int = 290,
        margin_px: int = 22,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
    ) -> None:
        self.width_px = int(width_px)
        self.height_px = int(height_px)
        self.margin_px = int(margin_px)
        self.pitch_length_m = float(pitch_length_m)
        self.pitch_width_m = float(pitch_width_m)
        self._cached_canvas: Optional[np.ndarray] = None

    def set_dimensions(
        self,
        pitch_length_m: Optional[float] = None,
        pitch_width_m: Optional[float] = None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
    ) -> None:
        if pitch_length_m is not None:
            self.pitch_length_m = float(pitch_length_m)
        if pitch_width_m is not None:
            self.pitch_width_m = float(pitch_width_m)
        if width_px is not None:
            self.width_px = int(width_px)
        if height_px is not None:
            self.height_px = int(height_px)
        self._cached_canvas = None

    def get_pitch_roi(self) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) pixel rectangle of the playable pitch inside the canvas."""
        m = self.margin_px
        return (m, m, self.width_px - 2 * m, self.height_px - 2 * m)

    def pitch_to_canvas(self, x_m: float, y_m: float) -> Tuple[int, int]:
        """Convert real-world pitch coordinates (meters) to canvas pixel coordinates."""
        rx, ry, rw, rh = self.get_pitch_roi()
        px = rx + (x_m / max(self.pitch_length_m, 1e-6)) * rw
        py = ry + (y_m / max(self.pitch_width_m, 1e-6)) * rh
        return (int(round(px)), int(round(py)))

    def render_base_pitch(self) -> np.ndarray:
        """Return a fresh copy of the rendered 2D football pitch canvas (BGR)."""
        if self._cached_canvas is None:
            self._cached_canvas = self._build_canvas()
        return self._cached_canvas.copy()

    def _build_canvas(self) -> np.ndarray:
        canvas = np.full((self.height_px, self.width_px, 3), (22, 32, 26), dtype=np.uint8)
        rx, ry, rw, rh = self.get_pitch_roi()

        # Subtle alternating mowed turf stripes
        num_stripes = 12
        stripe_w = rw / float(num_stripes)
        for i in range(num_stripes):
            x0 = int(round(rx + i * stripe_w))
            x1 = int(round(rx + (i + 1) * stripe_w))
            color = (42, 92, 46) if i % 2 == 0 else (37, 84, 41)
            cv2.rectangle(canvas, (x0, ry), (x1, ry + rh), color, -1)

        line_color = (238, 246, 238)
        t = max(1, int(round(self.width_px / 420.0)))
        L = self.pitch_length_m
        W = self.pitch_width_m
        cy = W * 0.5
        cx = L * 0.5

        # Outer touchlines & goal lines
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), line_color, t, cv2.LINE_AA)

        # Halfway line
        cv2.line(
            canvas,
            self.pitch_to_canvas(cx, 0.0),
            self.pitch_to_canvas(cx, W),
            line_color,
            t,
            cv2.LINE_AA,
        )

        # Center circle & center spot
        c_pt = self.pitch_to_canvas(cx, cy)
        r_x = int(round((9.15 / L) * rw))
        r_y = int(round((9.15 / W) * rh))
        spot_r = max(2, t + 1)
        cv2.ellipse(canvas, c_pt, (r_x, r_y), 0, 0, 360, line_color, t, cv2.LINE_AA)
        cv2.circle(canvas, c_pt, spot_r, line_color, -1, cv2.LINE_AA)

        # Penalty areas (16.5m x 40.32m)
        pen_d = min(16.5, L * 0.20)
        pen_hw = min(20.16, W * 0.35)
        cv2.rectangle(
            canvas,
            self.pitch_to_canvas(0.0, cy - pen_hw),
            self.pitch_to_canvas(pen_d, cy + pen_hw),
            line_color,
            t,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            self.pitch_to_canvas(L - pen_d, cy - pen_hw),
            self.pitch_to_canvas(L, cy + pen_hw),
            line_color,
            t,
            cv2.LINE_AA,
        )

        # Goal areas (5.5m x 18.32m)
        goal_d = min(5.5, L * 0.08)
        goal_hw = min(9.16, W * 0.18)
        cv2.rectangle(
            canvas,
            self.pitch_to_canvas(0.0, cy - goal_hw),
            self.pitch_to_canvas(goal_d, cy + goal_hw),
            line_color,
            t,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            canvas,
            self.pitch_to_canvas(L - goal_d, cy - goal_hw),
            self.pitch_to_canvas(L, cy + goal_hw),
            line_color,
            t,
            cv2.LINE_AA,
        )

        # Goals (7.32m wide, protruding into margin)
        goal_mouth_hw = min(3.66, W * 0.07)
        g_l1 = self.pitch_to_canvas(0.0, cy - goal_mouth_hw)
        g_l2 = self.pitch_to_canvas(0.0, cy + goal_mouth_hw)
        cv2.rectangle(canvas, (max(2, g_l1[0] - 8), g_l1[1]), g_l2, (200, 210, 200), 1, cv2.LINE_AA)

        g_r1 = self.pitch_to_canvas(L, cy - goal_mouth_hw)
        g_r2 = self.pitch_to_canvas(L, cy + goal_mouth_hw)
        cv2.rectangle(
            canvas, g_r1, (min(self.width_px - 3, g_r2[0] + 8), g_r2[1]), (200, 210, 200), 1, cv2.LINE_AA
        )

        # Penalty spots & penalty arcs
        pen_spot = min(11.0, L * 0.14)
        l_spot = self.pitch_to_canvas(pen_spot, cy)
        r_spot = self.pitch_to_canvas(L - pen_spot, cy)
        cv2.circle(canvas, l_spot, 2, line_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, r_spot, 2, line_color, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, l_spot, (r_x, r_y), 0, -52, 52, line_color, t, cv2.LINE_AA)
        cv2.ellipse(canvas, r_spot, (r_x, r_y), 0, 128, 232, line_color, t, cv2.LINE_AA)

        # Corner arcs
        cr = max(4, int(round(min(rw, rh) * 0.025)))
        cv2.ellipse(canvas, (rx, ry), (cr, cr), 0, 0, 90, line_color, t, cv2.LINE_AA)
        cv2.ellipse(canvas, (rx + rw, ry), (cr, cr), 0, 90, 180, line_color, t, cv2.LINE_AA)
        cv2.ellipse(canvas, (rx + rw, ry + rh), (cr, cr), 0, 180, 270, line_color, t, cv2.LINE_AA)
        cv2.ellipse(canvas, (rx, ry + rh), (cr, cr), 0, 270, 360, line_color, t, cv2.LINE_AA)

        return canvas
