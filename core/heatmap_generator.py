"""Player and team 2D pitch heatmap generator."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from core.data_models import ObjectCategory, TeamLabel, TrackedObject


class HeatmapGenerator:
    """Accumulates pitch-space spatial density grids for individual players and teams."""

    def __init__(
        self,
        pitch_length_m: float = 105.0,
        pitch_width_m: float = 68.0,
        grid_x: int = 105,
        grid_y: int = 68,
        blur_sigma: float = 2.5,
    ) -> None:
        self.pitch_length_m = float(pitch_length_m)
        self.pitch_width_m = float(pitch_width_m)
        self.grid_x = max(16, int(grid_x))
        self.grid_y = max(16, int(grid_y))
        self.blur_sigma = float(blur_sigma)

        self._player_grids: Dict[int, np.ndarray] = {}
        self._team_grids: Dict[TeamLabel, np.ndarray] = {
            TeamLabel.TEAM_A: np.zeros((self.grid_y, self.grid_x), dtype=np.float32),
            TeamLabel.TEAM_B: np.zeros((self.grid_y, self.grid_x), dtype=np.float32),
        }

    def reset(self) -> None:
        self._player_grids.clear()
        self._team_grids = {
            TeamLabel.TEAM_A: np.zeros((self.grid_y, self.grid_x), dtype=np.float32),
            TeamLabel.TEAM_B: np.zeros((self.grid_y, self.grid_x), dtype=np.float32),
        }

    def set_pitch_dimensions(self, length_m: float, width_m: float) -> None:
        self.pitch_length_m = float(length_m)
        self.pitch_width_m = float(width_m)

    def _to_cell(self, pos_m: Tuple[float, float]) -> Optional[Tuple[int, int]]:
        x_m, y_m = pos_m
        if x_m < 0.0 or x_m > self.pitch_length_m or y_m < 0.0 or y_m > self.pitch_width_m:
            return None
        gx = min(self.grid_x - 1, max(0, int(x_m / self.pitch_length_m * self.grid_x)))
        gy = min(self.grid_y - 1, max(0, int(y_m / self.pitch_width_m * self.grid_y)))
        return (gx, gy)

    def update(self, tracks: List[TrackedObject]) -> None:
        """Accumulate observed pitch positions into player and team density grids."""
        for trk in tracks:
            if trk.category not in (ObjectCategory.PLAYER, ObjectCategory.GOALKEEPER):
                continue
            pos = trk.smoothed_pitch_position or trk.pitch_position
            if pos is None:
                continue
            cell = self._to_cell(pos)
            if cell is None:
                continue
            gx, gy = cell
            if trk.track_id not in self._player_grids:
                self._player_grids[trk.track_id] = np.zeros(
                    (self.grid_y, self.grid_x), dtype=np.float32
                )
            self._player_grids[trk.track_id][gy, gx] += 1.0
            if trk.team in self._team_grids:
                self._team_grids[trk.team][gy, gx] += 1.0

    def get_player_heatmap(self, track_id: int) -> Optional[np.ndarray]:
        """Return normalized [0, 1] smoothed heatmap for a player."""
        grid = self._player_grids.get(track_id)
        if grid is None or float(grid.max()) <= 0.0:
            return None
        return self._smooth_and_normalize(grid)

    def get_team_heatmap(self, team: TeamLabel) -> Optional[np.ndarray]:
        """Return normalized [0, 1] smoothed heatmap for Team A or Team B."""
        grid = self._team_grids.get(team)
        if grid is None or float(grid.max()) <= 0.0:
            return None
        return self._smooth_and_normalize(grid)

    def _smooth_and_normalize(self, grid: np.ndarray) -> np.ndarray:
        ksize = int(max(3, round(self.blur_sigma * 6) | 1))
        blurred = cv2.GaussianBlur(grid, (ksize, ksize), self.blur_sigma)
        max_val = float(blurred.max())
        if max_val <= 1e-8:
            return np.zeros_like(blurred)
        return (blurred / max_val).astype(np.float32)

    @staticmethod
    def render_overlay(
        pitch_canvas_bgr: np.ndarray,
        heatmap_norm: Optional[np.ndarray],
        alpha: float = 0.55,
        colormap: int = cv2.COLORMAP_JET,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Blend a normalized [0, 1] heatmap onto a pitch image (or inner pitch ROI)."""
        out = pitch_canvas_bgr.copy()
        if heatmap_norm is None or float(heatmap_norm.max()) <= 1e-6:
            return out

        if roi is not None:
            rx, ry, rw, rh = roi
        else:
            rx, ry, rw, rh = 0, 0, out.shape[1], out.shape[0]

        resized = cv2.resize(heatmap_norm, (rw, rh), interpolation=cv2.INTER_CUBIC)
        resized = np.clip(resized, 0.0, 1.0)
        heat_u8 = (resized * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, colormap)

        # Only blend where density is meaningful (> 0.08) so pitch markings stay crisp
        mask = np.clip((resized - 0.08) / 0.92, 0.0, 1.0) * alpha
        mask_3 = mask[:, :, None]
        patch = out[ry : ry + rh, rx : rx + rw].astype(np.float32)
        blended = patch * (1.0 - mask_3) + colored.astype(np.float32) * mask_3
        out[ry : ry + rh, rx : rx + rw] = np.clip(blended, 0, 255).astype(np.uint8)
        return out
