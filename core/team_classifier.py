"""Accurate jersey-color team classifier with torso-only cropping and live jersey color extraction."""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
from sklearn.cluster import KMeans

from core.data_models import ObjectCategory, TeamLabel, TrackedObject
from utils.logger import get_logger

logger = get_logger("team_classifier")


def _boost_display_color(bgr: Tuple[int, int, int], is_darker_team: bool) -> Tuple[int, int, int]:
    """Return a clean, high-contrast broadcast color (never muddy grey or grass-olive)."""
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    sat = max(b, g, r) - min(b, g, r)

    # Lighter team -> crisp broadcast white or pale mint/sky matching bright kits (Image 2 style)
    if not is_darker_team:
        if lum > 155 and sat < 55:
            return (248, 250, 252)  # crisp white
        # Check if yellow/lime bright jersey
        if r > 130 and g > 130 and b < 110:
            return (90, 235, 250)   # crisp bright yellow
        return (242, 248, 252)      # clean high-contrast white

    # Darker team -> crisp light-green / sky-blue / coral-red depending on dominant hue
    if r > max(b, g) + 35:
        return (80, 95, 240)        # crisp red
    if g > max(r, b) + 20:
        return (135, 230, 145)      # crisp light-green (readable against darker turf, Image 2 style)
    return (240, 175, 75)           # crisp broadcast sky-blue for dark/navy/black kits


class TeamClassifier:
    """Classifies tracked outfield players into Team A / Team B using upper-chest jersey color."""

    def __init__(
        self,
        color_space: str = "LAB",
        min_players_to_fit: int = 8,
        history_votes: int = 12,
        min_confidence: float = 0.54,
        grass_hue_min: int = 28,
        grass_hue_max: int = 95,
        grass_sat_min: int = 35,
        grass_val_min: int = 30,
        # Strictly upper-chest shirt region so dark shorts never contaminate white jerseys!
        upper_body_top_ratio: float = 0.14,
        upper_body_bottom_ratio: float = 0.42,
        upper_body_side_margin: float = 0.25,
    ) -> None:
        self.color_space = color_space.upper()
        self.min_players_to_fit = max(4, int(min_players_to_fit))
        self.history_votes = max(3, int(history_votes))
        self.min_confidence = float(min_confidence)
        self.grass_hue_min = int(grass_hue_min)
        self.grass_hue_max = int(grass_hue_max)
        self.grass_sat_min = int(grass_sat_min)
        self.grass_val_min = int(grass_val_min)
        self.upper_body_top_ratio = float(upper_body_top_ratio)
        self.upper_body_bottom_ratio = float(upper_body_bottom_ratio)
        self.upper_body_side_margin = float(upper_body_side_margin)

        self._team_centers: Optional[np.ndarray] = None  # shape (2, 3) in LAB/HSV
        self._cluster_to_team: Dict[int, TeamLabel] = {}
        self._team_display_bgr: Dict[TeamLabel, Tuple[int, int, int]] = {
            TeamLabel.TEAM_A: (215, 160, 75),
            TeamLabel.TEAM_B: (245, 248, 250),
        }

        self._calibration_samples: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
        self._refit_frames: int = 0

        self._vote_history: Dict[int, Deque[TeamLabel]] = {}
        self._cached_team: Dict[int, TeamLabel] = {}
        self._cached_conf: Dict[int, float] = {}
        self._cached_bgr: Dict[int, Tuple[int, int, int]] = {}
        self._manual_overrides: Dict[int, TeamLabel] = {}

    def reset(self) -> None:
        self._team_centers = None
        self._cluster_to_team.clear()
        self._calibration_samples.clear()
        self._refit_frames = 0
        self._vote_history.clear()
        self._cached_team.clear()
        self._cached_conf.clear()
        self._cached_bgr.clear()
        self._manual_overrides.clear()

    def set_manual_team(self, track_id: int, team: TeamLabel) -> None:
        self._manual_overrides[track_id] = team
        self._cached_team[track_id] = team
        self._cached_conf[track_id] = 1.0

    @property
    def is_fitted(self) -> bool:
        return self._team_centers is not None

    def get_team_display_colors(self) -> Dict[TeamLabel, Tuple[int, int, int]]:
        """Return visually crisp display BGR colors matching the actual detected jerseys."""
        return dict(self._team_display_bgr)

    def extract_jersey_color(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int]]]:
        """Extract dominant upper-chest jersey color in LAB/HSV space and BGR."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 10:
            return None

        ty1 = max(0, int(y1 + bh * self.upper_body_top_ratio))
        ty2 = min(h, int(y1 + bh * self.upper_body_bottom_ratio))
        tx1 = max(0, int(x1 + bw * self.upper_body_side_margin))
        tx2 = min(w, int(x2 - bw * self.upper_body_side_margin))
        if ty2 <= ty1 + 2 or tx2 <= tx1 + 2:
            return None

        crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        # Mask out green turf pixels cleanly
        grass_mask = (
            (crop_hsv[:, :, 0] >= self.grass_hue_min)
            & (crop_hsv[:, :, 0] <= self.grass_hue_max)
            & (crop_hsv[:, :, 1] >= self.grass_sat_min)
            & (crop_hsv[:, :, 2] >= self.grass_val_min)
        )
        fg_pixels_bgr = crop_bgr[~grass_mask]
        if len(fg_pixels_bgr) < 6:
            fg_pixels_bgr = crop_bgr.reshape(-1, 3)
        if len(fg_pixels_bgr) == 0:
            return None

        if len(fg_pixels_bgr) > 96:
            idx = np.linspace(0, len(fg_pixels_bgr) - 1, 96, dtype=np.int32)
            sample_bgr = fg_pixels_bgr[idx]
        else:
            sample_bgr = fg_pixels_bgr

        sample_img = sample_bgr.reshape(-1, 1, 3)
        if self.color_space == "HSV":
            sample_feat = cv2.cvtColor(sample_img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
        else:
            sample_feat = cv2.cvtColor(sample_img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)

        # Median on upper-chest grass-filtered pixels is fast, deterministic, and immune to tiny skin/number speckles
        dom_feat = np.median(sample_feat, axis=0).astype(np.float32)
        dom_bgr_arr = np.median(sample_bgr, axis=0)
        dom_bgr = (int(dom_bgr_arr[0]), int(dom_bgr_arr[1]), int(dom_bgr_arr[2]))
        return dom_feat, dom_bgr

    def fit_from_features(
        self,
        features: List[np.ndarray],
        bgrs: Optional[List[Tuple[int, int, int]]] = None,
    ) -> bool:
        """Fit 2-team K-Means centroids in LAB space, rejecting lone outlier clusters (e.g. a GK)."""
        if len(features) < max(4, min(self.min_players_to_fit, 6)):
            return False
        X = np.asarray(features, dtype=np.float32)
        bgr_arr = (
            np.asarray(bgrs, dtype=np.float32)
            if (bgrs is not None and len(bgrs) == len(features))
            else None
        )

        # Up to 2 outlier-pruning rounds so a lone goalkeeper/artifact cannot hijack a whole team cluster
        mask = np.ones(len(X), dtype=bool)
        labels = np.zeros(len(X), dtype=np.int32)
        centers = np.zeros((2, 3), dtype=np.float32)
        for _ in range(2):
            X_cur = X[mask]
            if len(X_cur) < 4:
                return False
            km = KMeans(n_clusters=2, n_init=8, random_state=42)
            cur_labels = km.fit_predict(X_cur)
            counts = np.bincount(cur_labels, minlength=2)
            min_ratio = float(counts.min()) / float(len(X_cur))
            if min_ratio < 0.15 and len(X_cur) >= 8:
                # Drop tiny outlier cluster (likely a lone GK or misdetected object) and refit
                minor_cls = int(np.argmin(counts))
                keep_idx = np.where(mask)[0][cur_labels != minor_cls]
                mask = np.zeros(len(X), dtype=bool)
                mask[keep_idx] = True
                continue
            labels = cur_labels
            centers = km.cluster_centers_.astype(np.float32)
            break
        else:
            X_cur = X[mask]
            if len(X_cur) < 4:
                return False
            km = KMeans(n_clusters=2, n_init=8, random_state=42)
            labels = km.fit_predict(X_cur)
            centers = km.cluster_centers_.astype(np.float32)

        sep = float(np.linalg.norm(centers[0] - centers[1]))
        if sep < 14.0:
            return False

        # Deterministic ordering: darker luminance = Team A, lighter luminance = Team B
        order = np.argsort(centers[:, 0])
        self._team_centers = centers
        self._cluster_to_team = {
            int(order[0]): TeamLabel.TEAM_A,
            int(order[1]): TeamLabel.TEAM_B,
        }

        if bgr_arr is not None:
            bgr_cur = bgr_arr[mask]
            for cl_idx, team_lbl in self._cluster_to_team.items():
                cl_bgr = bgr_cur[labels == cl_idx]
                if len(cl_bgr) > 0:
                    med = np.median(cl_bgr, axis=0)
                    self._team_display_bgr[team_lbl] = _boost_display_color(
                        (int(med[0]), int(med[1]), int(med[2])),
                        is_darker_team=(team_lbl == TeamLabel.TEAM_A),
                    )

        logger.info(
            "Fitted 2-team classifier on %d samples (sep=%.1f) | Team A BGR=%s, Team B BGR=%s",
            int(mask.sum()),
            sep,
            self._team_display_bgr[TeamLabel.TEAM_A],
            self._team_display_bgr[TeamLabel.TEAM_B],
        )
        return True

    def classify_tracks(
        self,
        frame_bgr: np.ndarray,
        tracks: List[TrackedObject],
    ) -> None:
        """Assign teams in-place on all TrackedObjects for the current frame."""
        player_features: List[Tuple[TrackedObject, np.ndarray, Tuple[int, int, int]]] = []
        frame_feats: List[np.ndarray] = []
        frame_bgrs: List[Tuple[int, int, int]] = []

        # Sanity check: a football match never has >2 referees on the pitch!
        # When an outfield team wears yellow jerseys (like speed.mp4), YOLO can mislabel
        # them as 'referee'; reclassify them as players so TeamClassifier separates both teams.
        ref_tracks = [t for t in tracks if t.category == ObjectCategory.REFEREE]
        if len(ref_tracks) > 2:
            for t in ref_tracks:
                t.category = ObjectCategory.PLAYER

        for trk in tracks:
            if trk.category == ObjectCategory.REFEREE:
                trk.team = TeamLabel.REFEREE
                trk.team_confidence = 1.0
                continue

            if trk.track_id in self._manual_overrides:
                trk.team = self._manual_overrides[trk.track_id]
                trk.team_confidence = 1.0
                trk.is_manual_team = True
                trk.jersey_color_bgr = self._cached_bgr.get(trk.track_id)
                continue

            if trk.category == ObjectCategory.GOALKEEPER:
                trk.team = self._cached_team.get(trk.track_id, TeamLabel.UNKNOWN)
                trk.team_confidence = self._cached_conf.get(trk.track_id, 0.0)
                continue

            # Once a track has strong majority votes, reuse cache (re-verify only rarely)
            votes = self._vote_history.get(trk.track_id)
            if (
                self.is_fitted
                and self._refit_frames >= 8
                and votes is not None
                and len(votes) >= 6
                and self._cached_conf.get(trk.track_id, 0.0) >= 0.78
            ):
                trk.team = self._cached_team[trk.track_id]
                trk.team_confidence = self._cached_conf[trk.track_id]
                trk.jersey_color_bgr = self._cached_bgr.get(trk.track_id)
                continue

            extracted = self.extract_jersey_color(frame_bgr, trk.bbox)
            if extracted is not None:
                feat, dom_bgr = extracted
                trk.jersey_color_bgr = dom_bgr
                self._cached_bgr[trk.track_id] = dom_bgr
                player_features.append((trk, feat, dom_bgr))
                frame_feats.append(feat)
                frame_bgrs.append(dom_bgr)
                if self._refit_frames < 8:
                    self._calibration_samples.append((feat, dom_bgr))

        # Fit initially once enough diverse samples exist, and refine once after 8 frames (~80-150 samples)
        if not self.is_fitted and len(self._calibration_samples) >= self.min_players_to_fit:
            feats = [s[0] for s in self._calibration_samples]
            bgrs = [s[1] for s in self._calibration_samples]
            self.fit_from_features(feats, bgrs)
        elif self.is_fitted and self._refit_frames == 7 and len(self._calibration_samples) >= 24:
            feats = [s[0] for s in self._calibration_samples[-200:]]
            bgrs = [s[1] for s in self._calibration_samples[-200:]]
            if self.fit_from_features(feats, bgrs):
                # Re-seed votes with refined centroids
                self._vote_history.clear()
                self._cached_team.clear()
                self._cached_conf.clear()

        if frame_feats:
            self._refit_frames += 1

        if not self.is_fitted:
            return

        assert self._team_centers is not None
        for trk, feat, _ in player_features:
            dists = np.linalg.norm(self._team_centers - feat[None, :], axis=1)
            nearest = int(np.argmin(dists))
            d_near = float(dists[nearest])
            d_far = float(dists[1 - nearest])
            denom = d_near + d_far
            conf = float(d_far / denom) if denom > 1e-6 else 0.5
            predicted_team = self._cluster_to_team[nearest]

            if trk.track_id not in self._vote_history:
                self._vote_history[trk.track_id] = deque(maxlen=self.history_votes)

            if conf >= self.min_confidence:
                self._vote_history[trk.track_id].append(predicted_team)

            votes = self._vote_history[trk.track_id]
            if votes:
                top_team, count = Counter(votes).most_common(1)[0]
                vote_conf = count / len(votes)
                final_conf = 0.45 * conf + 0.55 * vote_conf
                trk.team = top_team
                trk.team_confidence = float(min(1.0, final_conf))
                self._cached_team[trk.track_id] = trk.team
                self._cached_conf[trk.track_id] = trk.team_confidence
            else:
                trk.team = self._cached_team.get(trk.track_id, TeamLabel.UNKNOWN)
                trk.team_confidence = float(conf)
