"""Video capture, timestamp extraction, and writer utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union
import time
import cv2
import numpy as np

from utils.logger import get_logger

logger = get_logger("video_utils")


@dataclass
class VideoMetadata:
    """Metadata describing an open video source."""

    source: Union[str, int]
    width: int
    height: int
    fps: float
    total_frames: int
    is_live: bool

    @property
    def duration_seconds(self) -> float:
        if self.is_live or self.fps <= 0 or self.total_frames <= 0:
            return 0.0
        return float(self.total_frames) / float(self.fps)


class VideoSource:
    """Unified wrapper around local video files, webcams, and live streams."""

    def __init__(self, source: Union[str, int]) -> None:
        self.source = source
        self.is_live = isinstance(source, int) or (
            isinstance(source, str)
            and source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        )
        self._cap: Optional[cv2.VideoCapture] = None
        self._meta: Optional[VideoMetadata] = None
        self._frame_index: int = 0
        self._live_start_time: Optional[float] = None
        self._last_timestamp: float = 0.0

    def open(self) -> VideoMetadata:
        """Open the video capture device or file and read its metadata."""
        self.release()
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
            fps = 25.0
        total_frames = 0 if self.is_live else max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        self._cap = cap
        self._frame_index = 0
        self._live_start_time = time.monotonic() if self.is_live else None
        self._last_timestamp = 0.0
        self._meta = VideoMetadata(
            source=self.source,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            is_live=self.is_live,
        )
        logger.info(
            "Opened video source %s (%dx%d @ %.2f FPS, frames=%d, live=%s)",
            self.source,
            width,
            height,
            fps,
            total_frames,
            self.is_live,
        )
        return self._meta

    @property
    def metadata(self) -> Optional[VideoMetadata]:
        return self._meta

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """Read next frame with accurate source timestamp in seconds.

        For recorded files, uses source video timestamps (CAP_PROP_POS_MSEC with
        frame_index / fps monotonic fallback) rather than wall-clock inference time.
        For live streams/webcams, uses monotonic elapsed capture time.

        Returns:
            Tuple of (success, frame_bgr, frame_index, timestamp_sec).
        """
        if self._cap is None or self._meta is None:
            return False, None, self._frame_index, self._last_timestamp

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, self._frame_index, self._last_timestamp

        idx = self._frame_index
        self._frame_index += 1

        if self.is_live:
            now = time.monotonic()
            if self._live_start_time is None:
                self._live_start_time = now
            ts = now - self._live_start_time
        else:
            pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
            fallback_ts = idx / max(self._meta.fps, 1e-3)
            if np.isfinite(pos_msec) and pos_msec > 0.0:
                ts = pos_msec / 1000.0
                # Guard against corrupt container timestamps jumping backward or stalling
                if idx > 0 and ts <= self._last_timestamp:
                    ts = fallback_ts
            else:
                ts = fallback_ts

        self._last_timestamp = ts
        return True, frame, idx, ts

    def seek(self, frame_index: int) -> bool:
        """Seek to a specific frame index (recorded files only)."""
        if self._cap is None or self._meta is None or self.is_live:
            return False
        target = max(0, min(frame_index, max(0, self._meta.total_frames - 1)))
        ok = self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
        if ok:
            self._frame_index = target
            self._last_timestamp = target / max(self._meta.fps, 1e-3)
        return bool(ok)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.d or HH:MM:SS."""
    if seconds < 0 or not np.isfinite(seconds):
        seconds = 0.0
    total_sec = int(seconds)
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    tenths = int((seconds - total_sec) * 10)
    return f"{mins:02d}:{secs:02d}.{tenths}"


def create_video_writer(
    output_path: str,
    width: int,
    height: int,
    fps: float,
) -> cv2.VideoWriter:
    """Create an MP4 VideoWriter with graceful codec fallback."""
    fps = fps if fps > 1.0 else 25.0
    for codec in ("mp4v", "avc1", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not initialize VideoWriter for {output_path}")
