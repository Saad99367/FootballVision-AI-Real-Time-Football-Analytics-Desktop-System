"""Background QThread worker for non-blocking video decoding and analytics processing."""

from __future__ import annotations

import threading
import time
from typing import Optional, Union
from PySide6.QtCore import QThread, Signal

from core.data_models import FrameResult
from core.pipeline import FootballAnalyticsPipeline
from utils.logger import get_logger
from utils.video_utils import VideoMetadata, VideoSource

logger = get_logger("video_worker")


class VideoProcessingWorker(QThread):
    """Runs video capture and FootballAnalyticsPipeline off the Qt GUI thread."""

    frame_ready = Signal(object)       # FrameResult
    metadata_ready = Signal(object)    # VideoMetadata
    error_occurred = Signal(str)
    finished_playback = Signal()

    def __init__(
        self,
        pipeline: FootballAnalyticsPipeline,
        source: Union[str, int],
        playback_speed: float = 1.0,
        frame_skip: int = 0,
        mode: str = "accurate",  # accurate | live
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.pipeline = pipeline
        self.source = source
        self.playback_speed = max(0.1, float(playback_speed))
        self.frame_skip = max(0, int(frame_skip))
        self.mode = mode.lower()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._gui_ready_event = threading.Event()
        self._gui_ready_event.set()
        self._seek_lock = threading.Lock()
        self._pending_seek: Optional[int] = None

    def set_playback_speed(self, speed: float) -> None:
        self.playback_speed = max(0.1, float(speed))

    def set_frame_skip(self, skip: int) -> None:
        self.frame_skip = max(0, int(skip))

    def set_mode(self, mode: str) -> None:
        self.mode = mode.lower()

    def notify_gui_rendered(self) -> None:
        """Called by MainWindow after displaying a frame to prevent unbounded Qt signal queuing."""
        self._gui_ready_event.set()

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def request_seek(self, frame_index: int) -> None:
        with self._seek_lock:
            self._pending_seek = max(0, int(frame_index))

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self._gui_ready_event.set()

    def run(self) -> None:
        video = VideoSource(self.source)

        try:
            if self._stop_event.is_set():
                return
            meta = video.open()
            if self._stop_event.is_set():
                return
            self.metadata_ready.emit(meta)

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self._stop_event.wait(timeout=0.03)
                    continue

                with self._seek_lock:
                    target_seek = self._pending_seek
                    self._pending_seek = None

                if target_seek is not None and not meta.is_live:
                    if video.seek(target_seek):
                        self.pipeline.camera_motion.reset()
                        self.pipeline.ball_tracker.reset()
                        self.pipeline.possession.reset()
                        self.pipeline.pitch_mapper.reset()
                        self.pipeline.speed_distance.notify_discontinuity()

                t0 = time.perf_counter()
                ok, frame, frame_idx, ts_sec = video.read()
                if self._stop_event.is_set():
                    break
                if not ok or frame is None:
                    if meta.is_live:
                        self._stop_event.wait(timeout=0.01)
                        continue
                    break

                if self.frame_skip > 0 and (frame_idx % (self.frame_skip + 1)) != 0:
                    continue

                result: FrameResult = self.pipeline.process_frame(frame, frame_idx, ts_sec)

                # Backpressure: wait briefly for GUI to finish painting previous frame
                self._gui_ready_event.wait(timeout=0.15)
                if self._stop_event.is_set():
                    break
                self._gui_ready_event.clear()
                self.frame_ready.emit(result)

                if not meta.is_live and self.mode != "live":
                    target_dt = 1.0 / max(1.0, meta.fps * self.playback_speed)
                    elapsed = time.perf_counter() - t0
                    remaining = target_dt - elapsed
                    if remaining > 0.001:
                        self._stop_event.wait(timeout=min(remaining, 0.25))

            if not self._stop_event.is_set():
                self.finished_playback.emit()
        except Exception as exc:
            if not self._stop_event.is_set():
                logger.exception("Video processing worker error: %s", exc)
                self.error_occurred.emit(str(exc))
        finally:
            video.release()
