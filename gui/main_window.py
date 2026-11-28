"""Clean, fast, overlap-free PySide6 desktop window for FootballVision AI."""

from __future__ import annotations

import os
from typing import Optional, Union
import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QAction, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.data_models import FrameResult, TeamLabel
from core.pipeline import FootballAnalyticsPipeline
from gui.settings_dialog import SettingsDialog
from gui.video_worker import VideoProcessingWorker
from utils.video_utils import VideoMetadata, format_timestamp


def _bgr_to_qpixmap(frame_bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class _AspectCanvas(QWidget):
    """HiDPI-sharp aspect-ratio-preserving canvas that never causes layout overlaps."""

    def __init__(self, placeholder: str = "", parent=None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._placeholder = placeholder
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(200, 140)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    def set_frame_bgr(self, frame_bgr: np.ndarray) -> None:
        self._pixmap = _bgr_to_qpixmap(frame_bgr)
        self.update()

    def clear_frame(self, placeholder: Optional[str] = None) -> None:
        if placeholder is not None:
            self._placeholder = placeholder
        self._pixmap = None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), Qt.black)
        if self._pixmap is None or self._pixmap.isNull():
            if self._placeholder:
                painter.setPen(Qt.lightGray)
                painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            painter.end()
            return

        dpr = max(1.0, float(self.devicePixelRatioF()))
        target_w = int(round(self.width() * dpr))
        target_h = int(round(self.height() * dpr))
        scaled = self._pixmap.scaled(
            target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        scaled.setDevicePixelRatio(dpr)
        disp_w = int(round(scaled.width() / dpr))
        disp_h = int(round(scaled.height() / dpr))
        x = (self.width() - disp_w) // 2
        y = (self.height() - disp_h) // 2
        painter.drawPixmap(QRect(x, y, disp_w, disp_h), scaled)
        painter.end()


class MainWindow(QMainWindow):
    """Streamlined FootballVision AI desktop window (zero manual calibration required)."""

    def __init__(self, config_path: str = "configs/settings.yaml") -> None:
        super().__init__()
        self.setWindowTitle("FootballVision AI")
        self.resize(1280, 740)

        self.pipeline = FootballAnalyticsPipeline(config_path=config_path)
        self._worker: Optional[VideoProcessingWorker] = None
        self._source: Optional[Union[str, int]] = None
        self._video_meta: Optional[VideoMetadata] = None
        self._last_result: Optional[FrameResult] = None
        self._show_annotated: bool = True
        self._is_seeking: bool = False
        self._playback_speed: float = 1.0
        self._frame_skip: int = int(
            self.pipeline.config.get("performance", {}).get("frame_skip", 0)
        )
        self._mode: str = str(
            self.pipeline.config.get("performance", {}).get("mode", "accurate")
        )

        self._build_menu_and_toolbar()
        self._build_layout()
        self._update_status_bar()

    def _build_menu_and_toolbar(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("Open Video File...", self._on_open_video)
        file_menu.addAction("Open Webcam...", self._on_open_webcam)
        file_menu.addAction("Open Live Stream (RTSP/HTTP)...", self._on_open_stream)
        file_menu.addSeparator()
        file_menu.addAction("Select YOLO Weights (.onnx / .pt)...", self._on_select_weights)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close)

        export_menu = self.menuBar().addMenu("&Export")
        export_menu.addAction("Export CSVs && Match Summary JSON...", self._on_export_data)
        export_menu.addAction("Export Team Heatmaps (PNG)...", self._on_export_heatmaps)
        self._act_record = QAction("Record MP4 Video", self)
        self._act_record.setCheckable(True)
        self._act_record.triggered.connect(self._on_toggle_video_recording)
        export_menu.addAction(self._act_record)

        tools_menu = self.menuBar().addMenu("&Tools")
        tools_menu.addAction("Settings...", self._on_open_settings)

        # Clean, minimal top toolbar
        tb = QToolBar("Controls", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        btn_video = QPushButton("Open Video")
        btn_video.setObjectName("PrimaryButton")
        btn_video.clicked.connect(self._on_open_video)
        tb.addWidget(btn_video)

        btn_cam = QPushButton("Webcam")
        btn_cam.clicked.connect(self._on_open_webcam)
        tb.addWidget(btn_cam)

        tb.addSeparator()

        btn_export = QPushButton("Export")
        btn_export.clicked.connect(self._on_export_data)
        tb.addWidget(btn_export)

        btn_settings = QPushButton("Settings")
        btn_settings.clicked.connect(self._on_open_settings)
        tb.addWidget(btn_settings)

    def _build_layout(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # === LEFT PANEL: Video + Clean Playback Bar ===
        left_widget = QWidget()
        left_lay = QVBoxLayout(left_widget)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)

        self.video_canvas = _AspectCanvas(
            "Click 'Open Video' or 'Webcam' to start analysis"
        )
        left_lay.addWidget(self.video_canvas, 1)

        # Seek bar
        seek_row = QHBoxLayout()
        seek_row.setSpacing(8)
        self.lbl_time_cur = QLabel("00:00")
        self.lbl_time_cur.setMinimumWidth(52)
        self.slider_seek = QSlider(Qt.Horizontal)
        self.slider_seek.setRange(0, 0)
        self.slider_seek.sliderPressed.connect(self._on_seek_pressed)
        self.slider_seek.sliderReleased.connect(self._on_seek_released)
        self.lbl_time_tot = QLabel("00:00")
        self.lbl_time_tot.setMinimumWidth(52)
        seek_row.addWidget(self.lbl_time_cur)
        seek_row.addWidget(self.slider_seek, 1)
        seek_row.addWidget(self.lbl_time_tot)
        left_lay.addLayout(seek_row)

        # Playback & overlay controls
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        self.btn_play_pause = QPushButton("Play")
        self.btn_play_pause.setObjectName("PrimaryButton")
        self.btn_play_pause.setMinimumWidth(78)
        self.btn_play_pause.clicked.connect(self._on_play_pause)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setMinimumWidth(68)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.5x", "1.0x", "1.5x", "2.0x"])
        self.combo_speed.setCurrentText("1.0x")
        self.combo_speed.currentTextChanged.connect(self._on_speed_changed)

        self.chk_annotated = QCheckBox("Overlay")
        self.chk_annotated.setChecked(True)
        self.chk_annotated.toggled.connect(self._on_toggle_annotated)

        self.chk_speed = QCheckBox("Speed")
        self.chk_speed.setChecked(self.pipeline.annotation_renderer.show_speed_distance)
        self.chk_speed.toggled.connect(
            lambda v: self.pipeline.set_visualization_flags(show_speed_distance=v)
        )

        self.chk_bboxes = QCheckBox("Boxes")
        self.chk_bboxes.setChecked(self.pipeline.annotation_renderer.show_bboxes)
        self.chk_bboxes.toggled.connect(
            lambda v: self.pipeline.set_visualization_flags(show_bboxes=v)
        )

        self.chk_trails = QCheckBox("Trails")
        self.chk_trails.setChecked(self.pipeline.annotation_renderer.show_trails)
        self.chk_trails.toggled.connect(
            lambda v: self.pipeline.set_visualization_flags(show_trails=v)
        )

        self.chk_heatmaps = QCheckBox("Heatmap")
        self.chk_heatmaps.setChecked(self.pipeline.tactical_map_renderer.show_heatmaps)
        self.chk_heatmaps.toggled.connect(
            lambda v: self.pipeline.set_visualization_flags(show_heatmaps=v)
        )

        for w in (
            self.btn_play_pause,
            self.btn_stop,
            self.combo_speed,
            self.chk_annotated,
            self.chk_speed,
            self.chk_bboxes,
            self.chk_trails,
            self.chk_heatmaps,
        ):
            ctrl_row.addWidget(w)
        ctrl_row.addStretch(1)
        left_lay.addLayout(ctrl_row)

        splitter.addWidget(left_widget)

        # === RIGHT PANEL: 2D Tactical Map + Possession + Live Stats ===
        right_widget = QWidget()
        right_widget.setMinimumWidth(340)
        right_lay = QVBoxLayout(right_widget)
        right_lay.setContentsMargins(6, 0, 0, 0)
        right_lay.setSpacing(8)

        # 1. 2D Tactical Map
        map_group = QGroupBox("2D Tactical Map")
        map_lay = QVBoxLayout(map_group)
        map_lay.setContentsMargins(6, 10, 6, 6)
        self.tactical_canvas = _AspectCanvas()
        self.tactical_canvas.setMinimumSize(310, 210)
        map_lay.addWidget(self.tactical_canvas, 1)
        right_lay.addWidget(map_group, 3)

        # 2. Possession Bar
        poss_group = QGroupBox("Possession (Est.)")
        poss_lay = QVBoxLayout(poss_group)
        poss_lay.setContentsMargins(8, 10, 8, 8)
        poss_lay.setSpacing(5)
        self.lbl_poss_text = QLabel("Team A: 0%  |  Team B: 0%")
        self.bar_poss = QProgressBar()
        self.bar_poss.setRange(0, 100)
        self.bar_poss.setValue(50)
        self.bar_poss.setFormat("A %p%")
        poss_lay.addWidget(self.lbl_poss_text)
        poss_lay.addWidget(self.bar_poss)
        right_lay.addWidget(poss_group, 0)

        # 3. Clean 2x2 Summary Stats
        stats_group = QGroupBox("Live Stats")
        stats_grid = QGridLayout(stats_group)
        stats_grid.setContentsMargins(8, 10, 8, 8)
        stats_grid.setHorizontalSpacing(8)
        stats_grid.setVerticalSpacing(6)

        self.lbl_stat_players = self._make_stat_cell(stats_grid, 0, 0, "PLAYERS", "0")
        self.lbl_stat_fps = self._make_stat_cell(stats_grid, 0, 1, "FPS", "0.0")
        self.lbl_stat_speed = self._make_stat_cell(stats_grid, 1, 0, "MAX SPEED", "0.0 km/h")
        self.lbl_stat_ball = self._make_stat_cell(stats_grid, 1, 1, "BALL", "Searching")
        right_lay.addWidget(stats_group, 0)
        right_lay.addStretch(1)

        splitter.addWidget(right_widget)
        splitter.setSizes([900, 360])
        outer.addWidget(splitter, 1)

        self.tactical_canvas.set_frame_bgr(self.pipeline.pitch_renderer.render_base_pitch())

    @staticmethod
    def _make_stat_cell(grid: QGridLayout, row: int, col: int, title: str, initial: str) -> QLabel:
        frame = QFrame()
        frame.setObjectName("CardFrame")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("KpiTitle")
        v = QLabel(initial)
        v.setObjectName("KpiValue")
        lay.addWidget(t)
        lay.addWidget(v)
        grid.addWidget(frame, row, col)
        return v

    def _update_status_bar(self) -> None:
        info = self.pipeline.detector.model_info
        if info is not None:
            self.statusBar().showMessage(
                f"{os.path.basename(info.weights_path)} ({info.provider})  |  "
                f"Tracker: {self.pipeline.tracker.algorithm.upper()}"
            )
        else:
            self.statusBar().showMessage("No model loaded - File -> Select YOLO Weights")

    # --- Source Selection ---
    def _on_open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Football Video",
            "videos" if os.path.isdir("videos") else "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if path:
            self._set_source(path)

    def _on_open_webcam(self) -> None:
        idx, ok = QInputDialog.getInt(self, "Open Webcam", "Camera Index:", 0, 0, 10, 1)
        if ok:
            self._set_source(idx)

    def _on_open_stream(self) -> None:
        url, ok = QInputDialog.getText(
            self, "Open Live Stream", "Stream URL (rtsp:// or http://):"
        )
        if ok and url.strip():
            self._set_source(url.strip())

    def _set_source(self, source: Union[str, int]) -> None:
        self._on_stop()
        self._source = source
        self.pipeline.reset_session()
        self._start_worker()

    def _on_select_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO Weights",
            "models" if os.path.isdir("models") else "",
            "YOLO Models (*.onnx *.pt);;All Files (*)",
        )
        if not path:
            return
        try:
            self.pipeline.load_model(path)
            self._update_status_bar()
        except Exception as exc:
            QMessageBox.critical(self, "Model Load Failed", str(exc))

    # --- Playback Controls ---
    def _on_play_pause(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            if self._worker.is_paused():
                self._worker.resume()
                self.btn_play_pause.setText("Pause")
            else:
                self._worker.pause()
                self.btn_play_pause.setText("Resume")
            return
        if self._source is None:
            self._on_open_video()
            return
        self._start_worker()

    def _start_worker(self) -> None:
        if self._source is None:
            return
        if self.pipeline.detector.model_info is None:
            QMessageBox.warning(self, "No Model", "Please select a YOLO model (.onnx or .pt).")
            return

        self._worker = VideoProcessingWorker(
            pipeline=self.pipeline,
            source=self._source,
            playback_speed=self._playback_speed,
            frame_skip=self._frame_skip,
            mode=self._mode,
            parent=self,
        )
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.metadata_ready.connect(self._on_metadata_ready)
        self._worker.error_occurred.connect(self._on_worker_error)
        self._worker.finished_playback.connect(self._on_worker_finished)
        self._worker.start()

        self.btn_play_pause.setText("Pause")
        self.btn_stop.setEnabled(True)

    def _on_stop(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            # Disconnect signals first so any queued frames cannot overwrite the stopped UI
            for sig, slot in (
                (worker.frame_ready, self._on_frame_ready),
                (worker.metadata_ready, self._on_metadata_ready),
                (worker.error_occurred, self._on_worker_error),
                (worker.finished_playback, self._on_worker_finished),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            worker.stop()
            worker.wait(3000)
            worker.deleteLater()

        self.pipeline.exporter.close_video_writers()
        self.pipeline.reset_session()
        self._last_result = None
        self._act_record.setChecked(False)

        # Reset playback controls, canvases, seek bar, and live stats cleanly
        self.btn_play_pause.setText("Play")
        self.btn_stop.setEnabled(False)
        self.slider_seek.setValue(0)
        self.lbl_time_cur.setText("00:00")
        self.video_canvas.clear_frame("Stopped - Click Play to restart or Open Video")
        self.tactical_canvas.set_frame_bgr(self.pipeline.pitch_renderer.render_base_pitch())
        self.lbl_poss_text.setText("Team A: 0%  |  Team B: 0%")
        self.bar_poss.setValue(50)
        self.bar_poss.setFormat("A 0% / B 0%")
        self.lbl_stat_players.setText("0")
        self.lbl_stat_fps.setText("0.0")
        self.lbl_stat_speed.setText("0.0 km/h")
        self.lbl_stat_ball.setText("Stopped")
        self.statusBar().showMessage("Stopped.", 3000)

    def _on_speed_changed(self, text: str) -> None:
        try:
            self._playback_speed = float(text.replace("x", ""))
            if self._worker is not None:
                self._worker.set_playback_speed(self._playback_speed)
        except ValueError:
            pass

    def _on_seek_pressed(self) -> None:
        self._is_seeking = True

    def _on_seek_released(self) -> None:
        self._is_seeking = False
        if self._worker is not None and self._video_meta is not None and not self._video_meta.is_live:
            self._worker.request_seek(self.slider_seek.value())

    def _on_toggle_annotated(self, checked: bool) -> None:
        self._show_annotated = checked
        if self._last_result is not None:
            self._render_video_canvas(self._last_result)

    # --- Settings & Exports ---
    def _on_open_settings(self) -> None:
        current = {
            "conf_threshold": self.pipeline.detector.conf_threshold,
            "ball_conf_threshold": self.pipeline.detector.ball_conf_threshold,
            "iou_threshold": self.pipeline.detector.iou_threshold,
            "tracker_algorithm": self.pipeline.tracker.algorithm,
            "reid_enabled": self.pipeline.tracker.reid_enabled,
            "mode": self._mode,
            "frame_skip": self._frame_skip,
        }
        dlg = SettingsDialog(current, parent=self)
        if dlg.exec() == SettingsDialog.Accepted:
            vals = dlg.get_settings()
            self.pipeline.detector.set_thresholds(
                conf_threshold=vals["conf_threshold"],
                ball_conf_threshold=vals["ball_conf_threshold"],
                iou_threshold=vals["iou_threshold"],
            )
            self.pipeline.ball_tracker.min_confidence = vals["ball_conf_threshold"]
            self.pipeline.set_tracker_algorithm(
                vals["tracker_algorithm"], reid_enabled=vals["reid_enabled"]
            )
            self._mode = vals["mode"]
            self._frame_skip = vals["frame_skip"]
            if self._worker is not None:
                self._worker.set_mode(self._mode)
                self._worker.set_frame_skip(self._frame_skip)
            self._update_status_bar()

    def _on_export_data(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory", "outputs")
        if not out_dir:
            return
        try:
            p_frame = self.pipeline.exporter.export_frame_tracking_csv(
                os.path.join(out_dir, "frame_tracking.csv")
            )
            p_stats = self.pipeline.exporter.export_player_stats_csv(
                os.path.join(out_dir, "player_stats.csv")
            )
            p_json = self.pipeline.exporter.export_match_summary_json(
                os.path.join(out_dir, "match_summary.json")
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Exported:\n• {p_frame}\n• {p_stats}\n• {p_json}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_heatmaps(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "Select Heatmap Directory", "outputs")
        if not out_dir:
            return
        base = self.pipeline.pitch_renderer.render_base_pitch()
        roi = self.pipeline.pitch_renderer.get_pitch_roi()
        exported = []
        for team, fname in (
            (TeamLabel.TEAM_A, "heatmap_team_a.png"),
            (TeamLabel.TEAM_B, "heatmap_team_b.png"),
        ):
            hm = self.pipeline.heatmap_generator.get_team_heatmap(team)
            if hm is not None:
                img = self.pipeline.heatmap_generator.render_overlay(base, hm, roi=roi)
                exported.append(
                    self.pipeline.exporter.export_heatmap_png(img, os.path.join(out_dir, fname))
                )
        if exported:
            QMessageBox.information(self, "Heatmaps Exported", "\n".join(exported))
        else:
            QMessageBox.warning(self, "No Heatmaps Yet", "Run playback first to generate heatmaps.")

    def _on_toggle_video_recording(self, checked: bool) -> None:
        if not checked:
            self.pipeline.exporter.close_video_writers()
            self.statusBar().showMessage("Stopped MP4 recording.", 4000)
            return
        if self._video_meta is None:
            self._act_record.setChecked(False)
            QMessageBox.information(self, "No Video", "Start a video source before recording.")
            return
        try:
            self.pipeline.exporter.start_video_recording(
                fps=self._video_meta.fps,
                video_size=(self._video_meta.width, self._video_meta.height),
                tactical_size=(
                    self.pipeline.pitch_renderer.width_px,
                    self.pipeline.pitch_renderer.height_px,
                ),
                record_annotated=True,
                record_tactical=True,
                record_combined=True,
            )
            self.statusBar().showMessage(
                f"Recording MP4 outputs to {self.pipeline.exporter.output_dir}", 5000
            )
        except Exception as exc:
            self._act_record.setChecked(False)
            QMessageBox.critical(self, "Recording Error", str(exc))

    # --- Worker Signal Handlers ---
    def _on_metadata_ready(self, meta: VideoMetadata) -> None:
        self._video_meta = meta
        self.slider_seek.setEnabled(not meta.is_live and meta.total_frames > 0)
        self.slider_seek.setRange(0, max(0, meta.total_frames - 1))
        self.lbl_time_tot.setText(
            "LIVE" if meta.is_live else format_timestamp(meta.duration_seconds)
        )

    def _on_frame_ready(self, result: FrameResult) -> None:
        if self._worker is None:
            return
        try:
            self._last_result = result
            self._render_video_canvas(result)
            if result.tactical_map_frame is not None:
                self.tactical_canvas.set_frame_bgr(result.tactical_map_frame)

            if not self._is_seeking and self._video_meta and not self._video_meta.is_live:
                self.slider_seek.setValue(result.frame_index)
            self.lbl_time_cur.setText(format_timestamp(result.timestamp_sec))

            p = result.possession
            self.lbl_poss_text.setText(
                f"Team A: {p.team_a_pct:.0f}%  |  Team B: {p.team_b_pct:.0f}%"
            )
            total_pct = p.team_a_pct + p.team_b_pct
            if total_pct > 0.1:
                self.bar_poss.setValue(int(round(p.team_a_pct / total_pct * 100)))
                self.bar_poss.setFormat(f"A {p.team_a_pct:.0f}% / B {p.team_b_pct:.0f}%")

            self.lbl_stat_players.setText(str(result.tracked_player_count))
            self.lbl_stat_fps.setText(f"{result.end_to_end_fps:.1f}")
            self.lbl_stat_speed.setText(f"{result.max_player_speed_kmh:.1f} km/h")
            if result.ball.is_valid:
                ball_txt = (
                    "Detected" if result.ball.frames_since_observed == 0 else "Predicted"
                )
            else:
                ball_txt = "Lost"
            self.lbl_stat_ball.setText(ball_txt)
        finally:
            if self._worker is not None:
                self._worker.notify_gui_rendered()

    def _render_video_canvas(self, result: FrameResult) -> None:
        img = (
            result.annotated_frame
            if (self._show_annotated and result.annotated_frame is not None)
            else result.original_frame
        )
        self.video_canvas.set_frame_bgr(img)

    def _on_worker_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Processing Error", msg)
        self._on_stop()

    def _on_worker_finished(self) -> None:
        self.btn_play_pause.setText("Play")
        self.btn_stop.setEnabled(False)
        self.statusBar().showMessage("Playback finished.", 4000)

    def closeEvent(self, event) -> None:
        self._on_stop()
        super().closeEvent(event)
