"""Settings dialog for detection thresholds, tracker options, and performance mode."""

from __future__ import annotations

from typing import Dict, Any
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)


class SettingsDialog(QDialog):
    """Modal dialog for configuring detector, tracker, and performance parameters."""

    def __init__(self, current: Dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — FootballVision AI")
        self.setMinimumWidth(380)
        self._values = dict(current)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(float(current.get("conf_threshold", 0.25)))
        form.addRow("Player/Ref Confidence:", self.spin_conf)

        self.spin_ball_conf = QDoubleSpinBox()
        self.spin_ball_conf.setRange(0.05, 0.95)
        self.spin_ball_conf.setSingleStep(0.05)
        self.spin_ball_conf.setValue(float(current.get("ball_conf_threshold", 0.15)))
        form.addRow("Ball Confidence:", self.spin_ball_conf)

        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.10, 0.90)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(float(current.get("iou_threshold", 0.45)))
        form.addRow("NMS IoU Threshold:", self.spin_iou)

        self.combo_tracker = QComboBox()
        self.combo_tracker.addItems(["bytetrack", "botsort"])
        self.combo_tracker.setCurrentText(str(current.get("tracker_algorithm", "bytetrack")))
        form.addRow("Tracker Algorithm:", self.combo_tracker)

        self.chk_reid = QCheckBox("Enable Appearance Re-ID")
        self.chk_reid.setChecked(bool(current.get("reid_enabled", False)))
        form.addRow("Re-ID:", self.chk_reid)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["accurate", "live"])
        self.combo_mode.setCurrentText(str(current.get("mode", "accurate")))
        form.addRow("Processing Mode:", self.combo_mode)

        self.spin_skip = QSpinBox()
        self.spin_skip.setRange(0, 10)
        self.spin_skip.setValue(int(current.get("frame_skip", 0)))
        form.addRow("Frame Skip (0 = none):", self.spin_skip)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("Apply")
        btn_ok.setObjectName("PrimaryButton")
        btn_ok.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

    def get_settings(self) -> Dict[str, Any]:
        return {
            "conf_threshold": self.spin_conf.value(),
            "ball_conf_threshold": self.spin_ball_conf.value(),
            "iou_threshold": self.spin_iou.value(),
            "tracker_algorithm": self.combo_tracker.currentText(),
            "reid_enabled": self.chk_reid.isChecked(),
            "mode": self.combo_mode.currentText(),
            "frame_skip": self.spin_skip.value(),
        }
