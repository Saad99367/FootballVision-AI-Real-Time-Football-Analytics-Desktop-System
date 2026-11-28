# FootballVision AI — Real-Time Football Analytics Desktop System

**FootballVision AI** is a production-oriented, real-time football video analytics desktop application built with **Python, PyTorch, Ultralytics YOLO11s, OpenCV, Scikit-learn, SciPy, and PySide6**.

It processes local match footage, webcams, and live RTSP/HTTP streams with **zero manual pitch calibration**, delivering broadcast-style player overlays, persistent multi-object tracking, automatic jersey-based team classification, camera-motion-compensated per-frame player speed (`km/h`) and distance (`m`), Kalman-filtered ball tracking with zoomed ROI recovery, estimated team possession, a synchronized 2× HD 2D tactical map, heatmaps, and CSV/JSON/PNG/MP4 exports.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Model Training & Validation (`notebook/football.ipynb`)](#model-training--validation-notebookfootballipynb)
3. [Real-Time Analytics Pipeline](#real-time-analytics-pipeline)
4. [Runtime Benchmarks](#runtime-benchmarks)
5. [Project Structure](#project-structure)
6. [Installation & Quick Start](#installation--quick-start)
7. [Configuration & Model Switching](#configuration--model-switching)
8. [Testing & Verification](#testing--verification)
9. [Known Limitations](#known-limitations)

---

## System Architecture

```mermaid
flowchart TD
    A[Video / Webcam / RTSP Stream<br/>utils/video_utils.py] --> B[VideoProcessingWorker QThread<br/>gui/video_worker.py]
    B --> C[FootballDetector<br/>YOLO11s PyTorch CUDA FP16 / ONNX Runtime]
    C --> D[On-Pitch Green Turf Mask Filter<br/>core/pitch_mapper.py]
    D --> E[MultiObjectTracker<br/>ByteTrack / BoT-SORT]
    E --> F[CameraMotionEstimator<br/>Shi-Tomasi + Lucas-Kanade + RANSAC]
    F --> G[AutomaticPitchMapper<br/>Perspective Height Scale + 2D Pitch Window]
    E --> H[TeamClassifier<br/>Upper-Chest LAB Clustering + Temporal Voting]
    C --> I[BallTracker<br/>2D Kalman Filter + Zoomed ROI Recovery]
    I --> J[BallPossessionAnalyzer<br/>Height-Scaled Proximity + Hysteresis]
    G --> K[SpeedDistanceEstimator<br/>Camera-Compensated Sliding Window]
    K --> L[HeatmapGenerator<br/>Team Pitch Density Grids]
    H --> M[AnnotationRenderer<br/>HD Broadcast Overlays]
    L --> N[TacticalMapRenderer<br/>840x560 Synchronized 2D Pitch]
    M --> O[PySide6 MainWindow GUI<br/>HiDPI Canvases + Live Stats + Exports]
    N --> O
    O --> P[AnalyticsExporter<br/>Bounded CSV / JSON / PNG / MP4]
```

### Architectural Highlights

- **Non-Blocking Multi-Threaded GUI**: All video decoding, GPU inference, tracking, and analytics execute inside a background `QThread` ([gui/video_worker.py](gui/video_worker.py)) with frame backpressure so the PySide6 interface stays responsive and memory remains bounded.
- **Zero-Calibration Design**: Instead of requiring manual 4-point homography clicking on every camera angle, [core/pitch_mapper.py](core/pitch_mapper.py) dynamically fits a perspective player-height gradient (`1.78 m` adult reference) and detects playable green turf boundaries automatically.
- **Resolution Independence**: Camera motion scaling, ball jump gating, player-height-relative possession thresholds, and HD overlay scaling automatically adapt across `360p`, `720p`, `1080p`, and `4K` footage.
- **Dual Model Backend**: Supports both **PyTorch `.pt`** (Ultralytics with `torch.amp.autocast` FP16 on CUDA) and **ONNX `.onnx`** (ONNX Runtime with automatic Windows CUDA DLL registration and CPU fallback), inspecting `model.names` dynamically without hardcoding class IDs.

---

## Model Training & Validation (`notebook/football.ipynb`)

The custom football detection weights (`models/best.pt`) were trained end-to-end in [notebook/football.ipynb](notebook/football.ipynb) on Kaggle GPU hardware.

### 1. Dataset & Label Cleaning Pipeline

- **Source Dataset**: [Roboflow Football Tactical Dataset v4](https://universe.roboflow.com/alfonso-secretara-tcnica/football-tactical/dataset/4) 
- **Classes (4)**: `0: ball`, `1: goalkeeper`, `2: player`, `3: referee`
- **Automated Label Normalization** (Cell 4 of `notebook/football.ipynb`):
  - The raw dataset contained a mix of 5-column bounding box labels and polygon segmentation annotations.
  - Every polygon annotation was automatically converted to axis-aligned YOLO bounding boxes `(cls, x_center, y_center, width, height)` and verified with zero invalid entries:
    - **Valid detection rows kept**: `86,362`
    - **Polygon segmentation rows converted**: `30,026`
    - **Invalid rows**: `0`
- **Dataset Split**:
  - **Training set**: `6,718` images
  - **Validation set**: `368` images (`8,748` total labeled instances)

### 2. Model & Training Configuration

| Parameter | Value |
| :--- | :--- |
| **Base Architecture** | **Ultralytics YOLO11s** (`yolo11s.pt`) |
| **Model Size (Fused)** | 100 fused layers · `9,414,348` parameters · `21.4 GFLOPs` · `19.2 MB` (`best.pt`) |
| **Hardware** | NVIDIA Tesla T4 (15 GB VRAM) · PyTorch `2.11.0+cu130` · Ultralytics `8.4.220` |
| **Epochs** | 50 epochs (completed in **1.204 hours**, ~5.2 GB VRAM) |
| **Input Resolution** | `640 × 640` |
| **Batch Size** | `16` |
| **Optimizer** | `AdamW` (`lr=0.00125`, `momentum=0.9`, `weight_decay=0.0005`) |
| **Precision & Augmentations** | AMP FP16 (`amp=True`), Mosaic (`close_mosaic=10`), Albumentations (`Blur`, `MedianBlur`, `ToGray`, `CLAHE`) |
| **Early Stopping Patience** | `10` epochs |

### 3. Validation Metrics (`best.pt` — 50 Epochs)

Evaluated on the full validation split (`368` images, `8,748` instances) on Tesla T4 (`0.2 ms` preprocess · `5.7 ms` inference · `1.7 ms` postprocess per image):

| Class | Val Images | Instances | Precision (P) | Recall (R) | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | 368 | 8,748 | **0.948** | **0.868** | **0.883** | **0.602** |
| **Player** | 368 | 7,343 | **0.982** | **0.995** | **0.990** | **0.777** |
| **Referee** | 368 | 836 | **0.970** | **0.980** | **0.988** | **0.690** |
| **Goalkeeper** | 256 | 263 | **0.976** | **0.977** | **0.983** | **0.724** |
| **Ball** | 304 | 306 | **0.864** | **0.521** | **0.570** | **0.218** |

> **Why Ball Tracking Uses Dedicated Recovery**: Because the football occupies only ~6–18 pixels in wide broadcast footage (`0.521` raw single-frame recall at `640×640`), the desktop pipeline pairs the detector with low-threshold ball gating (`0.06`), a **2D constant-velocity Kalman Filter**, and **throttled zoomed ROI crop re-detection** around the predicted ball location—lifting live 1080p match tracking continuity dramatically.

---

## Real-Time Analytics Pipeline

Each video frame flows through the 11-stage pipeline in [core/pipeline.py](core/pipeline.py):

1. **Object Detection** ([core/detector.py](core/detector.py)): Runs single-load `YOLO11s` inference on GPU (FP16 autocast for `.pt`, `CUDAExecutionProvider` for `.onnx`, automatic CPU fallback) with separate player (`0.25`) and ball (`0.06`) confidence thresholds.
2. **On-Pitch Turf Filtering** ([core/pitch_mapper.py](core/pitch_mapper.py)): Computes a fast `160×90` convex-hull green-turf mask so off-pitch coaches, cameramen, and spectators are excluded before tracking.
3. **Multi-Object Tracking** ([core/tracker.py](core/tracker.py)): Assigns persistent tracking IDs via configurable **ByteTrack** (two-stage high/low confidence Hungarian IoU association) or **BoT-SORT** (adds camera-motion-compensated box prediction + HSV appearance Re-ID).
4. **Camera Motion Compensation** ([core/camera_motion.py](core/camera_motion.py)): Masks out moving detections and runs Shi-Tomasi corners + Lucas-Kanade sparse optical flow + RANSAC affine/homography estimation at `≤480 px` width, plus HSV histogram + inlier-ratio broadcast scene-cut detection.
5. **Automatic Perspective Scale & 2D Pitch Mapping** ([core/pitch_mapper.py](core/pitch_mapper.py)): Fits a vertical player-height gradient `h(y) = a·y + b` (`1.78 m` reference) for local pixels-per-meter scaling and tracks the visible camera window smoothly across the `105 × 68 m` pitch.
6. **Team Classification** ([core/team_classifier.py](core/team_classifier.py)): Crops strictly the upper-chest shirt (`14%–42%` height) to avoid shorts contamination, removes grass pixels, fits outlier-pruned 2-cluster LAB K-Means centroids, applies temporal majority voting, and maps clusters to crisp high-contrast broadcast colors.
7. **Ball Tracking** ([core/ball_tracker.py](core/ball_tracker.py)): Tracks the ball with a camera-compensated 2D Kalman filter, motion-consistency gating scaled to video resolution, throttled zoomed ROI recovery on missed frames, and bounded short-term prediction expiry (`15` frames max).
8. **Possession Estimation** ([core/possession_analyzer.py](core/possession_analyzer.py)): Associates directly observed balls to nearby confident players using height-scaled proximity thresholds, contested-ball detection, and temporal hysteresis.
9. **Per-Frame Speed & Distance** ([core/speed_distance.py](core/speed_distance.py)): Warps each player's recent ground-contact points through the camera homography, computes velocity over a 5-frame camera-compensated window, applies EMA smoothing, stationary deadband (`< 1.0 km/h`), physiological speed capping (`36.0 km/h`), and automatic discontinuity reset on occlusions or camera cuts.
10. **Team Heatmaps** ([core/heatmap_generator.py](core/heatmap_generator.py)): Accumulates Gaussian-smoothed `105 × 68` pitch density heatmaps for Team A and Team B.
11. **Broadcast Video & 2D Tactical Rendering** ([visualization/annotations.py](visualization/annotations.py), [visualization/tactical_map.py](visualization/tactical_map.py)): Renders clean ellipses, compact ID badges, collision-checked two-line `km/h` / `m` readouts, red possession & green ball triangles, and a 2× supersampled (`840 × 560`) 2D tactical pitch.

---

## Runtime Benchmarks

Measured locally on **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** with `models/best.pt` (`YOLO11s`, CUDA FP16) on full HD **`1920×1080 @ 25 FPS`** broadcast footage (`videos/match.mp4`, 45-frame steady-state audit):

| Metric | Measured Result |
| :--- | :--- |
| **Inference Speed** | **71.2 FPS** (`cuda:0`, FP16 autocast) |
| **End-to-End Pipeline Speed** | **32.5 FPS** (`30.8 ms/frame`, faster than 25 FPS real-time) |
| **Ball Tracking Continuity** | **45 / 45 frames** observed |
| **On-Pitch Team Split** | **10 Team A vs 11 Team B** (off-pitch staff filtered out) |
| **Estimated Player Speeds** | `[13.1, 11.1, 10.9, 9.6, 9.2] km/h` (max `13.9 km/h`, zero spikes) |
| **Automated Test Suite** | **12 / 12 passed** (`0` failed, `0` warnings) |

---

## Project Structure

```text
FootballVision-AI/
├── main.py                         # Desktop application entrypoint
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore
├── configs/
│   └── settings.yaml               # Central pipeline, model, tracker & visualization config
├── notebook/
│   └── football.ipynb              # Dataset cleaning & YOLO11s Kaggle training notebook
├── models/
│   └── best.pt                     # Custom-trained YOLO11s weights (19.2 MB)
├── assets/
│   └── styles.qss                  # Dark broadcast-analytics PySide6 stylesheet
├── core/
│   ├── data_models.py              # Shared FrameResult, TrackedObject, BallState dataclasses
│   ├── detector.py                 # PyTorch (Ultralytics) & ONNX Runtime detector + ROI ball crop
│   ├── tracker.py                  # Standalone ByteTrack & BoT-SORT trackers
│   ├── team_classifier.py          # Upper-chest LAB jersey K-Means + voting + outlier pruning
│   ├── camera_motion.py            # Shi-Tomasi + Lucas-Kanade + RANSAC + scene-cut detection
│   ├── pitch_mapper.py             # Automatic green-turf filter, perspective scale & 2D mapper
│   ├── ball_tracker.py             # 2D Kalman filter ball tracker + short-gap interpolation
│   ├── possession_analyzer.py      # Height-scaled proximity & hysteresis possession estimator
│   ├── speed_distance.py           # Camera-compensated per-frame speed & distance estimator
│   ├── heatmap_generator.py        # Team & player 2D pitch density heatmaps
│   └── pipeline.py                 # Unified 11-stage real-time analytics pipeline
├── visualization/
│   ├── annotations.py              # Clean HD broadcast video overlay renderer
│   ├── pitch_renderer.py           # Cached top-down FIFA pitch canvas
│   └── tactical_map.py             # 2x supersampled (840x560) 2D tactical map renderer
├── gui/
│   ├── main_window.py              # Streamlined HiDPI PySide6 desktop GUI
│   ├── video_worker.py             # Non-blocking QThread worker with backpressure & fast stop
│   └── settings_dialog.py          # Runtime thresholds, tracker, Re-ID & frame-skip settings
├── utils/
│   ├── geometry.py                 # Bounding box, IoU, NMS & EMA helpers
│   ├── video_utils.py              # Unified file/webcam/stream capture & source timestamps
│   ├── exporters.py                # Bounded-memory CSV, JSON, PNG heatmap & MP4 exporters
│   └── logger.py                   # Structured console + file logging
├── tests/
│   ├── test_core_modules.py        # Unit tests (ground-truth speed, pan immunity, tracking, etc.)
│   └── test_pipeline_and_exports.py# End-to-end model, timestamp & export integration tests
├── videos/                         # Local match footage
└── outputs/                        # Exported CSVs, JSON summaries, PNG heatmaps & MP4 videos
```

---

## Installation & Quick Start

### Using Conda (Recommended)

```bash
conda activate AI
pip install -r requirements.txt
python main.py
```

### Desktop Controls

- **Top Toolbar**: `Open Video` · `Webcam` · `Export` (CSVs + JSON) · `Settings`
- **File / Export Menus**: Open RTSP/HTTP Live Stream, switch `.pt` / `.onnx` weights at runtime, export Team Heatmap PNGs, or record Annotated / Tactical / Combined MP4 videos.
- **Playback Bar**: `Play / Pause` · `Stop` (instant thread shutdown & full UI reset) · Speed (`0.5x–2.0x`) · Seek Slider · Quick Overlay Toggles (`Overlay`, `Speed`, `Boxes`, `Trails`, `Heatmap`).

---

## Configuration & Model Switching

All runtime parameters are centralized in [configs/settings.yaml](configs/settings.yaml):

- **Weights**: Set `model.weights_path` to either `models/best.pt` (PyTorch Ultralytics CUDA FP16) or `models/best.onnx` (ONNX Runtime `CUDAExecutionProvider` / `CPUExecutionProvider`), or switch live via **File → Select YOLO Weights**.
- **Tracker**: Switch between `bytetrack` (fastest) and `botsort` (camera-motion + optional Re-ID appearance matching) in `configs/settings.yaml` or **Tools → Settings**.
- **Speed & Thresholds**: Adjust player confidence (`0.25`), ball confidence (`0.06`), speed smoothing window (`5` frames), and `frame_skip` for slower CPUs.

---

## Testing & Verification

Run the full unit and end-to-end integration test suite:

```bash
conda activate AI
pytest -v
```

Coverage includes:
- Dynamic `model.names` class-to-category mapping and metadata fallback
- Bounding box geometry, IoU, and class-agnostic NMS
- Automatic perspective player-height scale and off-pitch coach/crowd filtering
- Synthetic ground-truth speed accuracy (`18.0 km/h` target) + `0.0 km/h` camera-pan immunity + broadcast scene-cut reset
- Upper-chest jersey team classification, referee handling, and manual override
- Ball Kalman prediction expiry and offline short-gap interpolation
- Possession thresholds, hysteresis, and contested possession handling
- Tracker ID persistence and stale track cleanup
- Camera motion estimation and scene-cut detection
- Monotonic source video timestamps, bounded-memory CSV/JSON/PNG/MP4 exports, and live end-to-end model inference.

---

## Known Limitations

- **Approximate Perspective Scale**: Without per-frame stadium camera homography or keypoint calibration, player speeds (`km/h`) and 2D pitch coordinates are perspective-calibrated estimates derived from adult player height (`1.78 m`) and green-turf geometry—accurate for live match analytics, though not optical-tracking-grade survey measurements.
- **Airborne Ball Projection**: High lofted balls projected onto a 2D pitch plane are approximate until the ball returns near ground level.
- **Small / Occluded Ball Recall**: Raw single-frame ball validation recall is `0.521` at `640×640`; Kalman prediction and ROI crop recovery bridge short gaps, while very long occlusions intentionally drop the ball marker rather than drifting indefinitely.
- **Possession Estimates**: Possession percentages reflect proximity- and continuity-based estimates on directly observed ball frames.
