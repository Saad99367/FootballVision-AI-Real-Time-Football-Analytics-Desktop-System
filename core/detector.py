"""ONNX Runtime & Ultralytics YOLO object detector for FootballVision AI.

Primary engine uses the user's custom-trained ONNX model (models/best.onnx)
via ONNX Runtime with automatic CUDAExecutionProvider / CPUExecutionProvider
selection, metadata inspection, letterboxing, coordinate rescaling, and
automatic NMS detection. Also supports .pt weights via Ultralytics when selected.
"""

from __future__ import annotations

import ast
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from core.data_models import Detection, ObjectCategory
from utils.geometry import clip_bbox, nms_boxes
from utils.logger import get_logger

logger = get_logger("detector")

_CUDA_DLLS_REGISTERED = False


def _register_cuda_dll_directories() -> None:
    """Register PyTorch/NVIDIA CUDA & cuDNN DLL directories on Windows so ONNX Runtime CUDA loads cleanly."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED or os.name != "nt":
        return
    _CUDA_DLLS_REGISTERED = True

    try:
        import torch  # noqa: F401 — loads bundled CUDA/cuDNN runtime into process

        torch_dir = os.path.dirname(torch.__file__)
        site_pkgs = os.path.dirname(torch_dir)
        candidates = [os.path.join(torch_dir, "lib")]
        candidates += glob.glob(os.path.join(site_pkgs, "nvidia", "*", "bin"))
        candidates += glob.glob(os.path.join(site_pkgs, "nvidia", "*", "lib"))

        current_path = os.environ.get("PATH", "")
        for d in candidates:
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
                if d not in current_path:
                    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


def map_class_name_to_category(name: str) -> ObjectCategory:
    """Dynamically map a model class name to a canonical ObjectCategory."""
    norm = name.strip().lower().replace("-", "_").replace(" ", "_")
    if "goalkeeper" in norm or norm in ("gk", "keeper", "goalie"):
        return ObjectCategory.GOALKEEPER
    if "referee" in norm or norm in ("ref", "official", "linesman"):
        return ObjectCategory.REFEREE
    if "player" in norm or norm in ("person", "footballer", "athlete"):
        return ObjectCategory.PLAYER
    if "ball" in norm:
        return ObjectCategory.BALL
    return ObjectCategory.UNKNOWN


def parse_class_names_metadata(
    raw_names: Optional[str],
    fallback_mapping: Optional[Dict[int, str]] = None,
) -> Dict[int, str]:
    """Parse class names from ONNX metadata string or fall back to config mapping."""
    if raw_names:
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {i: str(v) for i, v in enumerate(parsed)}
        except (ValueError, SyntaxError):
            logger.warning("Could not parse ONNX class names metadata: %s", raw_names)
    if fallback_mapping:
        return {int(k): str(v) for k, v in fallback_mapping.items()}
    return {}


@dataclass
class ModelInfo:
    """Inspected metadata of the loaded detection model."""

    weights_path: str
    backend: str
    provider: str
    input_size: Tuple[int, int]  # (height, width)
    dynamic_input: bool
    has_embedded_nms: bool
    class_names: Dict[int, str]
    category_map: Dict[int, ObjectCategory]


class FootballDetector:
    """Custom YOLO detector supporting ONNX Runtime (primary) and Ultralytics (.pt)."""

    def __init__(
        self,
        weights_path: str = "models/best.onnx",
        backend: str = "auto",
        device: str = "auto",
        fp16: bool = True,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        ball_conf_threshold: float = 0.15,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        fallback_class_mapping: Optional[Dict[int, str]] = None,
    ) -> None:
        self.weights_path = weights_path
        self.requested_backend = backend.lower()
        self.requested_device = device.lower()
        self.fp16 = fp16
        self.requested_imgsz = imgsz
        self.conf_threshold = float(conf_threshold)
        self.ball_conf_threshold = float(ball_conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_detections = int(max_detections)
        self.fallback_class_mapping = fallback_class_mapping or {
            0: "ball",
            1: "goalkeeper",
            2: "player",
            3: "referee",
        }

        self._ort_session = None
        self._ort_input_name: str = "images"
        self._ort_input_dtype = np.float32
        self._ultralytics_model = None
        self._use_half_pt: bool = False
        self._pt_device: str = "cpu"
        self.model_info: Optional[ModelInfo] = None

        if weights_path and os.path.exists(weights_path):
            self.load_model(weights_path)

    def load_model(self, weights_path: str) -> ModelInfo:
        """Load the ONNX or PyTorch YOLO model once and inspect its metadata."""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found: {weights_path}")

        self.weights_path = weights_path
        ext = os.path.splitext(weights_path)[1].lower()
        self._ort_session = None
        self._ultralytics_model = None

        if ext == ".onnx" and self.requested_backend in ("auto", "onnxruntime"):
            self.model_info = self._load_onnx_runtime(weights_path)
        else:
            self.model_info = self._load_ultralytics(weights_path)

        logger.info(
            "Loaded model %s via %s (%s) | input=%s | embedded_nms=%s | classes=%s",
            self.model_info.weights_path,
            self.model_info.backend,
            self.model_info.provider,
            self.model_info.input_size,
            self.model_info.has_embedded_nms,
            self.model_info.class_names,
        )
        return self.model_info

    def _load_onnx_runtime(self, weights_path: str) -> ModelInfo:
        """Initialize ONNX Runtime session with CUDA->CPU provider selection and GPU tuning."""
        if self.requested_device != "cpu":
            _register_cuda_dll_directories()

        import onnxruntime as ort

        if self.requested_device != "cpu" and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        available = ort.get_available_providers()
        providers: List[object] = []
        if self.requested_device != "cpu" and "CUDAExecutionProvider" in available:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": "1",
                    },
                )
            )
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(
            weights_path, sess_options=sess_opts, providers=providers
        )
        active_providers = session.get_providers()
        active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"

        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        self._ort_session = session
        self._ort_input_name = inp.name
        self._ort_input_dtype = (
            np.float16 if "float16" in str(inp.type).lower() else np.float32
        )

        # Inspect input dimensions
        shape = inp.shape
        dynamic_input = any(not isinstance(d, int) or d <= 0 for d in shape[2:4])
        if not dynamic_input and len(shape) == 4:
            input_h, input_w = int(shape[2]), int(shape[3])
        else:
            size = self.requested_imgsz if self.requested_imgsz > 0 else 640
            input_h, input_w = size, size

        # Warm up GPU kernels once at load time so first video frame does not stall
        if active_provider == "CUDAExecutionProvider":
            try:
                dummy = np.zeros((1, 3, input_h, input_w), dtype=self._ort_input_dtype)
                session.run(None, {self._ort_input_name: dummy})
            except Exception:
                pass

        # Inspect custom metadata for class names and imgsz
        meta_map = session.get_modelmeta().custom_metadata_map or {}
        class_names = parse_class_names_metadata(
            meta_map.get("names"), self.fallback_class_mapping
        )

        if dynamic_input and "imgsz" in meta_map and self.requested_imgsz <= 0:
            try:
                parsed_sz = ast.literal_eval(meta_map["imgsz"])
                if isinstance(parsed_sz, (list, tuple)) and len(parsed_sz) == 2:
                    input_h, input_w = int(parsed_sz[0]), int(parsed_sz[1])
            except (ValueError, SyntaxError):
                pass

        # Detect whether NMS is already embedded in the ONNX export
        out_shape = out.shape
        has_embedded_nms = (
            len(out_shape) == 3
            and isinstance(out_shape[2], int)
            and out_shape[2] == 6
            and (not isinstance(out_shape[1], int) or out_shape[1] <= 300)
        )

        category_map = {
            cid: map_class_name_to_category(cname)
            for cid, cname in class_names.items()
        }
        return ModelInfo(
            weights_path=weights_path,
            backend="onnxruntime",
            provider=active_provider,
            input_size=(input_h, input_w),
            dynamic_input=dynamic_input,
            has_embedded_nms=has_embedded_nms,
            class_names=class_names,
            category_map=category_map,
        )

    def _load_ultralytics(self, weights_path: str) -> ModelInfo:
        """Load YOLO weights (.pt or .onnx) using Ultralytics."""
        import torch
        from ultralytics import YOLO

        cuda_ok = torch.cuda.is_available() and self.requested_device != "cpu"
        self._pt_device = "cuda:0" if cuda_ok else "cpu"
        self._use_half_pt = bool(cuda_ok and self.fp16 and weights_path.endswith(".pt"))

        model = YOLO(weights_path, task="detect")
        self._ultralytics_model = model

        raw_names = getattr(model, "names", None)
        if isinstance(raw_names, dict) and raw_names:
            class_names = {int(k): str(v) for k, v in raw_names.items()}
        elif isinstance(raw_names, list) and raw_names:
            class_names = {i: str(v) for i, v in enumerate(raw_names)}
        else:
            class_names = dict(self.fallback_class_mapping)

        category_map = {
            cid: map_class_name_to_category(cname)
            for cid, cname in class_names.items()
        }
        sz = self.requested_imgsz if self.requested_imgsz > 0 else 640
        return ModelInfo(
            weights_path=weights_path,
            backend="ultralytics",
            provider=self._pt_device,
            input_size=(sz, sz),
            dynamic_input=True,
            has_embedded_nms=True,
            class_names=class_names,
            category_map=category_map,
        )

    def set_thresholds(
        self,
        conf_threshold: Optional[float] = None,
        ball_conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> None:
        if conf_threshold is not None:
            self.conf_threshold = float(conf_threshold)
        if ball_conf_threshold is not None:
            self.ball_conf_threshold = float(ball_conf_threshold)
        if iou_threshold is not None:
            self.iou_threshold = float(iou_threshold)

    @staticmethod
    def letterbox(
        image: np.ndarray,
        new_shape: Tuple[int, int],
        color: Tuple[int, int, int] = (114, 114, 114),
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Resize and pad image while preserving aspect ratio (YOLO standard letterbox)."""
        orig_h, orig_w = image.shape[:2]
        target_h, target_w = new_shape
        ratio = min(target_h / orig_h, target_w / orig_w)
        new_unpad_w = int(round(orig_w * ratio))
        new_unpad_h = int(round(orig_h * ratio))
        pad_w = (target_w - new_unpad_w) * 0.5
        pad_h = (target_h - new_unpad_h) * 0.5

        if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
            resized = cv2.resize(
                image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR
            )
        else:
            resized = image

        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        bordered = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )
        return bordered, ratio, (pad_w, pad_h)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run object detection on a single BGR frame."""
        if self.model_info is None:
            raise RuntimeError("No detection model is loaded.")
        if self._ort_session is not None:
            return self._detect_onnx(frame_bgr)
        if self._ultralytics_model is not None:
            return self._detect_ultralytics(frame_bgr)
        return []

    def detect_ball_in_roi(
        self,
        frame_bgr: np.ndarray,
        center_px: Tuple[float, float],
        crop_size: int = 0,
    ) -> List[Detection]:
        """Zoomed ROI re-detection around predicted ball location when full-frame misses the ball."""
        if self.model_info is None:
            return []
        h, w = frame_bgr.shape[:2]
        roi_sz = crop_size if crop_size > 0 else max(320, int(min(h, w) * 0.45))
        roi_sz = min(roi_sz, w, h)
        half = roi_sz // 2
        cx, cy = int(round(center_px[0])), int(round(center_px[1]))
        x1 = max(0, min(w - roi_sz, cx - half))
        y1 = max(0, min(h - roi_sz, cy - half))
        x2 = min(w, x1 + roi_sz)
        y2 = min(h, y1 + roi_sz)
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return []

        crop = frame_bgr[y1:y2, x1:x2]
        roi_dets = self.detect(crop)
        balls: List[Detection] = []
        for d in roi_dets:
            if d.category != ObjectCategory.BALL:
                continue
            gx1, gy1, gx2, gy2 = (
                d.bbox[0] + x1,
                d.bbox[1] + y1,
                d.bbox[2] + x1,
                d.bbox[3] + y1,
            )
            bw, bh = gx2 - gx1, gy2 - gy1
            # Reject oversized non-ball blobs
            if bw > w * 0.06 or bh > h * 0.10:
                continue
            balls.append(
                Detection(
                    bbox=clip_bbox((gx1, gy1, gx2, gy2), w, h),
                    confidence=d.confidence,
                    class_id=d.class_id,
                    class_name=d.class_name,
                    category=ObjectCategory.BALL,
                )
            )
        return balls

    def _detect_onnx(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Preprocess (fast C++ blobFromImage), run ONNX Runtime inference, and postprocess."""
        assert self._ort_session is not None and self.model_info is not None
        orig_h, orig_w = frame_bgr.shape[:2]
        in_h, in_w = self.model_info.input_size

        padded, ratio, (pad_w, pad_h) = self.letterbox(frame_bgr, (in_h, in_w))
        blob = cv2.dnn.blobFromImage(
            padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False
        )
        if self._ort_input_dtype == np.float16:
            blob = blob.astype(np.float16)

        outputs = self._ort_session.run(None, {self._ort_input_name: blob})
        raw_out = outputs[0]
        return self._postprocess_onnx(
            raw_out, orig_w=orig_w, orig_h=orig_h, ratio=ratio, pad=(pad_w, pad_h)
        )

    def _postprocess_onnx(
        self,
        raw_out: np.ndarray,
        orig_w: int,
        orig_h: int,
        ratio: float,
        pad: Tuple[float, float],
    ) -> List[Detection]:
        """Decode raw YOLO ONNX outputs into Detection objects."""
        assert self.model_info is not None
        pad_w, pad_h = pad
        min_conf = min(self.conf_threshold, self.ball_conf_threshold)

        preds = np.squeeze(raw_out, axis=0) if raw_out.ndim == 3 else raw_out
        if preds.ndim != 2 or preds.size == 0:
            return []

        # Case 1: Exported with embedded NMS -> shape (N, 6): [x1, y1, x2, y2, score, cls]
        if self.model_info.has_embedded_nms and preds.shape[1] == 6:
            boxes_xyxy = preds[:, :4].astype(np.float32)
            scores = preds[:, 4].astype(np.float32)
            class_ids = preds[:, 5].astype(np.int64)
            mask = scores >= min_conf
            boxes_xyxy = boxes_xyxy[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]
            need_nms = False
        else:
            # Case 2: Standard YOLOv8/YOLO11 output -> (4 + nc, num_boxes) or (num_boxes, 4 + nc)
            num_classes = len(self.model_info.class_names) or 4
            if preds.shape[0] == 4 + num_classes and preds.shape[1] != 4 + num_classes:
                preds = preds.T  # -> (num_boxes, 4 + nc)

            class_scores = preds[:, 4:]
            class_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(len(class_scores)), class_ids]

            mask = scores >= min_conf
            if not np.any(mask):
                return []

            cx_cy_w_h = preds[mask, :4]
            scores = scores[mask]
            class_ids = class_ids[mask]

            # Convert xywh -> xyxy in letterbox coordinates
            half_w = cx_cy_w_h[:, 2] * 0.5
            half_h = cx_cy_w_h[:, 3] * 0.5
            boxes_xyxy = np.stack(
                [
                    cx_cy_w_h[:, 0] - half_w,
                    cx_cy_w_h[:, 1] - half_h,
                    cx_cy_w_h[:, 0] + half_w,
                    cx_cy_w_h[:, 1] + half_h,
                ],
                axis=1,
            ).astype(np.float32)
            need_nms = True

        if len(boxes_xyxy) == 0:
            return []

        # Rescale from letterbox back to original image pixels
        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_w) / ratio
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_h) / ratio

        # Per-class NMS (only when not already included in ONNX export)
        if need_nms:
            kept_indices: List[int] = []
            for cid in np.unique(class_ids):
                cls_mask = np.where(class_ids == cid)[0]
                cls_keep = nms_boxes(
                    boxes_xyxy[cls_mask], scores[cls_mask], self.iou_threshold
                )
                kept_indices.extend(cls_mask[cls_keep].tolist())
            kept_indices.sort(key=lambda idx: float(scores[idx]), reverse=True)
            kept_indices = kept_indices[: self.max_detections]
        else:
            order = np.argsort(scores)[::-1][: self.max_detections]
            kept_indices = order.tolist()

        detections: List[Detection] = []
        for idx in kept_indices:
            cid = int(class_ids[idx])
            score = float(scores[idx])
            cname = self.model_info.class_names.get(cid, f"class_{cid}")
            category = self.model_info.category_map.get(
                cid, map_class_name_to_category(cname)
            )
            thresh = (
                self.ball_conf_threshold
                if category == ObjectCategory.BALL
                else self.conf_threshold
            )
            if score < thresh:
                continue

            bbox = clip_bbox(tuple(boxes_xyxy[idx].tolist()), orig_w, orig_h)
            if (bbox[2] - bbox[0]) < 2.0 or (bbox[3] - bbox[1]) < 2.0:
                continue

            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=score,
                    class_id=cid,
                    class_name=cname,
                    category=category,
                )
            )
        return detections

    def _detect_ultralytics(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run inference through Ultralytics YOLO in inference_mode with clean CUDA autocast."""
        import torch

        assert self._ultralytics_model is not None and self.model_info is not None
        orig_h, orig_w = frame_bgr.shape[:2]
        min_conf = min(self.conf_threshold, self.ball_conf_threshold)

        with torch.inference_mode():
            if self._use_half_pt and self._pt_device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    results = self._ultralytics_model.predict(
                        source=frame_bgr,
                        conf=min_conf,
                        iou=self.iou_threshold,
                        imgsz=self.model_info.input_size[0],
                        device=self._pt_device,
                        max_det=self.max_detections,
                        verbose=False,
                    )
            else:
                results = self._ultralytics_model.predict(
                    source=frame_bgr,
                    conf=min_conf,
                    iou=self.iou_threshold,
                    imgsz=self.model_info.input_size[0],
                    device=self._pt_device,
                    max_det=self.max_detections,
                    verbose=False,
                )

        detections: List[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, score, cid in zip(xyxy, confs, clss):
            cname = self.model_info.class_names.get(int(cid), f"class_{cid}")
            category = self.model_info.category_map.get(
                int(cid), map_class_name_to_category(cname)
            )
            thresh = (
                self.ball_conf_threshold
                if category == ObjectCategory.BALL
                else self.conf_threshold
            )
            if float(score) < thresh:
                continue
            bbox = clip_bbox(tuple(box.tolist()), orig_w, orig_h)
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=float(score),
                    class_id=int(cid),
                    class_name=cname,
                    category=category,
                )
            )
        return detections
