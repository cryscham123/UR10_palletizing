"""Image-only YOLO Pose inference for parcel top faces.

The module deliberately has no camera or robot imports.  ``ultralytics`` is
loaded only when :class:`PosePredictor` is constructed, so geometry helpers and
tests remain usable on machines without the training dependency.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import analyze_corners


def _numpy(value: Any) -> np.ndarray:
    """Convert torch-like or numpy values without importing torch."""
    if value is None:
        return np.asarray([])
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class PosePredictor:
    """Load one YOLO model and return validated four-corner measurements."""

    def __init__(
        self,
        model_path,
        *,
        confidence: float = 0.25,
        imgsz: int = 640,
        device: str | None = None,
        min_keypoint_confidence: float = 0.25,
        min_area_px: float = 50,
        model=None,
    ):
        if not 0 <= float(confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if int(imgsz) <= 0:
            raise ValueError("imgsz must be positive")
        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self.device = device
        self.min_keypoint_confidence = float(min_keypoint_confidence)
        self.min_area_px = float(min_area_px)
        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - depends on optional runtime
                raise RuntimeError(
                    "YOLO Pose inference requires the optional 'ultralytics' package"
                ) from exc
            model = YOLO(self.model_path)
        _validate_model_contract(model)
        self.model = model

    def predict(self, image: np.ndarray) -> list[dict]:
        frame = np.asarray(image)
        if frame.ndim not in (2, 3) or frame.size == 0:
            raise ValueError("image must be a non-empty grayscale or color array")
        kwargs = {
            "source": frame,
            "conf": self.confidence,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device not in (None, ""):
            kwargs["device"] = self.device
        batches = self.model.predict(**kwargs)
        if not batches:
            return []
        result = batches[0]
        keypoints = getattr(result, "keypoints", None)
        xy = _numpy(getattr(keypoints, "xy", None))
        if xy.size == 0:
            return []
        if xy.ndim == 2:
            xy = xy[None, ...]

        kp_conf = _numpy(getattr(keypoints, "conf", None))
        if kp_conf.size == 0:
            data = _numpy(getattr(keypoints, "data", None))
            if data.ndim == 3 and data.shape[-1] >= 3:
                kp_conf = data[..., 2]
        if kp_conf.size == 0:
            kp_conf = np.ones(xy.shape[:2], dtype=np.float32)
        if kp_conf.ndim == 1:
            kp_conf = kp_conf[None, ...]

        boxes = getattr(result, "boxes", None)
        box_conf = _numpy(getattr(boxes, "conf", None)).reshape(-1)
        box_classes = _numpy(getattr(boxes, "cls", None)).reshape(-1)
        if len(xy) and len(box_classes) != len(xy):
            raise RuntimeError("pose result must provide one class id per detection")
        if np.any(box_classes != 0):
            raise RuntimeError("pose result contains a class other than box_top")
        rows: list[dict] = []
        for index, points in enumerate(xy):
            confidence = float(box_conf[index]) if index < len(box_conf) else 0.0
            point_conf = kp_conf[index] if index < len(kp_conf) else np.ones(len(points))
            if np.asarray(points).shape != (4, 2):
                rows.append({
                    "box_id": f"detection-{index + 1}",
                    "confidence": confidence,
                    "keypoint_confidence": _numpy(point_conf).astype(float).tolist(),
                    "corners": _numpy(points).astype(float).tolist(),
                    "center_x": None,
                    "center_y": None,
                    "width_px": None,
                    "height_px": None,
                    "rotation_deg": None,
                    "geometry_valid": False,
                    "failure_reason": "pose model must return exactly four keypoints",
                })
                continue
            geometry = analyze_corners(
                points,
                image_shape=frame.shape,
                keypoint_confidence=point_conf,
                min_keypoint_confidence=self.min_keypoint_confidence,
                min_area_px=self.min_area_px,
            )
            rows.append(_result_row(index, confidence, point_conf, geometry))
        return rows

    __call__ = predict


def _validate_model_contract(model) -> None:
    """Reject generic detection/human-pose weights before any inference."""
    if getattr(model, "task", None) != "pose":
        raise ValueError("model task must be 'pose'")
    names = getattr(model, "names", None)
    if names != {0: "box_top"}:
        raise ValueError("model must contain exactly one class named box_top")

    inner = getattr(model, "model", None)
    shapes = [getattr(model, "kpt_shape", None), getattr(inner, "kpt_shape", None)]
    yaml = getattr(inner, "yaml", None)
    if isinstance(yaml, dict):
        shapes.append(yaml.get("kpt_shape"))
    layers = getattr(inner, "model", None)
    if layers is not None:
        try:
            shapes.append(getattr(layers[-1], "kpt_shape", None))
        except (IndexError, KeyError, TypeError):
            pass
    shape = next((value for value in shapes if value is not None), None)
    try:
        normalized = tuple(int(value) for value in shape) if shape is not None else None
    except (TypeError, ValueError):
        normalized = None
    if normalized != (4, 3):
        raise ValueError("model kpt_shape must be [4, 3]")


def _result_row(index, confidence, point_confidence, geometry) -> dict:
    """Normalize the public geometry contract into JSON-safe values."""
    corners = geometry.get("corners", geometry.get("canonical_corners", []))
    center = geometry.get("center")
    center_x = geometry.get("center_x")
    center_y = geometry.get("center_y")
    if center is not None and len(center) == 2:
        center_x, center_y = center
    valid = bool(geometry.get("geometry_valid", geometry.get("valid", False)))
    reason = geometry.get("failure_reason", geometry.get("reason", ""))
    normalized_confidence = geometry.get("keypoint_confidence")
    if normalized_confidence is None:
        normalized_confidence = point_confidence
    return {
        "box_id": f"detection-{index + 1}",
        "confidence": float(confidence),
        "keypoint_confidence": _numpy(normalized_confidence).astype(float).tolist(),
        "corners": _numpy(corners).astype(float).tolist(),
        "center_x": None if center_x is None else float(center_x),
        "center_y": None if center_y is None else float(center_y),
        "width_px": _optional_float(geometry.get("width_px", geometry.get("width"))),
        "height_px": _optional_float(geometry.get("height_px", geometry.get("height"))),
        "rotation_deg": _optional_float(geometry.get("rotation_deg", geometry.get("rotation"))),
        "geometry_valid": valid,
        "failure_reason": "" if valid else str(reason or "invalid top-face geometry"),
    }


def _optional_float(value):
    return None if value is None else float(value)
