"""Adapter from learned top-face corners to the existing parcel contract."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..parcel_vision import ParcelDetector
from ..vision import QR
from .predict import PosePredictor


class PoseParcelDetector(ParcelDetector):
    """Use YOLO Pose for exteriors while retaining catalog/marker safeguards.

    Marker decoding identifies a registered parcel but never supplies its
    center, yaw, or outline.  Those values always come from the four predicted
    top-face corners and the calibrated 60 mm plane mapper.
    """

    def __init__(self, catalog, mapper, background, *, predictor, **kwargs):
        super().__init__(catalog, mapper, background, **kwargs)
        self.predictor = predictor

    def detect(self, frame, roi=None, qr_frame=None) -> list[QR]:
        frame = np.asarray(frame)
        if frame.shape != self.background.shape or frame.dtype != self.background.dtype:
            raise ValueError("frame must have the same shape and dtype as background")
        self.last_rejections: list[dict] = []
        markers = self._detect_markers(frame, qr_frame)
        used_markers: set[int] = set()
        results = []

        for detection in self.predictor.predict(frame):
            if not detection.get("geometry_valid"):
                self._reject(
                    "pose geometry invalid: " + str(detection.get("failure_reason") or "unknown")
                )
                continue
            corners = np.asarray(detection.get("corners"), dtype=np.float32)
            if corners.shape != (4, 2) or not np.isfinite(corners).all():
                self._reject("pose geometry returned invalid corners")
                continue
            if not _inside_roi(corners, roi, frame.shape[:2]):
                self._reject("pose parcel footprint is outside pickup ROI")
                continue

            rejection_count = len(self.last_rejections)
            candidate = self._candidate(corners.reshape(4, 1, 2))
            if candidate is None:
                if len(self.last_rejections) == rejection_count:
                    self._reject("pose footprint failed mapped geometry validation")
                continue

            inside = []
            for index, marker in enumerate(markers):
                if self._marker_inside(candidate[0], marker):
                    inside.append((index, marker))
                    used_markers.add(index)
            corners_px, corners_xy, kind, size_mm, center_xy, yaw = candidate
            item = self._make_result(corners_px, corners_xy, kind, size_mm, center_xy, yaw, inside)
            original_source = item.extra.get("detection_source", "geometry")
            pose_source = {
                "geometry": "pose",
                "geometry+unknown_qr": "pose+unknown_marker",
                "qr+geometry": "pose+marker",
                "geometry+multiple_qr": "pose+multiple_markers",
                "marker+exterior_conflict": "pose+marker_conflict",
                "qr+geometry_conflict": "pose+marker_geometry_conflict",
            }.get(original_source, "pose+" + original_source)
            item.extra.update({
                "detection_source": pose_source,
                "pose_confidence": float(detection.get("confidence", 0.0)),
                "pose_keypoint_confidence": list(detection.get("keypoint_confidence", [])),
                "pose_width_px": detection.get("width_px"),
                "pose_height_px": detection.get("height_px"),
                "pose_rotation_deg": detection.get("rotation_deg"),
            })
            results.append(item)

        for index, marker in enumerate(markers):
            if index not in used_markers and self.catalog.resolve(marker.text) is not None:
                self._reject("registered marker is outside every reliable pose footprint", marker.text)
        self._reject_overlapping_results(results)
        return results


def build_pose(catalog, mapper, background, perception, common, *, model_path_base, predictor):
    model_path = perception.get("model_path")
    if predictor is None:
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("perception.model_path is required for yolo_pose")
        model_path = Path(model_path)
        if not model_path.is_absolute() and model_path_base is not None:
            model_path = Path(model_path_base) / model_path
        if not model_path.is_file():
            raise ValueError(f"pose model does not exist: {model_path}")
        predictor = PosePredictor(
            model_path,
            confidence=perception.get("confidence", .25),
            imgsz=perception.get("imgsz", 640),
            device=perception.get("device"),
            min_keypoint_confidence=perception.get("min_keypoint_confidence", .25),
            min_area_px=perception.get("min_area_px", 50),
        )
    return PoseParcelDetector(catalog, mapper, background, predictor=predictor, **common)


def _inside_roi(corners, roi, image_shape) -> bool:
    if roi is None:
        return True
    allowed = np.asarray(roi)
    height, width = image_shape
    footprint = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(footprint, np.rint(corners).astype(np.int32), 255)
    if allowed.shape != footprint.shape:
        polygon = allowed.astype(np.int32).reshape(-1, 2)
        allowed = np.zeros_like(footprint)
        cv2.fillPoly(allowed, [polygon], 255)
    return bool(np.any(footprint) and not np.any((footprint > 0) & (allowed == 0)))
