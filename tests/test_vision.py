import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from palletizer.aruco_trial import dictionary
from palletizer.parcel_catalog import ParcelCatalog
from palletizer.parcel_vision import ParcelDetector
from palletizer.perception import make_parcel_detector
from palletizer.top_pose.adapter import PoseParcelDetector
from palletizer.top_pose.predict import PosePredictor
from palletizer.vision import PlaneMapper, is_preview_candidate


class FixedPosePredictor:
    def __init__(self, outlines):
        self.outlines = outlines

    def predict(self, frame):
        return [
            {"corners": corners, "geometry_valid": True, "confidence": 0.90}
            for corners in self.outlines
        ]


class VisionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "catalog.json"
        self.path.write_text(json.dumps({
            "version": 1,
            "qr_label_total_mm": 70,
            "types": {"S": [100, 80, 60], "M": [100, 100, 60]},
            "boxes": [{"id": "B02", "type": "S"},
                      {"id": "B03", "type": "M", "destination": "INCHEON"}],
        }), encoding="utf-8")
        self.catalog = ParcelCatalog.load(self.path)
        self.mapper = PlaneMapper.from_calib({
            "H": np.diag([0.001, 0.001, 1.0]),
            "z_top": 0.06,
            "ref_rotvec": [0.0, 0.0, 0.0],
        })
        self.background = np.zeros((220, 260, 3), np.uint8)
        self.frame = self.background.copy()
        cv2.rectangle(self.frame, (50, 50), (150, 130), (180, 180, 180), -1)
        self.corners = [[50, 50], [150, 50], [150, 130], [50, 130]]
        self.settings = {
            "marker_mode": "aruco",
            "difference_threshold": 25,
            "size_tolerance": 0.15,
        }

    def place_marker(self, marker_id):
        marker = cv2.aruco.generateImageMarker(dictionary(), marker_id, 36)
        marker = cv2.copyMakeBorder(marker, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
        # The marker center is deliberately offset from the box center.
        self.frame[62:108, 64:110] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    def make_pose_detector(self, outlines):
        return make_parcel_detector(
            self.catalog, self.mapper, self.background,
            {**self.settings, "perception": {"backend": "yolo_pose"}},
            predictor=FixedPosePredictor(outlines),
        )

    def test_catalog_accepts_missing_destination_and_preserves_explicit_legacy_region(self):
        self.assertEqual(self.catalog.resolve("B02").destination, "UNASSIGNED")
        self.assertEqual(self.catalog.resolve("B03").destination, "INCHEON")

    def test_opencv_preview_uses_measured_exterior_and_leaves_motion_ineligible(self):
        self.place_marker(2)
        native = cv2.resize(self.frame, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        detector = make_parcel_detector(self.catalog, self.mapper, self.background, self.settings)
        self.assertIsInstance(detector, ParcelDetector)
        detected, = detector.detect(self.frame, qr_frame=native)
        self.assertTrue(is_preview_candidate(detected))
        self.assertFalse(detected.ok)
        self.assertEqual(detected.extra["box_id"], "B02")
        self.assertEqual(detected.extra["size_mm"], [100.0, 80.0, 60.0])
        np.testing.assert_allclose(detected.center_xy, [0.100, 0.090], atol=0.002)
        self.assertAlmostEqual(detected.box_yaw, 0.0, delta=0.02)

    def test_pose_preview_preserves_exterior_and_excludes_catalog_mismatch(self):
        self.place_marker(2)
        detector = self.make_pose_detector([self.corners])
        self.assertIsInstance(detector, PoseParcelDetector)
        detected, = detector.detect(self.frame)
        self.assertTrue(is_preview_candidate(detected))
        self.assertFalse(detected.ok)
        self.assertEqual(detected.extra["detection_source"], "pose+marker")
        np.testing.assert_allclose(detected.center_xy, [0.100, 0.090], atol=0.002)

        self.place_marker(3)
        mismatched, = detector.detect(self.frame)
        self.assertTrue(mismatched.extra["registered"])
        self.assertFalse(is_preview_candidate(mismatched))
        self.assertIn("conflicts with footprint type", mismatched.reason)

    def test_overlapping_pose_detections_are_rejected_without_domain_declaration(self):
        self.place_marker(2)
        shifted = [[x + 10, y] for x, y in self.corners]
        detector = self.make_pose_detector([self.corners, shifted])
        detected = detector.detect(self.frame)
        self.assertEqual(len(detected), 2)
        for item in detected:
            self.assertFalse(is_preview_candidate(item))
            self.assertEqual(item.reason, "measured parcel footprints overlap")

    def test_invalid_inputs_are_reported(self):
        detector = make_parcel_detector(self.catalog, self.mapper, self.background, self.settings)
        with self.assertRaisesRegex(ValueError, "same shape and dtype"):
            detector.detect(self.frame[:60])
        with self.assertRaisesRegex(ValueError, "model_path is required"):
            make_parcel_detector(
                self.catalog, self.mapper, self.background,
                {**self.settings, "perception": {"backend": "yolo_pose"}},
            )
        with self.assertRaisesRegex(ValueError, "finite 3x3"):
            PlaneMapper(np.eye(2), 0.06, [0, 0, 0])
        with self.assertRaisesRegex(ValueError, "invertible"):
            PlaneMapper(np.zeros((3, 3)), 0.06, [0, 0, 0])

    def test_pose_model_contract_and_keypoint_confidence(self):
        class FakeModel:
            task = "pose"
            names = {0: "box_top"}
            kpt_shape = [4, 3]

            def predict(model, **kwargs):
                return [SimpleNamespace(
                    keypoints=SimpleNamespace(
                        xy=np.array([self.corners]),
                        conf=np.array([[0.95, 0.05, 0.95, 0.95]]),
                    ),
                    boxes=SimpleNamespace(conf=np.array([0.90]), cls=np.array([0])),
                )]

        model = FakeModel()
        predictor = PosePredictor("unused.pt", model=model)
        row, = predictor.predict(self.frame)
        self.assertFalse(row["geometry_valid"])
        self.assertEqual(row["failure_reason"], "low_keypoint_confidence")
        model.kpt_shape = [17, 3]
        with self.assertRaisesRegex(ValueError, "model kpt_shape"):
            PosePredictor("unused.pt", model=model)


if __name__ == "__main__":
    unittest.main()
