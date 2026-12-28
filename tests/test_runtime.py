from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from palletizer.__main__ import main
from palletizer.cameras import demo_background, demo_frames
from palletizer.config import DEMO, load_profile, read_json
from palletizer.planning import PLANNERS, PalletSpec
from palletizer.runtime import plan_snapshot, previews
from palletizer.vision import QR, DOMAIN_NOT_VALIDATED


def cli(*argv):
    out = StringIO()
    with redirect_stdout(out), redirect_stderr(StringIO()):
        main([*map(str, argv), "--json"])
    return json.loads(out.getvalue())


def placements(report):
    return [box["placement"]["destination"] for box in report["boxes"]]


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = self.root / "profile.json"
        self.image = self.root / "input.png"
        self.frame, _ = next(demo_frames({}))
        cv2.imwrite(str(self.image), self.frame)
        cv2.imwrite(str(self.root / "empty.png"), demo_background())
        (self.root / "calib.json").write_text(json.dumps({
            "H": np.diag([0.001, 0.001, 1.0]).tolist(), "z_top": 0.06,
            "ref_rotvec": [0, 0, 0],
        }))
        self.settings = {
            **read_json(DEMO),
            "camera": {"source": "image", "image_path": "input.png"},
            "catalog_path": str(DEMO.parent / "demo-boxes.json"),
            "calibration_path": "calib.json", "background_path": "empty.png",
            "planner": "first_fit",
        }
        self.profile.write_text(json.dumps(self.settings))

    def test_no_hardware_by_default_and_menu(self):
        with patch("cv2.VideoCapture", side_effect=AssertionError("unexpected device access")):
            self.assertEqual(placements(cli()), ["A", "B", "A"])
            with patch("builtins.input", side_effect=["", "", "", "2"]):
                self.assertEqual(placements(cli("--menu")), ["A", "A", "A"])

    def test_image_relative_paths_and_cli_override(self):
        self.assertEqual(placements(cli("--config", self.profile)), ["A", "A", "A"])
        result = cli("--config", self.profile, "--planner", "greedy")
        self.assertEqual(placements(result), ["A", "B", "A"])
        self.assertEqual(result["camera"], "image")
        self.assertEqual(result["mode"], "preview")
        self.assertEqual(result["vision"], "opencv")
        self.assertEqual(result["boxes"][0]["box_id"], "B01")

    def test_menu_loads_profile_and_switches_model_and_planner(self):
        weights = self.root / "weights.pt"
        weights.touch()
        answers = ["preview", "image", str(self.profile), "yolo_pose", "greedy", "", str(weights)]
        with patch("builtins.input", side_effect=answers), \
                patch("palletizer.top_pose.adapter.PosePredictor") as model:
            model.return_value.predict.return_value = [{
                "corners": [[40, 45], [140, 45], [140, 125], [40, 125]],
                "geometry_valid": True, "confidence": 0.9,
            }]
            result = cli("--menu", "--device", "cpu")
        self.assertEqual(model.call_args.args[0], weights)
        self.assertEqual(model.call_args.kwargs["device"], "cpu")
        self.assertEqual(result["vision"], "yolo_pose")
        self.assertEqual(result["planner"], "greedy")
        self.assertEqual(placements(result), ["A"])
        self.assertEqual(result["boxes"][0]["source"], "pose+marker")

    def test_fresh_published_frame_and_expired_metadata(self):
        status = {"valid": True, "captured_unix_s": time.time(),
                  "image_sha256": hashlib.sha256(self.image.read_bytes()).hexdigest()}
        metadata = self.image.with_suffix(".json")
        metadata.write_text(json.dumps(status))
        args = ["--config", self.profile, "--camera", "frame", "--frame-path", self.image]
        self.assertEqual(placements(cli(*args)), ["A", "A", "A"])
        status["captured_unix_s"] -= 60
        metadata.write_text(json.dumps(status))
        with self.assertRaisesRegex(SystemExit, "갱신"):
            cli(*args)

    def test_usb_selection_and_release_on_failure(self):
        with patch("cv2.VideoCapture") as factory:
            capture = factory.return_value
            capture.read.side_effect = [(True, self.frame), (True, self.frame), (False, None)]
            settings = load_profile(self.profile)
            settings["camera"].update(source="usb", index=4)
            results = previews(settings, 3)
            first = next(results)
            self.assertEqual(first["boxes"], next(results)["boxes"])
            with self.assertRaisesRegex(RuntimeError, "프레임"):
                next(results)
            factory.assert_called_once_with(4)
            capture.release.assert_called_once()

    def test_mismatched_scene_and_missing_model_are_blocked(self):
        cv2.imwrite(str(self.image), self.frame[:50])
        with self.assertRaisesRegex(SystemExit, "해상도"):
            cli("--config", self.profile)
        with self.assertRaisesRegex(SystemExit, "model_path"):
            cli("--vision", "yolo_pose")
        with self.assertRaisesRegex(SystemExit, "보정"):
            cli("--camera", "usb", "--index", "1")

    def test_legacy_read_ignores_control_and_planning_settings(self):
        cell = self.root / "cell"
        cell.mkdir()
        (cell / "config.json").write_text(json.dumps({
            "camera": {"index": 2}, "zone": {"polygon_xy": [[0, 0], [0.56, 0], [0.56, 0.24], [0, 0.24]]},
            "robot_ip": "unused",
        }))
        (cell / "calib.json").write_bytes((self.root / "calib.json").read_bytes())
        (cell / "parcel_pose_settings.json").write_text(json.dumps({
            **self.settings, "size_tolerance": .15, "difference_threshold": 25,
            "catalog_size_authoritative": True,
            "planning": {"mode": "milp"}, "state_path": "do-not-touch.json"
        }))
        profile = load_profile(smart_fac=self.root)
        for key in ("planning", "state_path", "robot_ip"):
            self.assertNotIn(key, profile)
        result = cli("--smart-fac", self.root, "--camera", "image", "--image", self.image)
        self.assertEqual(placements(result), ["A", "B", "A"])
        self.assertFalse((self.root / "do-not-touch.json").exists())

    def test_repeated_or_ineligible_observations_never_consume_space(self):
        def item(box_id, reason=DOMAIN_NOT_VALIDATED, registered=True):
            return QR(box_id, None, np.zeros((4, 2)), np.zeros(2), 0, ok=False, reason=reason,
                      extra={"box_id": box_id, "registered": registered, "size_mm": [100, 80, 60],
                             "detection_source": "test"})

        planner = PLANNERS["greedy"](PalletSpec())
        results = plan_snapshot([item("B01"), item("B01"), item("B02", "conflict"),
                                 item("B03", registered=False), item("B04")], planner)
        self.assertEqual([r["reason"] for r in results[:-1]], [
            "duplicate box ID", "duplicate box ID", "conflict", "unregistered marker"])
        self.assertEqual(results[-1]["placement"]["destination"], "A")
        self.assertEqual(results[-1]["placement"]["z_mm"], 0)
