from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from palletizer.robodk_scene import station_path


class StationTests(unittest.TestCase):
    def test_desktop_uses_local_station_and_rejects_ambiguous_paths(self):
        with TemporaryDirectory() as directory, patch("pathlib.Path.home", return_value=Path(directory)), \
                patch.dict("os.environ", {"OneDrive": directory}):
            root = Path(directory)
            filename = "UR10_EPICK4_Defect_Sorting.rdk"
            for folder in ("Downloads", "바탕 화면", "Desktop"):
                (root / folder).mkdir()
            (root / "Downloads" / filename).touch()
            with self.assertRaises(ValueError):
                station_path("desktop")
            station = root / "바탕 화면" / filename
            station.touch()
            self.assertEqual(station_path("desktop"), station.resolve())
            (root / "Desktop" / filename).touch()
            with self.assertRaises(ValueError):
                station_path("desktop")
            self.assertEqual(station_path(station), station.resolve())

    def test_station_must_be_local_rdk(self):
        with self.assertRaises(ValueError):
            station_path(__file__)
