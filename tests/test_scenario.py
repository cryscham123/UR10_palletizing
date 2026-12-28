import json
import tempfile
import unittest
from pathlib import Path

from palletizer.planning import PalletSpec
from palletizer.scenario import load_scenario


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "datasets" / "scenario_001"
ENVIRONMENT = ROOT / "environments" / "default.json"
BOX_COLUMNS = "box_id,arrival_time_s,length_mm,width_mm,height_mm,lateral_mm,yaw_deg\n"
TRUCK_COLUMNS = "truck_id,arrival_time_s,departure_time_s,pallet_capacity\n"


class ScenarioInputTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.dataset = Path(self.sandbox.name)
        self.environment = self.dataset / "environment.json"
        self.environment.write_bytes(ENVIRONMENT.read_bytes())
        for name in ("boxes.csv", "trucks.csv"):
            (self.dataset / name).write_bytes((EXAMPLE / name).read_bytes())

    def load(self):
        return load_scenario(self.dataset, self.environment)

    def write_rows(self, name, rows):
        columns = BOX_COLUMNS if name == "boxes" else TRUCK_COLUMNS
        (self.dataset / f"{name}.csv").write_text(columns + rows, encoding="utf-8")

    def test_default_scenario(self):
        scenario = self.load()
        self.assertEqual(len(scenario.boxes), 24)
        self.assertEqual(scenario.boxes[0].size_mm, (100, 80, 60))
        self.assertEqual([truck.truck_id for truck in scenario.trucks], ["T001", "T002", "T003"])
        self.assertEqual(scenario.trucks[-1].pallet_capacity, 2)
        self.assertEqual(scenario.environment.replacement_time_s, 2)
        self.assertIsInstance(scenario.environment.pallet, PalletSpec)

    def test_arrival_sort_preserves_file_order_of_ties(self):
        self.write_rows("boxes", "late,10,100,80,60,150,0\nb,0,100,80,60,150,0\na,0,100,80,60,350,0\n")
        self.write_rows("trucks", "late,10,100,1\nb,0,5,1\na,0,5,1\n")
        scenario = self.load()
        self.assertEqual([box.box_id for box in scenario.boxes], ["b", "a", "late"])
        self.assertEqual([truck.truck_id for truck in scenario.trucks], ["b", "a", "late"])

    def test_no_arrivals_or_trips_is_a_valid_scenario(self):
        self.write_rows("boxes", "")
        self.write_rows("trucks", "")
        scenario = self.load()
        self.assertEqual(scenario.boxes, ())
        self.assertEqual(scenario.trucks, ())

    def test_rejects_invalid_box_records(self):
        for rows, reason in [
            ("B,0,100,80,60,150,0\nB,3,100,80,60,150,0\n", "duplicate box_id"),
            ("B,-1,100,80,60,150,0\n", "arrival_time_s"),
            ("B,0,100,80,0,150,0\n", "height_mm must be positive"),
            ("B,0,inf,80,60,150,0\n", "length_mm must be a finite number"),
            ("B,0,100,80,60,40,90\n", "outside the belt"),
            ("B,0,100,80,60,150\n", "wrong number of fields"),
            (",0,100,80,60,150,0\n", "box_id must be nonempty"),
        ]:
            with self.subTest(rows=rows):
                self.write_rows("boxes", rows)
                with self.assertRaisesRegex(ValueError, rf"boxes\.csv:[23]: .*{reason}"):
                    self.load()

    def test_rejects_invalid_truck_records(self):
        for rows, reason in [
            ("T,0,10,1\nT,12,20,2\n", "duplicate truck_id"),
            ("T,10,10,1\n", "departure_time_s must be after arrival_time_s"),
            ("T,0,10,1.5\n", "pallet_capacity must be a positive integer"),
            ("T,0,10,0\n", "pallet_capacity must be an integer of at least 1"),
            ("T,nan,10,1\n", "arrival_time_s must be a finite number"),
        ]:
            with self.subTest(rows=rows):
                self.write_rows("trucks", rows)
                with self.assertRaisesRegex(ValueError, rf"trucks\.csv:[23]: .*{reason}"):
                    self.load()

    def test_rejects_missing_csv_header(self):
        (self.dataset / "trucks.csv").write_text("truck_id,arrival_time_s\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"trucks\.csv:1: expected columns"):
            self.load()

    def test_rejects_invalid_environment_values(self):
        base = json.loads(ENVIRONMENT.read_text(encoding="utf-8"))
        for change, reason in [
            ({"duration_s": 0}, "duration_s must be positive"),
            ({"pick_start_mm": 900}, "pick_start_mm < pick_end_mm"),
            ({"replacement_time_s": -1}, "replacement_time_s"),
            ({"buffer_capacity": True}, "buffer_capacity must be an integer"),
            ({"belt_speed_mm_s": "100"}, "belt_speed_mm_s must be a JSON number"),
            ({"extra": 1}, "unexpected fields extra"),
        ]:
            with self.subTest(change=change):
                self.environment.write_text(json.dumps(base | change), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, rf"environment\.json: .*{reason}"):
                    self.load()

    def test_allows_zero_buffer_and_instant_replacement(self):
        data = json.loads(ENVIRONMENT.read_text(encoding="utf-8"))
        self.environment.write_text(json.dumps(data | {
            "buffer_capacity": 0, "replacement_time_s": 0,
        }), encoding="utf-8")
        scenario = self.load()
        self.assertEqual(scenario.environment.buffer_capacity, 0)
        self.assertEqual(scenario.environment.replacement_time_s, 0)
