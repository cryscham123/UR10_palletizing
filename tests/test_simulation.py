from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import unittest
from unittest.mock import patch

from palletizer.__main__ import main, ROOT
from palletizer.planning import PalletSpec
from palletizer.robodk_scene import Playback
from palletizer.scenario import Box, Environment, Scenario, Truck, load_scenario
from palletizer.simulation import Action, Simulation, greedy_action, run_scenario


def scenario(arrivals=(0, 0), trucks=None, **changes):
    env = Environment(20, 100, 500, 0, 0, 900, 1, 1, 4, 1, PalletSpec(100, 80, 60, 0, 0))
    boxes = tuple(Box(f"B{i}", t, 100, 80, 60, 50 + i * 100, 0) for i, t in enumerate(arrivals))
    return Scenario(boxes, (Truck("T", 2, 5, 1),) if trucks is None else trucks, replace(env, **changes))


def get_action(sim, kind, pallet=None):
    return next(a for a in sim.observe().actions if a.kind == kind and (not pallet or a.pallet == pallet))


class SimulationTests(unittest.TestCase):
    def test_future_trucks_known_hidden_boxes_invisible(self):
        early = Simulation(scenario((0,), visible_start_mm=100, pick_start_mm=200))
        more = Simulation(scenario((0, 0.5), visible_start_mm=100, pick_start_mm=200))
        self.assertEqual(early.observe(), more.observe())
        self.assertEqual(early.observe().trucks[0].departure_time_s, 5)
        early.step(Action("wait"))
        self.assertEqual(early.time_s, 1)
        self.assertEqual(len(early.observe().visible), 1)
        self.assertEqual(early.observe().pickable, ())
        self.assertEqual(greedy_action(early.observe()), Action("wait"))

    def test_release_consumes_slot_and_only_locks_one_pallet(self):
        sim = Simulation(scenario())
        with self.assertRaises(ValueError):
            sim.step(Action("release", pallet="A", truck_id="T"))
        sim.step(get_action(sim, "place", "A"))
        self.assertEqual(sim.time_s, 2)
        release = get_action(sim, "release")
        sim.step(release)
        self.assertEqual(sim.observe().remaining["T"], 0)
        self.assertEqual(sim.observe().available_at, {"A": 6, "B": 0})
        self.assertEqual(sim.completed, {"B0"})
        self.assertEqual([a.pallet for a in sim.observe().actions if a.kind == "place"], ["B"])
        sim.step(get_action(sim, "place", "B"))
        with self.assertRaises(ValueError):
            sim.step(release)
        self.assertFalse(any(a.kind == "release" for a in sim.observe().actions))
        self.assertEqual(sim.completed, {"B0", "B1"})

    def test_departure_exclusive_and_replacement_is_independent(self):
        sim = Simulation(scenario((0, 6), trucks=(Truck("X", 0, 2, 1), Truck("Y", 2, 3, 2))))
        sim.step(get_action(sim, "place", "B"))
        release, = [a for a in sim.observe().actions if a.kind == "release"]
        self.assertEqual(release.truck_id, "Y")
        sim.step(release)
        sim.step(Action("wait"))
        self.assertEqual(sim.time_s, 3)
        self.assertEqual(sim.observe().available_at["B"], 6)
        sim.step(Action("wait"))
        self.assertEqual(sim.time_s, 6)
        sim.step(get_action(sim, "place", "B"))
        self.assertEqual(len(sim.completed), 2)

    def test_zero_delay_and_no_auto_release(self):
        sim = Simulation(scenario(replacement_time_s=0))
        sim.step(get_action(sim, "place"))
        self.assertEqual(sim.observe().remaining["T"], 1)
        sim.step(get_action(sim, "release"))
        self.assertEqual(get_action(sim, "place", "A").box_id, "B1")

    def test_missed_during_move_and_strict_grasp_deadline(self):
        result = run_scenario(scenario(pick_end_mm=200, place_time_s=3))
        self.assertEqual(result["missed"], ["B1"])
        self.assertEqual(result["completed"], ["B0"])
        miss, = [e for e in result["events"] if e["event"] == "miss"]
        self.assertEqual(miss["time_s"], 2)
        late = run_scenario(scenario(pick_end_mm=100))
        self.assertEqual(late["completed"], [])
        self.assertEqual(late["missed"], ["B0", "B1"])

    def test_buffer_and_horizon_accounting(self):
        sim = Simulation(scenario(duration_s=4))
        sim.step(get_action(sim, "buffer"))
        self.assertEqual(sim.completed, set())
        self.assertFalse(any(a.kind == "buffer" for a in sim.observe().actions))
        sim.step(next(a for a in sim.observe().actions if a.kind == "place" and a.box_id == "B0"))
        result = sim.report()
        self.assertEqual(result["completed"], ["B0"])
        self.assertEqual(result["on_belt"], ["B1"])
        self.assertEqual(result["throughput_per_hour"], 900)
        self.assertTrue(sim.done)
        self.assertEqual(sim.observe().actions, ())
        cut = run_scenario(scenario((0, 0, 2), duration_s=1))
        self.assertEqual(cut["carrying"], ["B0"])
        self.assertEqual(cut["on_belt"], ["B1"])
        self.assertEqual(cut["completed"], [])

    def test_sample_playback_follows_timed_events_and_cargo(self):
        data = load_scenario(ROOT / "datasets/scenario_001", ROOT / "environments/default.json")
        result = run_scenario(data)
        self.assertEqual(len(result["completed"]), 24)
        releases = [e for e in result["events"] if e["event"] == "release"]
        self.assertEqual([(e["time_s"], e["truck_id"]) for e in releases], [(39, "T002"), (58, "T003")])
        replay = Playback(data, result["events"])
        self.assertEqual(replay.frame(0).trucks, {"T001": 0})
        self.assertNotEqual(replay.frame(2).boxes["B001"], replay.frame(2.5).boxes["B001"])
        self.assertEqual(replay.frame(39).blocked_pallets, {"A"})
        self.assertIn(("T002", 0), replay.frame(40).cargo_decks)
        self.assertFalse(replay.frame(41).blocked_pallets)
        self.assertNotIn("B001", replay.frame(58).boxes)
        self.assertEqual(len(replay.frame(85).boxes), 12)

    def test_cli_menu_and_render_are_independent_of_scoring(self):
        out = StringIO()
        with patch("builtins.input", side_effect=["2", "", "", "1", "2", ""]), \
                patch("palletizer.robodk_scene.animate") as animate, redirect_stdout(out), redirect_stderr(StringIO()):
            main(["--menu", "--json"])
        result = json.loads(out.getvalue())
        self.assertEqual(result["mode"], "simulation")
        self.assertEqual(animate.call_args.args[1], result["events"])
        self.assertEqual(len(result["completed"]), 24)
        with self.assertRaisesRegex(SystemExit, "카메라"):
            main(["--mode", "simulation", "--camera", "usb"])
