from dataclasses import replace
import unittest

from palletizer.planning import PLANNERS, PalletSpec


class TwoPalletPlannerTests(unittest.TestCase):
    def test_greedy_uses_lower_pallet_before_stacking(self):
        planner = PLANNERS["greedy"](PalletSpec(100, 100, 120, 0, 0))
        results = [
            planner.place(str(i), (100, 100, 60))
            for i in range(4)
        ]
        self.assertEqual(
            [(placement.destination, placement.z_mm) for placement in results],
            [("A", 0), ("B", 0), ("A", 60), ("B", 60)],
        )
        self.assertIsNone(planner.place("extra", (100, 100, 60)))

    def test_first_fit_fills_a_before_b(self):
        planner = PLANNERS["first_fit"](PalletSpec(100, 100, 120, 0, 0))
        results = [
            planner.place(str(i), (100, 100, 60))
            for i in range(3)
        ]
        self.assertEqual(
            [(placement.destination, placement.z_mm) for placement in results],
            [("A", 0), ("A", 60), ("B", 0)],
        )

    def test_greedy_breaks_height_tie_by_placement_count(self):
        spec = PalletSpec(200, 100, 60, 0, 0)
        planner = PLANNERS["greedy"](spec)
        results = [planner.place(str(i), (100, 100, 60)) for i in range(4)]
        self.assertEqual([placement.destination for placement in results], ["A", "B", "A", "B"])

    def test_rotates_footprint_to_respect_margins(self):
        planner = PLANNERS["greedy"](PalletSpec(105, 135, 60, 5, 0))
        placement = planner.place("rotated", (125, 95, 60))
        self.assertEqual((placement.x_mm, placement.y_mm, placement.rotation_deg), (5, 5, 90))
        self.assertEqual((placement.length_mm, placement.width_mm), (95, 125))
        self.assertIsNone(planner.place("oversize", (126, 95, 60)))

    def test_keeps_horizontal_gap_between_boxes(self):
        for pallet_width, expected_destination in [(210, "A"), (209, "B")]:
            with self.subTest(pallet_width=pallet_width):
                planner = PLANNERS["first_fit"](PalletSpec(pallet_width, 100, 60, 0, 10))
                planner.place("first", (100, 100, 60))
                second = planner.place("second", (100, 100, 60))
                self.assertEqual(second.destination, expected_destination)
                self.assertEqual(second.x_mm, 110 if expected_destination == "A" else 0)

    def test_requires_configured_support_area(self):
        spec = PalletSpec(100, 100, 120, 0, 0)
        for ratio, should_fit in [(1.0, False), (0.8, True)]:
            with self.subTest(ratio=ratio):
                planner = PLANNERS["greedy"](replace(spec, min_support_ratio=ratio))
                planner.place("base-a", (80, 100, 60))
                planner.place("base-b", (80, 100, 60))
                upper = planner.place("upper", (100, 100, 60))
                self.assertEqual(upper is not None, should_fit)
                if should_fit:
                    self.assertEqual(upper.z_mm, 60)

    def test_rejects_invalid_and_duplicate_box_ids(self):
        spec = PalletSpec()
        planner = PLANNERS["greedy"](spec)
        for size in [(10, 0, 10), (10, True, 10), (10, 10, float("nan")), (10, 10), [10, 10, 10]]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                planner.place("box", size)
        with self.assertRaises(ValueError):
            planner.place(" ", (10, 10, 10))
        self.assertIsNone(planner.place("box", (10, 10, spec.max_height_mm + 1)))
        self.assertIsNotNone(planner.place("box", (10, 10, 10)))
        with self.assertRaisesRegex(ValueError, "duplicate box_id"):
            planner.place("box", (10, 10, 10))
        self.assertIsNotNone(PLANNERS["greedy"](spec).place("box", (10, 10, 10)))
