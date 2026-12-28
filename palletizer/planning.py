"""Two-pallet greedy planning with in-memory simulated occupancy.

Coordinates are millimetres in the chosen pallet's local frame. The lower
corner of a box is (x_mm, y_mm, z_mm).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence


EPS = 1e-7


@dataclass(frozen=True)
class PalletSpec:
    width_mm: float = 300
    depth_mm: float = 400
    max_height_mm: float = 180
    margin_mm: float = 5
    gap_mm: float = 5
    min_support_ratio: float = 1.0

    def __post_init__(self) -> None:
        values = (self.width_mm, self.depth_mm, self.max_height_mm)
        if any(not _positive_finite(value) for value in values):
            raise ValueError("pallet dimensions must be finite and positive")
        if not _finite(self.margin_mm) or self.margin_mm < 0:
            raise ValueError("margin_mm must be finite and non-negative")
        if not _finite(self.gap_mm) or self.gap_mm < 0:
            raise ValueError("gap_mm must be finite and non-negative")
        if (not _finite(self.min_support_ratio)
                or not 0 < self.min_support_ratio <= 1):
            raise ValueError("min_support_ratio must be finite and in (0, 1]")
        if 2 * self.margin_mm >= min(self.width_mm, self.depth_mm):
            raise ValueError("margin leaves no usable pallet surface")


@dataclass(frozen=True)
class Placement:
    box_id: str
    destination: str
    x_mm: float
    y_mm: float
    z_mm: float
    length_mm: float
    width_mm: float
    height_mm: float
    rotation_deg: int
    gap_mm: float | None = None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive_finite(value: Any) -> bool:
    return _finite(value) and value > 0


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _rectangle_union_area(rectangles: Sequence[tuple[float, float, float, float]]) -> float:
    """Return the exact planar union area of axis-aligned rectangles."""

    if not rectangles:
        return 0.0
    xs = sorted({value for rectangle in rectangles for value in rectangle[:2]})
    area = 0.0
    for xa, xb in zip(xs, xs[1:]):
        if xb - xa <= EPS:
            continue
        intervals = sorted(
            (y0, y1) for x0, x1, y0, y1 in rectangles
            if x0 < xb - EPS and x1 > xa + EPS
        )
        covered = 0.0
        if intervals:
            start, end = intervals[0]
            for y0, y1 in intervals[1:]:
                if y0 <= end + EPS:
                    end = max(end, y1)
                else:
                    covered += end - start
                    start, end = y0, y1
            covered += end - start
        area += (xb - xa) * covered
    return area


def _convex_hull(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    points = sorted(set(points))
    if len(points) <= 1:
        return points

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (
            a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= EPS:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= EPS:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _point_in_convex_hull(point, hull) -> bool:
    if len(hull) < 3:
        return False
    signs = []
    for index, a in enumerate(hull):
        b = hull[(index + 1) % len(hull)]
        cross = (b[0] - a[0]) * (point[1] - a[1]) - (
            b[1] - a[1]) * (point[0] - a[0])
        if abs(cross) > EPS:
            signs.append(cross > 0)
    return not signs or all(sign == signs[0] for sign in signs)


class GreedyPlanner:
    """Choose a valid placement for each incoming box in arrival order."""

    def __init__(self, spec: PalletSpec, *, first_fit: bool = False) -> None:
        self.spec = spec
        self._first_fit = first_fit
        self._placements: dict[str, list[Placement]] = {"A": [], "B": []}
        self._box_ids: set[str] = set()

    def place(self, box_id: str, size_mm: tuple[float, float, float]) -> Placement | None:
        """Return and record a simulated placement if either pallet can fit the box."""
        options = self.candidates(box_id, size_mm)
        if not options:
            return None
        best = options[0]
        self.confirm(best)
        return best

    def snapshot(self) -> dict[str, tuple[Placement, ...]]:
        return {key: tuple(rows) for key, rows in self._placements.items()}

    def release(self, destination: str) -> None:
        """Free one slot while retaining the history of completed IDs."""
        self._placements[destination].clear()

    def confirm(self, placement: Placement) -> None:
        placed = self._placements[placement.destination]
        if placement.box_id in self._box_ids or not self._valid_candidate(placement, placed):
            raise ValueError("duplicate or infeasible placement")
        placed.append(placement)
        self._box_ids.add(placement.box_id)

    def candidates(self, box_id: str, size_mm: tuple[float, float, float]) -> list[Placement]:
        """Best geometry per pallet in policy order, without occupying a slot."""
        if not isinstance(box_id, str) or not box_id.strip():
            raise ValueError("box_id must be a non-empty string")
        if box_id in self._box_ids:
            raise ValueError(f"duplicate box_id: {box_id}")
        if not isinstance(size_mm, tuple) or len(size_mm) != 3:
            raise ValueError("size_mm must be a (length, width, height) tuple")
        if any(not _positive_finite(value) for value in size_mm):
            raise ValueError("box dimensions must be finite and positive")

        candidates = []
        for destination in self._placements:
            candidate = self._best_on_pallet(destination, box_id, size_mm)
            if candidate is not None:
                candidates.append(candidate)
        if not self._first_fit:
            candidates.sort(key=lambda p: (p.z_mm, len(self._placements[p.destination]), p.destination))
        return candidates

    def _best_on_pallet(
        self, destination: str, box_id: str, size_mm: tuple[float, float, float]
    ) -> Placement | None:
        length, width, height = map(float, size_mm)
        rotations = [(length, width, 0)]
        if abs(length - width) > EPS:
            rotations.append((width, length, 90))
        placed = self._placements[destination]
        best: tuple[tuple[float, ...], Placement] | None = None
        for dx, dy, rotation in rotations:
            xs, ys, zs = self._candidate_coordinates(placed, dx, dy)
            for z in zs:
                if z + height > self.spec.max_height_mm + EPS:
                    break
                if best is not None and z > best[0][0]:
                    break
                for y in ys:
                    for x in xs:
                        candidate = Placement(
                            box_id, destination, x, y, z, dx, dy, height, rotation,
                            self.spec.gap_mm,
                        )
                        if not self._valid_candidate(candidate, placed):
                            continue
                        contact = self._contact_score(candidate, placed)
                        key = (z, -contact, y, x, rotation)
                        if best is None or key < best[0]:
                            best = (key, candidate)
        return None if best is None else best[1]

    def _candidate_coordinates(
        self, placed: list[Placement], dx: float, dy: float
    ) -> tuple[list[float], list[float], list[float]]:
        s = self.spec
        x_max = s.width_mm - s.margin_mm - dx
        y_max = s.depth_mm - s.margin_mm - dy
        xs = {s.margin_mm, x_max}
        ys = {s.margin_mm, y_max}
        zs = {0.0}
        for item in placed:
            xs.update((item.x_mm, item.x_mm + item.length_mm + s.gap_mm,
                       item.x_mm - s.gap_mm - dx))
            ys.update((item.y_mm, item.y_mm + item.width_mm + s.gap_mm,
                       item.y_mm - s.gap_mm - dy))
            if s.min_support_ratio < 1.0 - EPS:
                xs.update((item.x_mm + item.length_mm - dx,
                           item.x_mm + (item.length_mm - dx) / 2))
                ys.update((item.y_mm + item.width_mm - dy,
                           item.y_mm + (item.width_mm - dy) / 2))
            zs.add(item.z_mm + item.height_mm)
        xs = {max(s.margin_mm, min(x_max, value)) for value in xs if x_max >= s.margin_mm - EPS}
        ys = {max(s.margin_mm, min(y_max, value)) for value in ys if y_max >= s.margin_mm - EPS}
        return sorted(xs), sorted(ys), sorted(zs)

    def _valid_candidate(self, candidate: Placement, placed: list[Placement]) -> bool:
        s = self.spec
        if (
            candidate.x_mm < s.margin_mm - EPS
            or candidate.y_mm < s.margin_mm - EPS
            or candidate.x_mm + candidate.length_mm > s.width_mm - s.margin_mm + EPS
            or candidate.y_mm + candidate.width_mm > s.depth_mm - s.margin_mm + EPS
        ):
            return False
        gap = s.gap_mm
        for other in placed:
            if _overlap(candidate.z_mm, candidate.z_mm + candidate.height_mm,
                        other.z_mm, other.z_mm + other.height_mm) <= EPS:
                continue
            separated = (
                candidate.x_mm + candidate.length_mm + gap <= other.x_mm + EPS
                or other.x_mm + other.length_mm + gap <= candidate.x_mm + EPS
                or candidate.y_mm + candidate.width_mm + gap <= other.y_mm + EPS
                or other.y_mm + other.width_mm + gap <= candidate.y_mm + EPS
            )
            if not separated:
                return False
        return self._supported(candidate, placed)

    def _supported(self, candidate: Placement, placed: list[Placement]) -> bool:
        """Check support area and footprint center against the support hull."""

        if candidate.z_mm <= EPS:
            return True
        rectangles = self._support_rectangles(candidate, placed)
        if not rectangles:
            return False
        footprint = candidate.length_mm * candidate.width_mm
        if _rectangle_union_area(rectangles) + EPS < footprint * self.spec.min_support_ratio:
            return False
        corners = [corner for x0, x1, y0, y1 in rectangles
                   for corner in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))]
        center = (candidate.x_mm + candidate.length_mm / 2,
                  candidate.y_mm + candidate.width_mm / 2)
        return _point_in_convex_hull(center, _convex_hull(corners))

    def _support_rectangles(self, candidate, placed):
        rectangles = []
        candidate_x1 = candidate.x_mm + candidate.length_mm
        candidate_y1 = candidate.y_mm + candidate.width_mm
        for item in placed:
            if abs(item.z_mm + item.height_mm - candidate.z_mm) > EPS:
                continue
            x0 = max(candidate.x_mm, item.x_mm)
            x1 = min(candidate_x1, item.x_mm + item.length_mm)
            y0 = max(candidate.y_mm, item.y_mm)
            y1 = min(candidate_y1, item.y_mm + item.width_mm)
            if x1 - x0 > EPS and y1 - y0 > EPS:
                rectangles.append((x0, x1, y0, y1))
        return rectangles

    def _contact_score(self, candidate: Placement, placed: list[Placement]) -> float:
        score = (candidate.length_mm * candidate.width_mm if candidate.z_mm <= EPS
                 else _rectangle_union_area(self._support_rectangles(candidate, placed)))
        if self.spec.min_support_ratio >= 1.0 - EPS:
            return score

        # Pallet edges are virtual packing faces, not load-bearing walls.
        # A positive edge margin keeps boxes away from these physical edges.
        margin = 0.
        if abs(candidate.x_mm - margin) <= EPS:
            score += candidate.width_mm * candidate.height_mm
        if abs(candidate.x_mm + candidate.length_mm - (self.spec.width_mm - margin)) <= EPS:
            score += candidate.width_mm * candidate.height_mm
        if abs(candidate.y_mm - margin) <= EPS:
            score += candidate.length_mm * candidate.height_mm
        if abs(candidate.y_mm + candidate.width_mm - (self.spec.depth_mm - margin)) <= EPS:
            score += candidate.length_mm * candidate.height_mm

        # Clearance-aligned sides are virtual packing affinity, not support.
        for item in placed:
            z_overlap = _overlap(candidate.z_mm, candidate.z_mm + candidate.height_mm,
                                 item.z_mm, item.z_mm + item.height_mm)
            if z_overlap <= EPS:
                continue
            y_overlap = _overlap(candidate.y_mm, candidate.y_mm + candidate.width_mm,
                                 item.y_mm, item.y_mm + item.width_mm)
            x_at_gap = (
                abs(candidate.x_mm + candidate.length_mm + self.spec.gap_mm - item.x_mm) <= EPS
                or abs(item.x_mm + item.length_mm + self.spec.gap_mm - candidate.x_mm) <= EPS
            )
            if x_at_gap and y_overlap > EPS:
                score += z_overlap * y_overlap
            x_overlap = _overlap(candidate.x_mm, candidate.x_mm + candidate.length_mm,
                                 item.x_mm, item.x_mm + item.length_mm)
            y_at_gap = (
                abs(candidate.y_mm + candidate.width_mm + self.spec.gap_mm - item.y_mm) <= EPS
                or abs(item.y_mm + item.width_mm + self.spec.gap_mm - candidate.y_mm) <= EPS
            )
            if y_at_gap and x_overlap > EPS:
                score += z_overlap * x_overlap
        return score


def _first_fit(spec: PalletSpec) -> GreedyPlanner:
    return GreedyPlanner(spec, first_fit=True)


PLANNERS: dict[str, Callable[[PalletSpec], GreedyPlanner]] = {"greedy": GreedyPlanner, "first_fit": _first_fit}
