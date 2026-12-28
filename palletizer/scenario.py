"""Read a scenario's box arrivals, scheduled trucks, and environment."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

from .planning import PalletSpec


@dataclass(frozen=True)
class Box:
    box_id: str
    arrival_time_s: float
    length_mm: float
    width_mm: float
    height_mm: float
    lateral_mm: float
    yaw_deg: float

    @property
    def size_mm(self) -> tuple[float, float, float]:
        return self.length_mm, self.width_mm, self.height_mm


@dataclass(frozen=True)
class Truck:
    truck_id: str
    arrival_time_s: float
    departure_time_s: float
    pallet_capacity: int


@dataclass(frozen=True)
class Environment:
    duration_s: float
    belt_speed_mm_s: float
    belt_width_mm: float
    visible_start_mm: float
    pick_start_mm: float
    pick_end_mm: float
    pick_time_s: float
    place_time_s: float
    replacement_time_s: float
    buffer_capacity: int
    pallet: PalletSpec


@dataclass(frozen=True)
class Scenario:
    boxes: tuple[Box, ...]
    trucks: tuple[Truck, ...]
    environment: Environment


def _number(name: str, value, *, minimum: float | None = None, positive: bool = False) -> float:
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    return number


def _capacity(name: str, value: int, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _box(row: dict[str, str], environment: Environment) -> Box:
    box = Box(
        row["box_id"].strip(),
        _number("arrival_time_s", row["arrival_time_s"], minimum=0),
        _number("length_mm", row["length_mm"], positive=True),
        _number("width_mm", row["width_mm"], positive=True),
        _number("height_mm", row["height_mm"], positive=True),
        _number("lateral_mm", row["lateral_mm"], minimum=0),
        _number("yaw_deg", row["yaw_deg"]),
    )
    yaw = math.radians(box.yaw_deg % 360)
    half_width = (box.length_mm * abs(math.sin(yaw)) + box.width_mm * abs(math.cos(yaw))) / 2
    if (box.lateral_mm - half_width < -1e-7
            or box.lateral_mm + half_width > environment.belt_width_mm + 1e-7):
        raise ValueError("lateral_mm and yaw_deg place part of the box outside the belt")
    return box


def _truck(row: dict[str, str]) -> Truck:
    arrival = _number("arrival_time_s", row["arrival_time_s"], minimum=0)
    departure = _number("departure_time_s", row["departure_time_s"], positive=True)
    if departure <= arrival:
        raise ValueError("departure_time_s must be after arrival_time_s")
    try:
        capacity = int(row["pallet_capacity"])
    except ValueError as exc:
        raise ValueError("pallet_capacity must be a positive integer") from exc
    return Truck(row["truck_id"].strip(), arrival, departure,
                 _capacity("pallet_capacity", capacity, minimum=1))


def _arrivals(path: Path, columns: tuple[str, ...], parse):
    arrivals = []
    seen_ids = set()
    id_field = columns[0]
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        try:
            header = reader.fieldnames
            if header is None or len(header) != len(columns) or set(header) != set(columns):
                raise ValueError(f"expected columns {', '.join(columns)}")
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("row has the wrong number of fields")
                event_id = row[id_field].strip()
                if not event_id:
                    raise ValueError(f"{id_field} must be nonempty")
                if event_id in seen_ids:
                    raise ValueError(f"duplicate {id_field} {event_id!r}")
                arrivals.append(parse(row))
                seen_ids.add(event_id)
        except (csv.Error, ValueError) as exc:
            raise ValueError(f"{path}:{max(reader.line_num, 1)}: {exc}") from exc
    return tuple(sorted(arrivals, key=lambda item: item.arrival_time_s))


def _environment(path: Path) -> Environment:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        keys = {field.name for field in fields(Environment)}
        missing = keys - data.keys()
        unexpected = data.keys() - keys
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing fields {', '.join(sorted(missing))}")
            if unexpected:
                details.append(f"unexpected fields {', '.join(sorted(unexpected))}")
            raise ValueError(", ".join(details))
        quantities = {}
        for name in keys - {"buffer_capacity", "pallet"}:
            value = data[name]
            if not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a JSON number")
            quantities[name] = _number(
                name, value, minimum=0,
                positive=name in {"duration_s", "belt_speed_mm_s", "belt_width_mm",
                                 "pick_time_s", "place_time_s"},
            )
        if not quantities["visible_start_mm"] <= quantities["pick_start_mm"] < quantities["pick_end_mm"]:
            raise ValueError("expected visible_start_mm <= pick_start_mm < pick_end_mm")
        return Environment(
            **quantities,
            buffer_capacity=_capacity("buffer_capacity", data["buffer_capacity"], minimum=0),
            pallet=PalletSpec(**data["pallet"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_scenario(dataset: Path, environment: Path) -> Scenario:
    """Load CSV rows in arrival order, retaining input order for equal times.

    The box center enters at belt x=0. Lateral distance is measured from the
    belt edge, with yaw measured from the belt's forward axis.
    """
    settings = _environment(Path(environment))
    dataset = Path(dataset)
    boxes = _arrivals(dataset / "boxes.csv", tuple(field.name for field in fields(Box)),
                      lambda row: _box(row, settings))
    trucks = _arrivals(dataset / "trucks.csv", tuple(field.name for field in fields(Truck)), _truck)
    return Scenario(boxes, trucks, settings)
