"""Editable parcel registry used by QR labels and parcel detection.

The QR payload contains only ``box_id``. Dimensions and any legacy destination
are looked up here. Catalog entries without a destination are unassigned.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


_SAFE_ID = re.compile(r"^[A-Z][A-Z0-9_-]{1,31}$")
_SAFE_KIND = re.compile(r"^[A-Z][A-Z0-9_-]{0,31}$")
_DESTINATIONS = {"SEOUL", "GYEONGGI", "INCHEON", "UNASSIGNED"}


@dataclass(frozen=True)
class ParcelSpec:
    box_id: str
    kind: str
    destination: str
    length_mm: float
    width_mm: float
    height_mm: float

    @property
    def size_mm(self) -> tuple[float, float, float]:
        return (self.length_mm, self.width_mm, self.height_mm)


class ParcelCatalog:
    """Validated, immutable view of ``parcels.json``."""

    def __init__(self, *, boxes, types, qr_label_total_mm: float, source: Path):
        self.boxes = MappingProxyType(dict(boxes))
        self.types = MappingProxyType(dict(types))
        self.qr_label_total_mm = float(qr_label_total_mm)
        self.source = Path(source)

    @classmethod
    def load(cls, path) -> "ParcelCatalog":
        source = Path(path)
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load parcel catalog: {source}") from exc
        if not isinstance(raw, dict) or raw.get("version") != 1:
            raise ValueError("parcel catalog version must be 1")

        total_mm = _positive_number(raw.get("qr_label_total_mm"), "qr_label_total_mm")
        raw_types = raw.get("types")
        if not isinstance(raw_types, dict) or not raw_types:
            raise ValueError("types must be a non-empty object")
        types = {}
        common_heights = set()
        for kind, dims in raw_types.items():
            if not isinstance(kind, str) or not _SAFE_KIND.fullmatch(kind):
                raise ValueError(f"unsafe parcel kind: {kind!r}")
            if not isinstance(dims, (list, tuple)) or len(dims) != 3:
                raise ValueError(f"type {kind} must contain [length, width, height]")
            length, width, height = (
                _positive_number(value, f"types.{kind}[{index}]")
                for index, value in enumerate(dims)
            )
            if length < width:
                raise ValueError(f"type {kind} length must be >= width")
            types[kind] = (length, width, height)
            common_heights.add(height)
        if common_heights != {60.0}:
            raise ValueError("all registered parcel types must have height 60 mm")

        raw_boxes = raw.get("boxes")
        if not isinstance(raw_boxes, list) or not raw_boxes:
            raise ValueError("boxes must be a non-empty array")
        boxes = {}
        for entry in raw_boxes:
            if not isinstance(entry, dict):
                raise ValueError("each box entry must be an object")
            box_id = entry.get("id")
            kind = entry.get("type")
            destination = entry.get("destination", "UNASSIGNED")
            if not isinstance(box_id, str) or not _SAFE_ID.fullmatch(box_id):
                raise ValueError(f"unsafe box id: {box_id!r}")
            if box_id in boxes:
                raise ValueError(f"duplicate box id: {box_id}")
            if kind not in types:
                raise ValueError(f"unknown parcel type for {box_id}: {kind!r}")
            if destination not in _DESTINATIONS:
                raise ValueError(f"unknown destination for {box_id}: {destination!r}")
            length, width, height = types[kind]
            boxes[box_id] = ParcelSpec(
                box_id=box_id,
                kind=kind,
                destination=destination,
                length_mm=length,
                width_mm=width,
                height_mm=height,
            )
        return cls(boxes=boxes, types=types, qr_label_total_mm=total_mm, source=source)

    def resolve(self, text: str) -> ParcelSpec | None:
        """Resolve an exact QR payload; case/whitespace are intentionally strict."""
        return self.boxes.get(text) if isinstance(text, str) else None


def _positive_number(value, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return value
