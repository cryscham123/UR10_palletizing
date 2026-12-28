"""Read one observation at a time. Each forecast starts with two empty virtual pallets."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from itertools import islice

import cv2
import numpy as np

from .cameras import CAMERAS, demo_background, load_image
from .config import read_json
from .parcel_catalog import ParcelCatalog
from .planning import PLANNERS, PalletSpec
from .perception import make_parcel_detector
from .vision import PlaneMapper, is_preview_candidate


def scene(settings):
    if settings["camera"]["source"] == "demo":
        mapper = PlaneMapper(np.diag([0.001, 0.001, 1.0]), 0.06, [0, 0, 0])
        return mapper, demo_background(), None
    if not settings.get("calibration_path") or not settings.get("background_path"):
        raise ValueError("실제 입력에는 보정과 빈 배경이 필요합니다. --config 또는 --smart-fac을 지정하세요")
    mapper = PlaneMapper.from_calib(read_json(settings["calibration_path"]))
    background = load_image(settings["background_path"])
    polygon = settings.get("polygon_xy")
    roi = None
    if polygon is not None:
        points = np.asarray(polygon, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all()):
            raise ValueError("polygon_xy에는 평면 좌표 [x, y]가 세 개 이상 필요합니다")
        roi = np.zeros(background.shape[:2], np.uint8)
        cv2.fillPoly(roi, [np.rint(mapper.xy_to_px(points)).astype(np.int32)], 255)
        if not roi.any():
            raise ValueError("지정한 관심 영역이 이미지 밖에 있습니다")
    return mapper, background, roi


def plan_snapshot(items, planner):
    """Use ID order for reproducible comparisons within one camera snapshot."""
    counts = Counter(item.extra["box_id"] for item in items)
    results = []
    for item in sorted(items, key=lambda item: item.extra["box_id"]):
        box_id = item.extra["box_id"]
        row = {"box_id": box_id, "source": item.extra["detection_source"],
               "center_xy_m": item.center_xy.tolist(), "yaw_rad": item.box_yaw}
        if counts[box_id] > 1:
            row["reason"] = "duplicate box ID"
        elif not item.extra["registered"]:
            row["reason"] = "unregistered marker"
        elif not is_preview_candidate(item):
            row["reason"] = item.reason
        else:
            placement = planner.place(box_id, tuple(item.extra["size_mm"]))
            if placement:
                row["placement"] = asdict(placement)
            else:
                row["reason"] = "no feasible placement found"
        results.append(row)
    return results


def previews(settings, frames=1):
    if frames < 1:
        raise ValueError("프레임 수는 1 이상이어야 합니다")
    camera = settings["camera"].copy()
    source = camera["source"]
    if source not in CAMERAS or settings["planner"] not in PLANNERS:
        raise ValueError(f"지원하지 않는 카메라 또는 알고리즘 — {source}, {settings['planner']}")
    spec = PalletSpec(**settings["pallet"])
    catalog = ParcelCatalog.load(settings["catalog_path"])
    mapper, background, roi = scene(settings)
    height, width = background.shape[:2]
    camera.setdefault("width", width)
    camera.setdefault("height", height)
    detector = make_parcel_detector(catalog, mapper, background, settings)
    with closing(CAMERAS[source](camera)) as stream:
        for number, (frame, native) in enumerate(islice(stream, frames), start=1):
            if frame.shape != background.shape:
                raise ValueError(f"입력과 배경 해상도가 다릅니다 — {frame.shape} / {background.shape}")
            items = detector.detect(frame, roi=roi, qr_frame=native)
            planner = PLANNERS[settings["planner"]](spec)
            yield {
                "mode": "preview", "frame": number, "camera": source,
                "vision": settings["perception"]["backend"], "planner": settings["planner"],
                "boxes": plan_snapshot(items, planner), "rejections": detector.last_rejections,
            }
