"""Register vision backends here. All produce measured, identified parcel outlines."""
from .parcel_vision import ParcelDetector
from .top_pose.adapter import build_pose


def build_opencv(catalog, mapper, background, perception, common, **kwargs):
    return ParcelDetector(
        catalog, mapper, background, min_area_px=perception.get("min_area_px", 150), **common
    )


VISION_BACKENDS = {"opencv": build_opencv, "yolo_pose": build_pose}


def make_parcel_detector(
    catalog,
    mapper,
    background,
    settings,
    *,
    model_path_base=None,
    predictor=None,
):
    """Create the configured detector; OpenCV remains the absent/default mode."""
    perception = settings.get("perception") or {}
    if not isinstance(perception, dict):
        raise ValueError("perception settings must be an object")
    backend = perception.get("backend", "opencv")
    common = {
        "size_tolerance": settings["size_tolerance"],
        "difference_threshold": settings["difference_threshold"],
        "catalog_size_authoritative": settings.get("catalog_size_authoritative", False),
        "marker_mode": settings.get("marker_mode", "qr"),
    }
    if backend not in VISION_BACKENDS:
        raise ValueError(f"unknown perception backend: {backend}")
    return VISION_BACKENDS[backend](
        catalog, mapper, background, perception, common,
        model_path_base=model_path_base, predictor=predictor,
    )
