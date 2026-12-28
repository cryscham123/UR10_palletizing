"""Read only perception and simulation settings. Paths belong to their source profile."""
import json
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "configs" / "demo.json"


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON 객체가 필요합니다 — {path}")
    return value


def smart_fac_profile(root):
    """Read the final local smart_fac profile without importing any of its Python code."""
    cell = root / "cell"
    config = read_json(cell / "config.json")
    pose = read_json(cell / "parcel_pose_settings.json")
    keys = ("catalog_path", "background_path", "perception", "marker_mode", "pallet",
            "size_tolerance", "difference_threshold", "catalog_size_authoritative")
    settings = {key: pose[key] for key in keys}
    camera = config["camera"]
    settings["camera"] = {
        **camera, "source": "frame" if camera.get("frame_path") else "usb",
        "native_qr": pose.get("camera", {}).get("native_qr", False),
    }
    settings["calibration_path"] = "cell/calib.json"
    settings["polygon_xy"] = config["zone"]["polygon_xy"]
    return settings


def load_profile(config=None, smart_fac=None):
    if smart_fac:
        base = Path(smart_fac).resolve()
        settings = smart_fac_profile(base)
    else:
        path = Path(config or DEMO).resolve()
        base = path.parent
        settings = read_json(path)
    camera = settings["camera"]
    vision = settings.setdefault("perception", {})
    if not isinstance(camera, dict) or not isinstance(vision, dict):
        raise ValueError("camera와 perception은 JSON 객체여야 합니다")
    for group, keys in (
        (settings, ("catalog_path", "background_path", "calibration_path")),
        (camera, ("image_path", "frame_path")),
        (vision, ("model_path",)),
    ):
        for key in keys:
            if group.get(key):
                group[key] = str(base / group[key])
    settings.setdefault("size_tolerance", 0.15)
    settings.setdefault("difference_threshold", 25)
    settings.setdefault("marker_mode", "aruco")
    settings.setdefault("planner", "greedy")
    vision.setdefault("backend", "opencv")
    return settings
