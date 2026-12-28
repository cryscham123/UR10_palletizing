"""Each camera yields (BGR frame, optional synchronized marker frame)."""
from contextlib import closing
from pathlib import Path
import math

import cv2
import numpy as np

from .aruco_trial import dictionary
from .frame_camera import FrameCamera


def load_image(path):
    raw = Path(path).read_bytes()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if frame is None:
        raise ValueError(f"이미지를 읽을 수 없습니다 — {path}")
    return frame


def demo_background():
    return np.zeros((240, 560, 3), np.uint8)


def demo_frames(camera):
    frame = demo_background()
    for marker_id, x, y, length, width in (
        (1, 40, 45, 100, 80), (2, 215, 85, 120, 100), (3, 410, 55, 100, 80)
    ):
        cv2.rectangle(frame, (x, y), (x + length, y + width), (180, 180, 180), -1)
        marker = cv2.aruco.generateImageMarker(dictionary(), marker_id, 36)
        frame[y+12:y+58, x+14:x+60] = 255
        frame[y+17:y+53, x+19:x+55] = marker[:, :, None]
    yield frame, None


def image_frames(camera):
    yield load_image(camera["image_path"]), None


def published_frames(camera):
    age = float(camera.get("max_age_s", 2))
    if not math.isfinite(age) or age <= 0:
        raise ValueError("max_age_s는 유한한 양수여야 합니다")
    with closing(FrameCamera(camera["frame_path"], age,
                             expected_size=(camera["width"], camera["height"]),
                             load_native=camera.get("native_qr", False))) as source:
        while True:
            frame = source.read(wait_new=True)
            yield frame, source.native_frame


def usb_frames(camera):
    index = camera["index"]
    if type(index) is not int or index < 0:
        raise ValueError("카메라 번호는 0 이상의 정수여야 합니다")
    capture = cv2.VideoCapture(index)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"USB 카메라 {index}번을 열 수 없습니다")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, camera["width"])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, camera["height"])
        while True:
            for _ in range(camera.get("flush_frames", 5)):
                capture.grab()
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("USB 카메라 프레임을 읽을 수 없습니다")
            yield frame, None
    finally:
        capture.release()


CAMERAS = {"demo": demo_frames, "image": image_frames, "usb": usb_frames, "frame": published_frames}
