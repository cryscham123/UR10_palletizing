"""QR detection and image-to-workcell plane mapping."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QR:
    text: str                  # 읽은 글자 ("" = 위치는 찾았지만 해독 실패)
    region: str | None         # SEOUL / GYEONGGI / INCHEON / None
    corners_px: np.ndarray     # (4,2) 좌상, 우상, 우하, 좌하 (QR 자기 기준)
    # 아래는 좌표 변환 후 채움
    center_xy: np.ndarray | None = None   # 로봇 XY [m]
    box_yaw: float | None = None          # 상자 긴 변 방향 [rad], -pi/2~pi/2
    side_mm: float | None = None          # 로봇 평면에서 잰 QR 한 변 길이
    ok: bool = True
    reason: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def center_px(self):
        return self.corners_px.mean(axis=0)


DOMAIN_NOT_VALIDATED = "real-cell parcel domain not validated"


def has_valid_footprint(item: QR) -> bool:
    """Include outline checks performed before the cell domain is validated."""
    return item.ok or item.reason == DOMAIN_NOT_VALIDATED


def is_preview_candidate(item: QR) -> bool:
    """Accept registered, consistent detections for preview planning."""
    return item.extra.get("registered") is True and has_valid_footprint(item)


def _detectors():
    dets = []
    if hasattr(cv2, "QRCodeDetectorAruco"):
        dets.append(cv2.QRCodeDetectorAruco())
    dets.append(cv2.QRCodeDetector())
    return dets


_DETS = None


def detect_qrs(frame) -> list[QR]:
    """프레임에서 QR 여러 개를 찾고 해독. 같은 QR이 두 검출기에서 중복되면 하나로."""
    global _DETS
    if _DETS is None:
        _DETS = _detectors()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    found: list[QR] = []
    for det in _DETS:
        try:
            ok, texts, pts, _ = det.detectAndDecodeMulti(gray)
        except cv2.error:
            continue
        if not ok or pts is None:
            continue
        for text, p in zip(texts, pts):
            p = np.asarray(p, dtype=np.float32).reshape(4, 2)
            c = p.mean(axis=0)
            dup = next((q for q in found if np.linalg.norm(q.center_px - c) < 0.3 * _side_px(p)), None)
            if dup:
                if not dup.text and text:          # 앞 검출기가 해독 못 한 걸 보충
                    dup.text = text
                continue
            found.append(QR(text=text or "", region=None, corners_px=p))
    for q in found:                                 # 해독 실패한 것은 확대해서 한 번 더
        if not q.text:
            q.text = _retry_decode(gray, q.corners_px)
    return found


def _side_px(p):
    return float(np.mean([np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]))


def _retry_decode(gray, corners):
    side = _side_px(corners)
    x0, y0 = np.maximum(corners.min(axis=0) - 0.3 * side, 0).astype(int)
    x1, y1 = (corners.max(axis=0) + 0.3 * side).astype(int)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return ""
    for scale in (2, 3, 4):
        enlarged=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        for detector in _detectors():
            text, _, _ = detector.detectAndDecode(enlarged)
            if text:
                return text
    # Current short box IDs use a version-1 (21-module) code. Re-sample only
    # detected geometry, and still require the QR decoder's valid payload.
    size=252
    destination=np.float32([[0,0],[size,0],[size,size],[0,size]])
    transform=cv2.getPerspectiveTransform(np.asarray(corners,np.float32),destination)
    flat=cv2.warpPerspective(gray,transform,(size,size),flags=cv2.INTER_CUBIC)
    values=np.array([[np.median(flat[r*12+3:r*12+9,c*12+3:c*12+9])for c in range(21)]for r in range(21)])
    threshold,_=cv2.threshold(values.astype(np.uint8),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    payloads=[]
    for limit in (threshold-10,threshold,threshold+10):
        modules=np.where(values>limit,255,0).astype(np.uint8)
        rendered=cv2.copyMakeBorder(cv2.resize(modules,None,fx=12,fy=12,interpolation=cv2.INTER_NEAREST),48,48,48,48,cv2.BORDER_CONSTANT,value=255)
        text,_,_=cv2.QRCodeDetector().detectAndDecode(rendered)
        if text:payloads.append(text)
    if len(payloads)>=2 and len(set(payloads))==1:
        return payloads[0]
    return ""



# ---------------------------------------------------------------- 이미지 → 로봇 좌표
def wrap_half_pi(a):
    """상자 방향은 180도 대칭이므로 -90~90도로 접는다 (손목을 덜 돌리게)."""
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a


class PlaneMapper:
    def __init__(self, H, z_top, ref_rotvec):
        self.H = np.asarray(H, dtype=np.float64)     # 이미지 px → 로봇 XY [m]
        if self.H.shape != (3, 3) or not np.isfinite(self.H).all():
            raise ValueError("H must be a finite 3x3 matrix")
        if np.linalg.matrix_rank(self.H) != 3:
            raise ValueError("H must be invertible")
        self.z_top = float(z_top)                    # 상자 윗면에 컵이 닿는 TCP 높이 [m]
        self.ref_rotvec = list(ref_rotvec)           # 컵이 아래를 보는 기준 자세

    @classmethod
    def from_calib(cls, calib):
        return cls(calib["H"], calib["z_top"], calib["ref_rotvec"])

    def px_to_xy(self, pts_px):
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def xy_to_px(self, xy):
        """로봇 XY [m] → 이미지 px (화면 표시·관심 영역용)."""
        if not hasattr(self, "_Hinv"):
            self._Hinv = np.linalg.inv(self.H)
        pts = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._Hinv).reshape(-1, 2)
