"""Identify 4x4 ArUco markers against a parcel catalog."""

import cv2


def dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def identify(frame, catalog):
    detector = cv2.aruco.ArucoDetector(dictionary(), cv2.aruco.DetectorParameters())
    corners, ids, rejected = detector.detectMarkers(frame)
    rows = []
    if ids is not None:
        for points, number in zip(corners, ids.flatten()):
            marker_id = int(number)
            box_id = f"B{marker_id:02d}"
            spec = catalog.resolve(box_id)
            rows.append({
                "marker_id": marker_id,
                "box_id": box_id if spec else None,
                "registered": spec is not None,
                "destination": spec.destination if spec else None,
                "corners_px": points.reshape(4, 2).tolist(),
            })
    return rows, len(rejected)
