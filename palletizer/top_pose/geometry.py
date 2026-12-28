"""상자 윗면 꼭짓점의 순서 정규화, 검증 및 픽셀 기하 계산."""
from __future__ import annotations

import math

import numpy as np


_EPSILON = 1e-9


def _points_array(points):
    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("corners must be a numeric (4, 2) array") from None
    if array.shape != (4, 2):
        raise ValueError("corners must have shape (4, 2)")
    if not np.isfinite(array).all():
        raise ValueError("corners must contain only finite values")
    return array


def _signed_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _canonical_indices(points):
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    indices = np.argsort(angles, kind="stable")
    ordered = points[indices]
    if _signed_area(ordered) < 0:
        indices = indices[::-1]
        ordered = points[indices]
    first = int(np.lexsort((ordered[:, 0], ordered[:, 1]))[0])
    return np.roll(indices, -first)


def canonical_corners(points):
    """Return four points clockwise on screen, starting at topmost/leftmost.

    Screen coordinates have a downward-positive y axis, so a positive shoelace
    area denotes the required visual clockwise direction.
    """
    array = _points_array(points)
    distances = np.linalg.norm(array[:, None, :] - array[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances <= _EPSILON):
        raise ValueError("corners must be distinct")
    return array[_canonical_indices(array)].copy()


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _orientation(a, b, c):
    return _cross(b - a, c - a)


def _on_segment(a, b, point):
    return (
        min(a[0], b[0]) - _EPSILON <= point[0] <= max(a[0], b[0]) + _EPSILON
        and min(a[1], b[1]) - _EPSILON <= point[1] <= max(a[1], b[1]) + _EPSILON
    )


def _segments_intersect(a, b, c, d):
    turns = (_orientation(a, b, c), _orientation(a, b, d),
             _orientation(c, d, a), _orientation(c, d, b))
    if turns[0] * turns[1] < -_EPSILON and turns[2] * turns[3] < -_EPSILON:
        return True
    return any(
        abs(turn) <= _EPSILON and _on_segment(start, end, point)
        for turn, start, end, point in (
            (turns[0], a, b, c), (turns[1], a, b, d),
            (turns[2], c, d, a), (turns[3], c, d, b),
        )
    )


def _invalid(reason, corners):
    try:
        array = np.asarray(corners, dtype=float)
        output_corners = array.tolist() if np.isfinite(array).all() else None
    except (TypeError, ValueError):
        output_corners = None
    return {
        "geometry_valid": False,
        "failure_reason": reason,
        "width_px": None,
        "height_px": None,
        "center_x": None,
        "center_y": None,
        "rotation_deg": None,
        "corners": output_corners,
        "keypoint_confidence": None,
    }


def _diagonal_intersection(points):
    origin = points[0]
    first = points[2] - origin
    other_origin = points[1]
    second = points[3] - other_origin
    denominator = _cross(first, second)
    scale = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.0)
    if abs(denominator) <= _EPSILON * scale:
        return None
    distance = _cross(other_origin - origin, second) / denominator
    return origin + distance * first


def _mean_direction(first, opposite):
    first = first / np.linalg.norm(first)
    opposite = -opposite / np.linalg.norm(opposite)
    direction = first + opposite
    length = float(np.linalg.norm(direction))
    if length <= _EPSILON:
        return None
    return direction / length


def analyze_corners(
    corners,
    image_shape=None,
    keypoint_confidence=None,
    *,
    min_keypoint_confidence=0.25,
    min_area_px=50,
):
    """Validate one top-face quadrilateral and derive its image geometry."""
    try:
        points = np.asarray(corners, dtype=float)
    except (TypeError, ValueError):
        return _invalid("invalid_shape", corners)
    if points.shape != (4, 2):
        return _invalid("invalid_shape", corners)
    if not np.isfinite(points).all():
        return _invalid("non_finite", corners)

    if not math.isfinite(float(min_area_px)) or float(min_area_px) < 0:
        raise ValueError("min_area_px must be a finite non-negative number")
    threshold = float(min_keypoint_confidence)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("min_keypoint_confidence must be between 0 and 1")

    pair_distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(pair_distances, np.inf)
    if np.any(pair_distances <= _EPSILON):
        return _invalid("duplicate_corner", corners)

    if keypoint_confidence is not None:
        try:
            confidence = np.asarray(keypoint_confidence, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return _invalid("invalid_keypoint_confidence", corners)
        if confidence.shape != (4,) or not np.isfinite(confidence).all():
            return _invalid("invalid_keypoint_confidence", corners)
        if np.any(confidence < threshold):
            return _invalid("low_keypoint_confidence", corners)

    if _segments_intersect(points[0], points[1], points[2], points[3]) or _segments_intersect(
        points[1], points[2], points[3], points[0]
    ):
        return _invalid("self_intersection", corners)

    turns = np.array([
        _orientation(points[index], points[(index + 1) % 4], points[(index + 2) % 4])
        for index in range(4)
    ])
    turn_scale = max(float(np.max(pair_distances[np.isfinite(pair_distances)])) ** 2, 1.0)
    if np.any(np.abs(turns) <= _EPSILON * turn_scale) or not (
        np.all(turns > 0) or np.all(turns < 0)
    ):
        return _invalid("non_convex", corners)

    area = abs(_signed_area(points))
    if area < float(min_area_px):
        return _invalid("area_too_small", corners)

    if image_shape is not None:
        try:
            height, width = int(image_shape[0]), int(image_shape[1])
        except (TypeError, ValueError, IndexError):
            raise ValueError("image_shape must contain positive height and width") from None
        if height <= 0 or width <= 0:
            raise ValueError("image_shape must contain positive height and width")
        if (
            np.any(points[:, 0] < 0)
            or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] < 0)
            or np.any(points[:, 1] >= height)
        ):
            return _invalid("outside_image", corners)

    canonical_indices = _canonical_indices(points)
    ordered = points[canonical_indices].copy()
    center = _diagonal_intersection(ordered)
    if center is None or not np.isfinite(center).all():
        return _invalid("parallel_diagonals", corners)

    edges = np.roll(ordered, -1, axis=0) - ordered
    lengths = np.linalg.norm(edges, axis=1)
    pair_lengths = np.array([(lengths[0] + lengths[2]) / 2,
                             (lengths[1] + lengths[3]) / 2])
    width_pair = int(pair_lengths[1] > pair_lengths[0])
    if width_pair == 0:
        direction = _mean_direction(edges[0], edges[2])
    else:
        direction = _mean_direction(edges[1], edges[3])
    if direction is None:
        return _invalid("unstable_axis_direction", corners)

    rotation = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    rotation = (rotation + 90.0) % 180.0 - 90.0
    return {
        "geometry_valid": True,
        "failure_reason": None,
        "width_px": float(pair_lengths[width_pair]),
        "height_px": float(pair_lengths[1 - width_pair]),
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "rotation_deg": float(rotation),
        "corners": ordered.tolist(),
        "keypoint_confidence": (
            confidence[canonical_indices].tolist()
            if keypoint_confidence is not None else None
        ),
    }
