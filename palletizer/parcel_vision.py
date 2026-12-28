"""Conservative parcel footprint detection on a calibrated 60 mm top plane.

This detector never opens a camera or connects to a robot.  It compares a
caller-supplied frame with a fixed empty-workspace background, accepts only
quadrilateral footprints whose metric dimensions match a registered parcel
type, including touching boxes when their shared edges are observed, and then
associates markers inside each footprint. A marker can seed
a local foreground segmentation, but never supplies the parcel center or yaw.
Catalog dimensions validate measured geometry; they do not synthesize an outline.

RGB background differencing can include visible side faces and parallax.  For
that reason results remain ``ok=False`` until the main runtime explicitly calls
``validate_runtime_domain`` after checking the fixed camera, empty background,
single layer, separation, and 60 mm mapper plane on the real cell.  ``QR.side_mm``
is deliberately unused; ``corners_px`` is the physical box footprint.
"""
from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

from .parcel_catalog import ParcelCatalog
from .vision import DOMAIN_NOT_VALIDATED, QR, detect_qrs, has_valid_footprint, wrap_half_pi


class ParcelDetector:
    def __init__(
        self,
        catalog: ParcelCatalog,
        mapper,
        background,
        *,
        size_tolerance=0.2,
        min_area_px=150,
        difference_threshold=25,
        catalog_size_authoritative=False,
        marker_mode="qr",
    ):
        if not 0 < float(size_tolerance) < 1:
            raise ValueError("size_tolerance must be between 0 and 1")
        if int(min_area_px) <= 0:
            raise ValueError("min_area_px must be positive")
        if not 0 <= int(difference_threshold) <= 255:
            raise ValueError("difference_threshold must be between 0 and 255")
        bg = np.asarray(background)
        if bg.ndim not in (2, 3) or bg.size == 0:
            raise ValueError("background must be a non-empty image")
        if marker_mode not in ("qr","aruco"):raise ValueError("unknown marker mode")
        self.marker_mode=marker_mode
        self.catalog_size_authoritative = bool(catalog_size_authoritative)
        self.catalog = catalog
        self.mapper = mapper
        self.background = bg.copy()
        self.size_tolerance = float(size_tolerance)
        self.min_area_px = int(min_area_px)
        self.difference_threshold = int(difference_threshold)
        self.runtime_domain_validated = False
        self.last_rejections: list[dict] = []

    def validate_runtime_domain(
        self,
        *,
        plane_height_mm,
        fixed_camera,
        empty_background,
        single_layer_separated,
    ):
        """Arm movement eligibility after the main runtime validates the cell.

        This is an explicit domain declaration, not an image-based proof.  A
        moved camera or changed workspace background requires a new detector
        and another declaration.
        """
        expected = {dims[2] for dims in self.catalog.types.values()}
        valid_height = len(expected) == 1 and abs(float(plane_height_mm) - next(iter(expected))) <= 1.0
        self.runtime_domain_validated = bool(
            valid_height and fixed_camera and empty_background and single_layer_separated
        )
        if not self.runtime_domain_validated:
            raise ValueError("parcel detector domain validation failed")

    def _detect_markers(self, frame, qr_frame):
        marker_frame = frame if qr_frame is None else np.asarray(qr_frame)
        if self.marker_mode == "aruco":
            from .aruco_trial import identify
            rows, _ = identify(marker_frame, self.catalog)
            markers = [
                QR(
                    text=row["box_id"] or f"ARUCO-{row['marker_id']}",
                    region=None,
                    corners_px=np.asarray(row["corners_px"], np.float32),
                )
                for row in rows
            ]
        else:
            markers = detect_qrs(marker_frame)
        if qr_frame is not None:
            if marker_frame.ndim not in (2, 3) or marker_frame.size == 0:
                raise ValueError("qr_frame must be a non-empty image")
            scale = np.array(
                [frame.shape[1] / marker_frame.shape[1],
                 frame.shape[0] / marker_frame.shape[0]],
                dtype=np.float32,
            )
            for marker in markers:
                marker.corners_px = np.asarray(marker.corners_px, np.float32) * scale
        return markers

    def detect(self, frame, roi=None, qr_frame=None) -> list[QR]:
        frame = np.asarray(frame)
        if frame.shape != self.background.shape or frame.dtype != self.background.dtype:
            raise ValueError("frame must have the same shape and dtype as background")
        self.last_rejections = []
        qr_detections = self._detect_markers(frame, qr_frame)

        used_qrs: set[int] = set()
        mask = self._difference_mask(frame, roi)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < self.min_area_px:
                continue
            inside = [
                (index, qr) for index, qr in enumerate(qr_detections)
                if cv2.pointPolygonTest(contour, tuple(map(float, qr.center_px)), False) >= 0
            ]
            if len(inside) > 1:
                split = self._split_marker_group(frame, inside, qr_detections, roi)
                if split:
                    results.extend(split)
                    # The helper reports unresolved/unknown markers explicitly.
                    used_qrs.update(index for index, _ in inside)
                    continue
            candidate = self._candidate(contour)
            if len(inside)==1:
                qr=inside[0][1];spec=self.catalog.resolve(qr.text)
                if spec is not None and (candidate is None or
                        not self._marker_inside(candidate[0],qr) or
                        (candidate[2] == spec.kind and
                         not self._matches_local_exterior_size(candidate,spec))):
                    candidate=self._local_marker_candidate(frame,qr,spec)
            if candidate is None:
                for index, qr in inside:
                    used_qrs.add(index)
                    self._reject("registered QR has no reliable parcel footprint", qr.text)
                continue
            corners_px, corners_xy, kind, size_mm, center_xy, yaw = candidate
            for index, _ in inside:
                used_qrs.add(index)
            results.append(self._make_result(
                corners_px, corners_xy, kind, size_mm, center_xy, yaw, inside
            ))

        for index, qr in enumerate(qr_detections):
            if index not in used_qrs and self.catalog.resolve(qr.text) is not None:
                self._reject("registered QR is outside every reliable parcel footprint", qr.text)
        self._reject_overlapping_results(results)
        return results

    def _reject_overlapping_results(self, results):
        """Check accepted outlines across all foreground components as well."""
        conflicts = set()
        for index, first in enumerate(results):
            if not has_valid_footprint(first):
                continue
            for other_index, second in enumerate(results[:index]):
                if not has_valid_footprint(second):
                    continue
                a, b = np.float32(first.corners_px), np.float32(second.corners_px)
                overlap, _ = cv2.intersectConvexConvex(a, b)
                smaller = min(cv2.contourArea(a), cv2.contourArea(b))
                if smaller <= 0 or overlap / smaller > .05:
                    conflicts.update((index, other_index))
        for index in conflicts:
            item = results[index]
            item.ok = False
            item.reason = 'measured parcel footprints overlap'
            self._reject(item.reason, item.text)

    def _split_marker_group(self, frame, inside, all_markers, roi):
        """Separate a merged foreground using marker-seeded observed exteriors."""
        proposed = []
        for index, marker in inside:
            spec = self.catalog.resolve(marker.text)
            if spec is None:
                self._reject('unregistered marker in touching parcel group', marker.text)
                continue
            others = [other for other_index, other in enumerate(all_markers)
                      if other_index != index]
            rejection_start = len(self.last_rejections)
            candidate = self._local_marker_candidate(frame, marker, spec,
                                                       excluded_markers=others)
            if candidate is None:
                if not any(row['box_id'] == marker.text for row in self.last_rejections[rejection_start:]):
                    self._reject('no measured exterior for this touching parcel', marker.text)
                continue
            # Check geometric bounds before rasterization can clip an invalid edge.
            pixels = np.asarray(candidate[0])
            height, width = frame.shape[:2]
            if (np.any(pixels < 0) or np.any(pixels[:, 0] > width - 1)
                    or np.any(pixels[:, 1] > height - 1)):
                self._reject('measured split footprint is outside camera image', marker.text)
                continue
            # A complete measured footprint must stay within the original ROI.
            if roi is not None:
                footprint = np.zeros(frame.shape[:2], np.uint8)
                cv2.fillConvexPoly(footprint, np.rint(candidate[0]).astype(np.int32), 255)
                allowed = np.asarray(roi)
                if allowed.shape != footprint.shape:
                    allowed_mask = np.zeros_like(footprint)
                    cv2.fillPoly(allowed_mask, [allowed.astype(np.int32).reshape(-1, 2)], 255)
                    allowed = allowed_mask
                if np.any((footprint > 0) & (allowed == 0)):
                    self._reject('measured split footprint is outside pickup ROI', marker.text)
                    continue
            proposed.append((index, marker, candidate))
        conflicts = set()
        for i, (_, _, first) in enumerate(proposed):
            for j, (_, _, second) in enumerate(proposed[:i]):
                intersection, _ = cv2.intersectConvexConvex(
                    np.float32(first[1]), np.float32(second[1]))
                smaller = min(cv2.contourArea(np.float32(first[1])),
                              cv2.contourArea(np.float32(second[1])))
                # Permit edge fitting noise, not two boxes occupying one top face.
                if smaller <= 0 or intersection / smaller > .05:
                    conflicts.update((i, j))
        rows = []
        for i, (index, marker, candidate) in enumerate(proposed):
            if i in conflicts:
                self._reject('measured split footprints overlap', marker.text)
                continue
            rows.append(self._make_result(*candidate, [(index, marker)]))
        return rows

    @staticmethod
    def _contains_other_marker(corners, markers):
        polygon = np.asarray(corners, np.float32)
        for marker in markers:
            intersection, _ = cv2.intersectConvexConvex(
                polygon, np.asarray(marker.corners_px, np.float32))
            if (intersection > 1.0 or
                    cv2.pointPolygonTest(polygon, tuple(map(float, marker.center_px)), False) >= 0):
                return True
        return False

    def _difference_mask(self, frame, roi):
        shift=np.median(frame.astype(np.int16)-self.background.astype(np.int16),axis=(0,1))
        diff=np.abs(frame.astype(np.int16)-self.background.astype(np.int16)-shift)
        if diff.ndim == 3:
            diff = np.max(diff, axis=2).astype(np.uint8)
        mask = np.where(diff >= self.difference_threshold, 255, 0).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        if roi is not None:
            roi_mask = np.zeros(mask.shape, np.uint8)
            roi_array = np.asarray(roi)
            if roi_array.shape == mask.shape:
                roi_mask[roi_array.astype(bool)] = 255
            else:
                polygon = np.asarray(roi, dtype=np.int32).reshape(-1, 2)
                if len(polygon) < 3:
                    raise ValueError("roi must be an image mask or polygon with at least 3 points")
                cv2.fillPoly(roi_mask, [polygon], 255)
            mask = cv2.bitwise_and(mask, roi_mask)
        return mask

    @staticmethod
    def _marker_inside(corners,qr):
        polygon=np.asarray(corners,np.float32)
        return all(cv2.pointPolygonTest(polygon,tuple(map(float,point)),False)>=0
                   for point in np.asarray(qr.corners_px))

    def _matches_local_exterior_size(self, candidate, spec):
        # Local segmentation may isolate the paper label instead of the carton.
        # Require a closer match than the global outline's coarse size gate.
        if candidate is None or candidate[2] != spec.kind:
            return False
        xy = candidate[1]
        edges = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        measured = np.sort([(edges[0] + edges[2]) / 2, (edges[1] + edges[3]) / 2])
        expected = np.sort(np.asarray(spec.size_mm[:2]) / 1000)
        return bool(np.max(abs(measured - expected) / expected) <= min(.10, self.size_tolerance))

    def _local_marker_candidate(self,frame,qr,spec, *, excluded_markers=()):
        """Use the marker only to find a local image region; measure actual edges."""
        points=np.asarray(qr.corners_px,np.float32)
        metric=np.asarray(self.mapper.px_to_xy(points),np.float32)
        if not np.isfinite(metric).all():return None
        radius=math.hypot(*spec.size_mm[:2])/1000
        center=metric.mean(axis=0)
        bounds=center+np.float32([[-radius,-radius],[radius,-radius],[radius,radius],[-radius,radius]])
        if hasattr(self.mapper,'xy_to_px'):
            pixels=np.asarray(self.mapper.xy_to_px(bounds))
        else:
            transform=cv2.getPerspectiveTransform(metric,points)
            pixels=cv2.perspectiveTransform(bounds[:,None,:],transform).reshape(-1,2)
        lo=np.maximum(np.floor(pixels.min(0)).astype(int)-3,0)
        hi=np.minimum(np.ceil(pixels.max(0)).astype(int)+3,[frame.shape[1],frame.shape[0]])
        x,y=lo;w,h=hi-lo
        if min(w,h)<10:return None
        crop=frame[y:y+h,x:x+w].copy();old=self.background[y:y+h,x:x+w]
        local=points-lo
        if excluded_markers:
            candidate = self._line_outline(crop, lo, qr, spec,
                                           excluded_markers=excluded_markers)
            return candidate
        rectangle=cv2.boxPoints(cv2.minAreaRect(local.astype(np.float32)))
        rectangle=rectangle.mean(0)+(rectangle-rectangle.mean(0))*2
        difference=cv2.absdiff(crop,old)
        if difference.ndim==3:difference=np.max(difference,axis=2)
        grab_image=crop if crop.ndim==3 else cv2.cvtColor(crop,cv2.COLOR_GRAY2BGR)
        for use_background_prior in (True,False):
            mask=np.full((h,w),cv2.GC_PR_BGD,np.uint8)
            cv2.fillConvexPoly(mask,np.round(rectangle).astype(np.int32),cv2.GC_PR_FGD)
            if use_background_prior:mask[difference<self.difference_threshold*.6]=cv2.GC_BGD
            cv2.fillConvexPoly(mask,np.round(local).astype(np.int32),cv2.GC_FGD)
            mask[:3]=0;mask[-3:]=0;mask[:,:3]=0;mask[:,-3:]=0
            try:
                cv2.grabCut(grab_image,mask,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),5,cv2.GC_INIT_WITH_MASK)
            except cv2.error:
                continue
            foreground=np.where((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD),255,0).astype(np.uint8)
            contours,_=cv2.findContours(foreground,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours,key=cv2.contourArea,reverse=True):
                if cv2.contourArea(contour)<self.min_area_px:continue
                contour=contour+np.int32(lo)
                if cv2.pointPolygonTest(contour,tuple(map(float,qr.center_px)),False)<0:continue
                candidate=self._candidate(contour)
                if (self._matches_local_exterior_size(candidate,spec)
                        and self._marker_inside(candidate[0],qr)
                        and not self._contains_other_marker(candidate[0], excluded_markers)):
                    return candidate
        candidate=(None if excluded_markers else self._line_outline(crop,lo,qr,spec))
        if candidate is not None:return candidate
        self._reject('no measured rectangular box exterior around marker',spec.box_id)
        return None

    def _line_outline(self, crop, origin, qr, spec, *, excluded_markers=()):
        """Intersect four observed edge lines; catalog size only filters candidates."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        channels = [gray]
        if crop.ndim == 3:
            # 골판지와 금속 작업대는 밝기가 비슷해 색 차이도 사용한다.
            saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
            channels.append(cv2.GaussianBlur(saturation, (3, 3), 0))
        detector = cv2.createLineSegmentDetector()
        pieces = [detector.detect(channel)[0] for channel in channels]
        pieces = [piece for piece in pieces if piece is not None]
        if not pieces:
            return None
        dimensions = np.asarray(spec.size_mm[:2], float) / 1000
        raw = []
        for endpoints in np.concatenate(pieces).reshape(-1, 2, 2):
            xy = self.mapper.px_to_xy(endpoints + origin)
            vector = xy[1] - xy[0]
            length = float(np.linalg.norm(vector))
            if not .2 * min(dimensions) <= length <= 1.6 * max(dimensions):
                continue
            direction = vector / length
            normal = np.array([-direction[1], direction[0]])
            raw.append((xy, normal, float(normal @ xy.mean(0)), length))
        # 같은 직선의 조각을 모으되 빈 구간은 관찰된 테두리에 포함하지 않는다.
        segments = []
        pending = sorted(raw, key=lambda line: line[3], reverse=True)
        while pending:
            seed = pending.pop(0)
            direction = np.array([-seed[1][1], seed[1][0]])
            group = [seed[0]]
            rest = []
            for other in pending:
                if (abs(seed[1] @ other[1]) >= math.cos(math.radians(4)) and
                        np.max(abs(other[0] @ seed[1] - seed[2])) <= .025 * min(dimensions)):
                    group.append(other[0])
                else:
                    rest.append(other)
            pending = rest
            intervals = sorted(tuple(np.sort(points @ direction)) for points in group)
            merged = []
            for start, end in intervals:
                if merged and start <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([start, end])
            lo, hi = merged[0][0], merged[-1][1]
            if hi-lo > 1.6 * max(dimensions):
                continue
            xy = np.array([direction * lo + seed[1] * seed[2],
                           direction * hi + seed[1] * seed[2]])
            segments.append((xy, seed[1], seed[2], hi-lo, merged))
        segments = sorted(segments, key=lambda line: line[3], reverse=True)[:48]
        pairs = []
        for i, a in enumerate(segments):
            for j, b in enumerate(segments[:i]):
                if abs(a[1] @ b[1]) < math.cos(math.radians(10)):
                    continue
                separation = abs(a[1] @ (b[0].mean(0) - a[0].mean(0)))
                if min(abs(separation - dimensions) / dimensions) <= self.size_tolerance:
                    pairs.append((i, j))
        candidates = []
        rejection_count = len(self.last_rejections)
        for index, first in enumerate(pairs):
            for second in pairs[:index]:
                a, b = [segments[i] for i in first]
                c, d = [segments[i] for i in second]
                if abs(a[1] @ c[1]) > math.sin(math.radians(10)):
                    continue
                try:
                    quad = np.array([np.linalg.solve(np.stack([s[1], t[1]]), [s[2], t[2]])
                                     for s, t in ((a,c), (a,d), (b,d), (b,c))])
                except np.linalg.LinAlgError:
                    continue
                if hasattr(self.mapper, 'xy_to_px'):
                    pixels = self.mapper.xy_to_px(quad).astype(np.float32)
                else:
                    metric = np.asarray(self.mapper.px_to_xy(qr.corners_px), np.float32)
                    transform = cv2.getPerspectiveTransform(metric, np.asarray(qr.corners_px, np.float32))
                    pixels = cv2.perspectiveTransform(quad.astype(np.float32)[:, None, :], transform).reshape(-1, 2)
                pixels = _cyclic(pixels)
                if (not self._marker_inside(pixels, qr)
                        or self._contains_other_marker(pixels, excluded_markers)):
                    continue
                candidate = self._candidate(pixels.reshape(-1, 1, 2))
                if not self._matches_local_exterior_size(candidate, spec):
                    continue
                coverage = []
                for line in (a,b,c,d):
                    direction = np.array([-line[1][1], line[1][0]])
                    vertices = quad[np.argsort(abs(quad @ line[1] - line[2]))[:2]]
                    v0, v1 = np.sort(vertices @ direction)
                    observed = sum(max(0., min(v1, u1) - max(v0, u0))
                                   for u0, u1 in line[4])
                    coverage.append(observed / max(v1-v0, 1e-9))
                # Allow a broken edge segment when at least 75% of the
                # full perimeter is backed by four observed lines.
                if min(coverage) >= .4 and sum(coverage) >= 3.:
                    candidates.append((sum(coverage), candidate))
        del self.last_rejections[rejection_count:]
        return self._select_line_outline(candidates, dimensions, spec)

    def _select_line_outline(self, candidates, dimensions, spec):
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        score = candidates[0][0]
        supported = [candidate for observed, candidate in candidates if observed >= score - .15]
        def dimension_error(candidate):
            edges = np.linalg.norm(np.roll(candidate[1], -1, axis=0) - candidate[1], axis=1)
            observed = np.sort([(edges[0]+edges[2])/2, (edges[1]+edges[3])/2])
            return float(np.max(abs(observed - np.sort(dimensions)) / np.sort(dimensions)))
        # 영상 근거가 비슷할 때 등록 치수에 가까운 외곽을 우선한다.
        # 등록 치수로 검출되지 않은 테두리를 만들지는 않는다.
        best = min(supported, key=dimension_error)
        for other in supported:
            if other is best:
                continue
            first, second = np.float32(best[1]), np.float32(other[1])
            intersection, _ = cv2.intersectConvexConvex(first, second)
            union = cv2.contourArea(first) + cv2.contourArea(second) - intersection
            overlap = intersection / union if union > 0 else 0.
            if (np.linalg.norm(best[4] - other[4]) > .008 or
                    abs(math.sin(best[5] - other[5])) > .15 or overlap < .8):
                self._reject('observed box edge alternatives disagree', spec.box_id)
                return None
        return best

    def _candidate(self, contour):
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True).reshape(-1, 2)
        if len(approx) != 4 or not cv2.isContourConvex(approx.astype(np.float32)):
            self._reject("foreground is not one separated rectangular parcel")
            return None
        corners_px = _cyclic(approx.astype(np.float32))
        corners_xy = _cyclic(np.asarray(self.mapper.px_to_xy(corners_px), dtype=np.float64))
        if corners_xy.shape != (4, 2) or not np.isfinite(corners_xy).all():
            self._reject("mapper returned invalid parcel coordinates")
            return None
        edge_vectors = np.roll(corners_xy, -1, axis=0) - corners_xy
        edge_mm = np.linalg.norm(edge_vectors, axis=1) * 1000.0
        if np.any(edge_mm <= 0):
            self._reject("parcel footprint has a zero-length edge")
            return None
        opposite_error = max(
            abs(edge_mm[0] - edge_mm[2]) / max(edge_mm[0], edge_mm[2]),
            abs(edge_mm[1] - edge_mm[3]) / max(edge_mm[1], edge_mm[3]),
        )
        adjacent_cos = max(
            abs(float(np.dot(edge_vectors[i], edge_vectors[(i + 1) % 4]))) /
            (np.linalg.norm(edge_vectors[i]) * np.linalg.norm(edge_vectors[(i + 1) % 4]))
            for i in range(4)
        )
        if opposite_error > 0.18 or adjacent_cos > 0.25:
            self._reject("mapped footprint is not sufficiently rectangular")
            return None
        pair_a = float((edge_mm[0] + edge_mm[2]) / 2)
        pair_b = float((edge_mm[1] + edge_mm[3]) / 2)
        observed = (max(pair_a, pair_b), min(pair_a, pair_b))
        matches = []
        for kind, (length, width, height) in self.catalog.types.items():
            error = max(abs(observed[0] - length) / length, abs(observed[1] - width) / width)
            if error <= self.size_tolerance:
                matches.append((error, kind, (length, width, height)))
        if not matches:
            self._reject(f"footprint {observed[0]:.1f}x{observed[1]:.1f} mm matches no parcel type")
            return None
        matches.sort(key=lambda item: item[0])
        if len(matches) > 1 and abs(matches[0][0] - matches[1][0]) < 0.02:
            self._reject("footprint ambiguously matches multiple parcel types")
            return None
        _, kind, size_mm = matches[0]
        center_xy = corners_xy.mean(axis=0)
        if abs(size_mm[0] - size_mm[1]) < 1e-6:
            vector = edge_vectors[0]
            raw_yaw = math.atan2(float(vector[1]), float(vector[0]))
            yaw = (raw_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        else:
            longest = 0 if pair_a >= pair_b else 1
            vector = edge_vectors[longest]
            yaw = wrap_half_pi(math.atan2(float(vector[1]), float(vector[0])))
        return corners_px, corners_xy, kind, size_mm, center_xy, yaw

    def _make_result(self, corners_px, corners_xy, kind, size_mm, center_xy, yaw, inside):
        if len(inside) > 1:
            raw = [qr.text for _, qr in inside]
            return self._result(
                "UNREADABLE", None, corners_px, center_xy, yaw, kind, size_mm,
                registered=False, source="geometry+multiple_qr", ok=False,
                reason="multiple QR codes overlap one parcel footprint", raw_qr=raw,
            )

        qr = inside[0][1] if inside else None
        spec = self.catalog.resolve(qr.text) if qr is not None else None
        pattern_mm = _qr_pattern_mm(qr, self.mapper) if qr is not None else None
        if spec is not None and not self._marker_inside(corners_px,qr):
            return self._result(spec.box_id,None,corners_px,center_xy,yaw,kind,size_mm,
                registered=True,source='marker+exterior_conflict',ok=False,
                reason='marker is outside the measured parcel footprint',qr_pattern_mm=pattern_mm)
        if spec is not None and spec.kind != kind:
            return self._result(
                spec.box_id, None, corners_px, center_xy, yaw, kind, size_mm,
                registered=True, source="qr+geometry_conflict", ok=False,
                reason=f"QR type {spec.kind} conflicts with footprint type {kind}",
                qr_pattern_mm=pattern_mm,
            )
        if spec is not None:
            ok = self.runtime_domain_validated
            return self._result(
                spec.box_id, spec.destination, corners_px, center_xy, yaw, kind, size_mm,
                registered=True, source="qr+geometry", ok=ok,
                reason="" if ok else DOMAIN_NOT_VALIDATED,
                qr_pattern_mm=pattern_mm,
            )

        unknown_id = _geometry_id(kind, center_xy, size_mm)
        ok = self.runtime_domain_validated
        return self._result(
            "UNREADABLE", None, corners_px, center_xy, yaw, kind, size_mm,
            registered=False, source="geometry" if qr is None else "geometry+unknown_qr",
            ok=ok, reason="" if ok else DOMAIN_NOT_VALIDATED,
            box_id=unknown_id, raw_qr=qr.text if qr is not None else "",
            qr_pattern_mm=pattern_mm,
        )

    @staticmethod
    def _result(text, region, corners_px, center_xy, yaw, kind, size_mm, *,
                registered, source, ok, reason, box_id=None, raw_qr=None,
                qr_pattern_mm=None):
        extra = {
            "box_id": box_id or text,
            "kind": kind,
            "size_mm": list(size_mm),
            "registered": bool(registered),
            "detection_source": source,
            "geometry_assumption": "fixed-camera non-overlapping single-layer 60mm parcels with measured boundaries",
        }
        if raw_qr is not None:
            extra["raw_qr"] = raw_qr
        if qr_pattern_mm is not None:
            extra["qr_pattern_mm"] = qr_pattern_mm
        return QR(
            text=text,
            region=region,
            corners_px=np.asarray(corners_px, dtype=np.float32),
            center_xy=np.asarray(center_xy, dtype=np.float64),
            box_yaw=float(yaw),
            side_mm=None,
            ok=bool(ok),
            reason=reason,
            extra=extra,
        )

    def _reject(self, reason, box_id=None):
        self.last_rejections.append({"box_id": box_id, "reason": reason})


def _cyclic(points):
    points = np.asarray(points)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)]


def _geometry_id(kind, center_xy, size_mm):
    normalized = f"{kind}:{center_xy[0]:.005f}:{center_xy[1]:.005f}:{size_mm[0]:.1f}:{size_mm[1]:.1f}"
    digest = hashlib.sha1(normalized.encode("ascii")).hexdigest()[:8].upper()
    return f"GEOM-{kind}-{digest}"


def _qr_pattern_mm(qr, mapper):
    try:
        metric = np.asarray(mapper.px_to_xy(qr.corners_px), dtype=float)
        lengths = [np.linalg.norm(metric[i] - metric[(i + 1) % 4]) for i in range(4)]
        value = 1000.0 * float(np.mean(lengths))
        return value if math.isfinite(value) and value > 0 else None
    except (ValueError, TypeError, cv2.error):
        return None
