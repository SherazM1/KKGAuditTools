"""Validate provider localization, never repair it or infer slots from identities.

Production coordinates are normalized to the oriented submitted image, origin
top left. The boundary is a convex TL,TR,BR,BL product-area quadrilateral. Boxes
are production xywh, not reference boxes. Rectification is used ONLY to test
physical order, not to change observations or infer missing locations.

Tolerances: centers within 2% of the area; at least 75% of each axis-aligned box
inside it (tilted products legitimately protrude); first/last box edges within
18% of rectified area edges. Row-center spread allows 65% of median box height.
Reused regions have >90% intersection-over-union, or centers within 8% of
the smaller width/height and >80% coverage of the smaller box.
These are conservative structural checks, not proof of fixture identity. A
self-consistent hallucinated boundary and boxes can still select the wrong area.
"""
import math
from statistics import median

import numpy as np

COORDINATES = "normalized_production_xywh_top_left"
REASONS = ("cropped", "occluded", "ambiguous_slot", "boundary_uncertain",
           "multiple_candidates", "non_product_surface", "row_coverage_uncertain", "unreadable_structure")
SURFACES = ("front_slot", "header", "signage", "background", "side_stack", "uncertain")


def _numbers(value, length):
    return (isinstance(value, (list, tuple)) and len(value) == length
            and all(type(v) in (int, float) and math.isfinite(v) for v in value))


def _area(poly):
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(poly, poly[1:]+poly[:1])))/2


def _cross(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])


def _intersection_area(box, boundary):
    # Convex polygon clipping; no overlap prohibition between product boxes.
    x, y, w, h = box
    poly = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
    for a, b in zip(boundary, boundary[1:]+boundary[:1]):
        result = []
        for p, q in zip(poly, poly[1:]+poly[:1]):
            cp, cq = _cross(a, b, p), _cross(a, b, q)
            if cp >= 0:
                result.append(p)
            if (cp >= 0) != (cq >= 0):
                t = cp/(cp-cq)
                result.append((p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])))
        poly = result
        if not poly:
            return 0
    return _area(poly)


def _rectifier(boundary):
    matrix, values = [], []
    for (x, y), (u, v) in zip(boundary, ((0, 0), (1, 0), (1, 1), (0, 1))):
        matrix.extend(([x, y, 1, 0, 0, 0, -u*x, -u*y], [0, 0, 0, x, y, 1, -v*x, -v*y]))
        values.extend((u, v))
    h = np.append(np.linalg.solve(matrix, values), 1).reshape(3, 3)
    def project(x, y):
        a, b, c = h @ (x, y, 1)
        if abs(c) < 1e-9:
            raise ValueError("Unstable perspective boundary")
        point = float(a/c), float(b/c)
        if not all(math.isfinite(v) for v in point):
            raise ValueError("Unstable perspective boundary")
        return point
    return project


def validate_localization(positions, evidence, layout):
    """All-address correspondence is conservative; one uncertain slot blocks it."""
    reasons, affected = [], set()
    def reject(code, numbers=()):
        if code not in reasons:
            reasons.append(code)
        affected.update(numbers)
    def result():
        return dict(established=not reasons, reasons=reasons, affected_positions=sorted(affected),
                    coordinate_space=COORDINATES,
                    tolerances=dict(center_margin=.02, minimum_box_containment=.75,
                                    edge_row_margin=.18, row_spread_in_box_heights=.65,
                                    duplicate_iou=.90, duplicate_center_fraction=.08),
                    limitation="AI geometry consistency cannot prove the correct fixture was selected.")
    all_numbers = [p.number for p in positions]
    loc = evidence.localization
    fields = {"coordinate_space", "boundary", "scope", "first_row", "last_row", "reasons"}
    if not isinstance(loc, dict) or set(loc) != fields:
        reject("missing_or_malformed_localization", all_numbers)
        return result()
    if loc["coordinate_space"] != COORDINATES or loc["scope"] != "front_facing":
        reject("product_area_uncertain", all_numbers)
    if not isinstance(loc["reasons"], (list, tuple)) or any(r not in REASONS for r in loc["reasons"]) or loc["reasons"]:
        reject("product_area_reasons", all_numbers)
    boundary = loc["boundary"]
    if (not isinstance(boundary, (list, tuple)) or len(boundary) != 4
            or any(not _numbers(p, 2) or min(p) < 0 or max(p) > 1 for p in boundary)):
        reject("invalid_product_boundary", all_numbers)
        return result()
    boundary = [tuple(p) for p in boundary]
    if (_area(boundary) < 1e-6 or any(_cross(a, b, c) <= 1e-8 for a, b, c in
            zip(boundary, boundary[1:]+boundary[:1], boundary[2:]+boundary[:2]))
            or boundary[0][1]+boundary[1][1] >= boundary[2][1]+boundary[3][1]
            or boundary[0][0]+boundary[3][0] >= boundary[1][0]+boundary[2][0]):
        reject("degenerate_or_unordered_product_boundary", all_numbers)
        return result()
    if layout["requires_review"]:
        reject("invalid_saved_structure", all_numbers)
        return result()
    try:
        project = _rectifier(boundary)
        centers, extents, boxes = {}, {}, {}
        for o in evidence.observations:
            if (o.location_state != "located" or o.surface != "front_slot"
                    or not isinstance(o.location_reasons, (list, tuple)) or o.location_reasons):
                reject("slot_location_uncertain_or_non_product", [o.number])
            if o.location_state not in ("located", "uncertain", "unlocatable") or o.surface not in SURFACES:
                reject("invalid_location_state", [o.number])
            if o.box is None:
                reject("missing_slot_geometry", [o.number])
                continue
            if o.location_state == "unlocatable":
                reject("unlocatable_slot_has_box", [o.number])
            if not _numbers(o.box, 4):
                reject("malformed_slot_geometry", [o.number])
                continue
            x, y, w, h = o.box
            if min(x, y) < 0 or min(w, h) <= 1e-6 or x+w > 1+1e-9 or y+h > 1+1e-9:
                reject("out_of_bounds_or_degenerate_slot", [o.number])
                continue
            center = project(x+w/2, y+h/2)
            corners = [project(a, b) for a, b in ((x,y), (x+w,y), (x+w,y+h), (x,y+h))]
            if min(center) < -.02 or max(center) > 1.02 or _intersection_area(o.box, boundary)/(w*h) < .75:
                reject("slot_outside_product_area", [o.number])
            centers[o.number] = center
            extents[o.number] = min(p[1] for p in corners), max(p[1] for p in corners)
            boxes[o.number] = o.box
        for i, (number, box) in enumerate(boxes.items()):
            x, y, w, h = box
            for other, (a, b, c, d) in list(boxes.items())[i+1:]:
                overlap = max(0, min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
                union = w*h+c*d-overlap
                centers_close = (abs(x+w/2-a-c/2) < .08*min(w,c)
                                 and abs(y+h/2-b-d/2) < .08*min(h,d))
                if overlap/union > .90 or (centers_close and overlap/min(w*h,c*d) > .8):
                    reject("reused_slot_region", [number, other])
        row_centers = []
        for row in layout["rows"]:
            located = [n for n in row if n in centers]
            if len(located) != len(row):
                reject("incomplete_physical_row", row)
                continue
            if any(centers[a][0] >= centers[b][0]-1e-6 for a, b in zip(row, row[1:])):
                reject("lane_order_conflict", row)
            ys = [centers[n][1] for n in row]
            height = median(extents[n][1]-extents[n][0] for n in row)
            if max(ys)-min(ys) > .65*height:
                reject("inconsistent_physical_row", row)
            row_centers.append((row, median(ys)))
        for (row, cy), (other, oy) in zip(row_centers, row_centers[1:]):
            if cy >= oy-1e-6:
                reject("row_order_conflict", row+other)
            # Nearest horizontal neighbors must also retain top-to-bottom order;
            # comparing only row medians could hide interleaved physical rows.
            for number in row:
                neighbor = min(other, key=lambda n: abs(centers[n][0]-centers[number][0]))
                if centers[number][1] >= centers[neighbor][1]-1e-6:
                    reject("interleaved_physical_rows", [number, neighbor])
        for edge, row, end in (("first_row", layout["rows"][0], 0), ("last_row", layout["rows"][-1], 1)):
            claim = loc[edge]
            if (not isinstance(claim, dict) or set(claim) != {"state", "numbers"}
                    or claim["state"] != "located" or claim["numbers"] != row
                    or any(type(n) is not int for n in claim.get("numbers", []))):
                reject(edge+"_coverage_uncertain", row)
            if any(n not in extents or (extents[n][0] > .18 if end == 0 else extents[n][1] < .82) for n in row):
                reject(edge+"_edge_not_supported", row)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        reject("unstable_localization_geometry", all_numbers)
    return result()
