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
Nested regions or mutual center containment are competing assignments; partial
overlap alone is allowed. Global frame failure invalidates all addresses. Only
interior occlusion with complete geometric rows can be isolated to one row.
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
DECISION_VERSION = "row-span-position-verification-v2"
VERIFICATION_CHECKS = ("saved_address", "finite_contained_box", "unique_slot_assignment",
                       "row_lane_order", "row_span_support", "complete_structural_frame")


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
    return _clipped_area(poly, boundary)


def _clipped_area(poly, boundary):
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


def _ordered_quad(points):
    return (_area(points) >= 1e-6
            and all(_cross(a,b,c) > 1e-8 for a,b,c in zip(points,points[1:]+points[:1],points[2:]+points[:2]))
            and points[0][1]+points[1][1] < points[2][1]+points[3][1]
            and points[0][0]+points[3][0] < points[1][0]+points[2][0])


def _validate_row_spans(positions, evidence, layout, project, reject):
    """Pure consistency checks on raw provider spans; no inference or repair.

    Endpoints may protrude 2% in rectified area coordinates, as for slot centers.
    Polygon overlap up to 25% of the smaller row is allowed; AABB overlap is not
    forbidden. A slot center must be inside its row (2% rectified-row margin),
    with at least 50% of its AABB area in that row. Majority support, rather than
    the product area's 75% rule, accommodates bounding-box corners protruding
    outside a narrow sloping row. Raw boxes are never shrunk to make them fit.
    A row below one quarter of median reference-adjusted height is treated as
    compressed. This generous, scale-relative outlier rule is a conservative
    review heuristic, not an assertion that all rows have equal physical height.
    It uses saved box heights, not identities, and was not fitted to live photos.
    """
    by_group = {g:row for g,row in enumerate(layout["rows"],1)}
    spans = evidence.row_spans
    all_numbers = [p.number for p in positions]
    if not isinstance(spans, (tuple,list)):
        reject("malformed_row_spans",all_numbers)
        return {}
    fields = {"group","top_left","top_right","bottom_left","bottom_right","visibility","reasons"}
    seen, polygons, heights = set(), {}, {}
    for span in spans:
        if not isinstance(span,dict) or set(span) != fields or type(span.get("group")) is not int or span["group"] not in by_group:
            reject("malformed_or_unknown_row_span",all_numbers)
            continue
        group = span["group"]
        row = by_group[group]
        if group in seen:
            reject("duplicate_row_span",row)
            continue
        seen.add(group)
        reasons = span["reasons"]
        if (span["visibility"] not in ("located","uncertain","unlocatable")
                or not isinstance(reasons,(list,tuple)) or len(reasons)>3
                or any(type(r) is not str or r not in REASONS for r in reasons)):
            reject("invalid_row_visibility_or_reasons",row)
        if span["visibility"] != "located" or reasons:
            reject("row_span_uncertain",row)
        points = [span[k] for k in ("top_left","top_right","bottom_right","bottom_left")]
        if all(p is None for p in points):
            reject("unlocatable_row_span",row)
            continue
        if span["visibility"] == "unlocatable":
            reject("unlocatable_row_has_geometry",row)
        if any(not _numbers(p,2) or min(p)<0 or max(p)>1 for p in points):
            reject("invalid_row_span_coordinates",row)
            continue
        points = [tuple(p) for p in points]
        if not _ordered_quad(points):
            reject("degenerate_or_unordered_row_span",row)
            continue
        mapped = [project(x,y) for x,y in points]
        if any(min(p)<-.02 or max(p)>1.02 for p in mapped):
            reject("row_span_outside_product_area",row)
        height = (mapped[2][1]+mapped[3][1]-mapped[0][1]-mapped[1][1])/2
        if height <= 1e-6:
            reject("compressed_row_span",row)
        reference_height = median(p.reference_box[3] for p in positions if p.group==group)
        heights[group] = height/reference_height
        polygons[group] = points
        if group==1 and min(p[1] for p in mapped)>.18:
            reject("first_row_span_edge_not_supported",row)
        if group==len(by_group) and max(p[1] for p in mapped)<.82:
            reject("last_row_span_edge_not_supported",row)
    missing = set(by_group)-seen
    if missing:
        reject("missing_row_spans",[n for g in sorted(missing) for n in by_group[g]])
    if len(heights)>1:
        typical = median(heights.values())
        for group,height in heights.items():
            if height < .25*typical:
                reject("compressed_row_span",by_group[group])
    for group,poly in polygons.items():
        center_y = sum(project(x,y)[1] for x,y in poly)/4
        for other,second in polygons.items():
            if other<=group:
                continue
            other_y = sum(project(x,y)[1] for x,y in second)/4
            if center_y>=other_y-1e-6:
                reject("row_span_order_conflict",by_group[group]+by_group[other])
            if _clipped_area(poly,second)/min(_area(poly),_area(second))>.25:
                reject("competing_row_spans",by_group[group]+by_group[other])
    return polygons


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
    """Explicit structural consistency checks, independent of expected identities.

    Global verification means a complete geometric frame, not complete product
    verification. Only explicit interior occlusion with intact geometry can be
    isolated to its row. Missing/competing addresses or uncertain edge anchors
    invalidate the frame and propagate to all positions. Nothing is repaired.
    """
    reasons, affected, failures = [], set(), []
    completed_checks = False
    # Only explicit occlusion with an otherwise complete geometric assignment
    # can be isolated. Cropping, missing rows and ambiguous addresses cannot.
    interior = {p.number for p in positions if p.group not in (1, layout.get("row_count"))}
    isolated = {o.number for o in evidence.observations if o.number in interior
                if o.location_state in ("located", "uncertain") and o.surface == "front_slot"
                and isinstance(o.location_reasons, (list, tuple))
                and all(type(reason) is str for reason in o.location_reasons)
                and set(o.location_reasons) == {"occluded"}}
    def reject(code, numbers=()):
        if code not in reasons:
            reasons.append(code)
        affected.update(numbers)
        failures.append((code, list(numbers)))
    def result():
        structural = [(code, ns) for code, ns in failures
                      if code != "slot_location_uncertain_or_non_product" or not set(ns).issubset(isolated)]
        frame_verified = completed_checks and not structural
        global_reasons = list(dict.fromkeys(code for code, _ in structural))
        dependencies = sorted({n for _, ns in structural for n in ns})
        row_states, position_states = {}, {}
        observations = {o.number: o for o in evidence.observations}
        for group, row in enumerate(layout.get("rows", []), 1):
            row_occluded = bool(set(row) & isolated)
            verified = frame_verified and not row_occluded
            row_reasons = ([] if verified else ["row_occlusion_unverified"] if frame_verified
                           else ["global_structure_unverified"] + global_reasons)
            deps = list(row) if frame_verified else dependencies
            row_states[str(group)] = dict(state="verified" if verified else "unverified",
                reasons=row_reasons, dependencies=deps, positions=list(row))
            for n in row:
                p = next(p for p in positions if p.number == n)
                provider_reasons = [str(reason) for reason in observations[n].location_reasons] if isinstance(observations[n].location_reasons, (list, tuple)) else []
                position_states[p.position_id] = dict(number=n, state="verified" if verified else "unverified",
                    reasons=list(dict.fromkeys(row_reasons + provider_reasons)), dependencies=deps,
                    checks=list(VERIFICATION_CHECKS) if verified else [])
        for p in positions:
            position_states.setdefault(p.position_id, dict(number=p.number, state="unverified",
                reasons=["invalid_saved_structure"], dependencies=list(all_numbers), checks=[]))
        if not row_states:
            # Explicitly account for unknown addresses without inventing rows.
            row_states["unassigned"] = dict(state="unverified", reasons=["invalid_saved_structure"],
                                            dependencies=list(all_numbers), positions=list(all_numbers))
        return dict(established=not reasons, reasons=reasons, affected_positions=sorted(affected),
                    decision_version=DECISION_VERSION,
                    global_verification=dict(state="verified" if frame_verified else "unverified",
                                             reasons=global_reasons, dependencies=dependencies),
                    rows=row_states, positions=position_states,
                    unverified_positions=sorted(v["number"] for v in position_states.values() if v["state"] != "verified"),
                    coordinate_space=COORDINATES,
                    tolerances=dict(center_margin=.02, minimum_box_containment=.75,
                                    edge_row_margin=.18, row_spread_in_box_heights=.65,
                                    duplicate_iou=.90, duplicate_center_fraction=.08,
                                    row_span_overlap=.25, minimum_relative_row_height=.25,
                                    minimum_slot_row_support=.50),
                    limitation="AI geometry consistency cannot prove the correct fixture was selected.")
    all_numbers = [p.number for p in positions]
    if evidence.correspondence != "established":
        reject("provider_correspondence_uncertain", all_numbers)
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
        spans = _validate_row_spans(positions,evidence,layout,project,reject)
        groups = {p.number:p.group for p in positions}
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
            row_polygon = spans.get(groups[o.number])
            if row_polygon is None:
                reject("slot_row_span_unavailable",[o.number])
            else:
                row_center = _rectifier(row_polygon)(x+w/2,y+h/2)
                if min(row_center)<-.02 or max(row_center)>1.02 or _intersection_area(o.box,row_polygon)/(w*h)<.50:
                    reject("slot_outside_claimed_row",[o.number])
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
                # Distinct slots cannot independently use nested image regions.
                # Partial AABB overlap remains allowed, including perspective.
                contains = ((x <= a and y <= b and x+w >= a+c and y+h >= b+d)
                            or (a <= x and b <= y and a+c >= x+w and b+d >= y+h))
                mutual_centers = (x < a+c/2 < x+w and y < b+d/2 < y+h
                                  and a < x+w/2 < a+c and b < y+h/2 < b+d)
                if contains or mutual_centers:
                    reject("competing_slot_assignments", [number, other])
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
        completed_checks = len(centers) == len(positions) and len(row_centers) == len(layout["rows"])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        reject("unstable_localization_geometry", all_numbers)
    return result()
