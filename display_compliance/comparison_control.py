"""Reviewed physical groups/lanes are independent of crop rectangle overlap.

Proposals are local suggestions. The user reviews assignments and comparison
keys; approval freezes the full control, including all original variants.
"""
from dataclasses import asdict, replace
from hashlib import sha256
from html import escape
from math import isfinite

import json

CONTROL_VERSION = "reviewed-physical-control-v1"
CORE_KEYS = {"brand", "product", "service", "amount", "denomination", "currency", "battery_type", "battery_size", "pack_count",
             "size", "package_size", "flavor", "required_design", "pokecoins", "pokécoins"}


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def region_box(region, side):
    dimensions = (side.reference_width, side.reference_height)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
        for value in dimensions
    ):
        raise ValueError(f"{side.name}: invalid reference dimensions for this region.")
    if region.bbox:
        box = region.bbox
    elif region.polygon:
        try:
            xs, ys = zip(*region.polygon)
            box = min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)
        except (TypeError, ValueError):
            raise ValueError(f"Position {region.region_id}: invalid polygon coordinates for this region.") from None
    else:
        raise ValueError(f"Position {region.region_id}: missing the reference for this region.")
    if len(box) != 4 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        for value in box
    ):
        raise ValueError(f"Position {region.region_id}: invalid reference box.")
    x, y, w, h = box
    width, height = dimensions
    if (x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6):
        raise ValueError(f"Position {region.region_id}: reference box is empty or out of bounds.")
    return [x / width, y / height, w / width, h / height]


def propose_structure(side):
    """Cluster centers (not crop edges), allowing overlap and local row slope.

    Close competing groups are warned about, never silently certified. Users
    can change only group/lane cells without redrawing any product geometry.
    """
    groups, assignments, warnings = [], {}, []
    boxes = {r.region_id: region_box(r, side) for r in side.regions}
    for region in sorted(side.regions, key=lambda r: (boxes[r.region_id][1]+boxes[r.region_id][3]/2, boxes[r.region_id][0])):
        x, y, w, h = boxes[region.region_id]
        cx, cy = x+w/2, y+h/2
        candidates = []
        for group in groups:
            # Compare nearby horizontal neighbors: perspective can slope a row.
            neighbor = min(group, key=lambda rid: abs(boxes[rid][0]+boxes[rid][2]/2-cx))
            nx, ny, nw, nh = boxes[neighbor]
            if abs(nx+nw/2-cx) < min(w, nw)*.35:
                continue  # Same horizontal lane normally belongs to another row.
            distance = abs(ny+nh/2-cy)/min(h, nh)
            if distance <= .45:
                candidates.append((distance, group))
        candidates.sort(key=lambda pair: pair[0])
        if len(candidates) > 1:
            warnings.append(f"Position {side.regions.index(region)+1}: competing row/group proposals; review assignment.")
        if candidates:
            candidates[0][1].append(region.region_id)
        else:
            groups.append([region.region_id])
    groups.sort(key=lambda g: sum(boxes[r][1]+boxes[r][3]/2 for r in g)/len(g))
    for group_number, group in enumerate(groups, 1):
        group.sort(key=lambda rid: boxes[rid][0]+boxes[rid][2]/2)
        for lane, rid in enumerate(group, 1):
            assignments[rid] = (group_number, lane)
    return assignments, warnings


def control_rows(baseline, side):
    products = {p.product_id: p for p in baseline.products}
    proposed, warnings = propose_structure(side)
    prior_control = side.comparison_control or {}
    saved = {p["position_id"]: p for p in prior_control.get("positions", []) if isinstance(p, dict) and "position_id" in p} if prior_control.get("version") == CONTROL_VERSION else {}
    rows = []
    for number, region in enumerate(side.regions, 1):
        product = products.get(region.expected_product_id)
        prior = saved.get(region.region_id, {})
        keys = prior.get("required_attributes", [k for k in (product.attributes if product else {}) if k.casefold().strip() in CORE_KEYS])
        rows.append(dict(position_id=region.region_id, number=number,
                         group=prior.get("group", proposed[region.region_id][0]), lane=prior.get("lane", proposed[region.region_id][1]),
                         name=product.name if product else "", variants=dict(product.attributes) if product else {},
                         required_attributes=list(keys), reference_box=region_box(region, side)))
    return rows, warnings


def build_control(baseline, side, rows, *, numbering_acknowledged=False):
    """Preserve numbering, product associations, and all variants exactly."""
    expected = {r.region_id: (n, r) for n, r in enumerate(side.regions, 1)}
    if type(numbering_acknowledged) is not bool:
        raise ValueError("Numbering conflict acknowledgement must be explicit.")
    products = {p.product_id: p for p in baseline.products}
    errors, positions, seen, addresses = [], [], set(), set()
    if not isinstance(rows, list) or len(rows) != len(expected) or not 1 <= len(rows) <= 160:
        raise ValueError(f"{side.name}: every position needs exactly one structural assignment.")
    for row in rows:
        rid = row.get("position_id") if isinstance(row, dict) else None
        if rid not in expected or rid in seen:
            errors.append(f"Unknown/duplicate position assignment: {rid}")
            continue
        seen.add(rid)
        number, region = expected[rid]
        group, lane = row.get("group"), row.get("lane")
        if type(row.get("number")) is not int or row.get("number") != number:
            errors.append(f"Position {number}: numbering must remain unchanged")
        if type(group) is not int or type(lane) is not int or min(group, lane) < 1:
            errors.append(f"Position {number}: group and lane must be positive integers")
        elif (group, lane) in addresses:
            errors.append(f"Position {number}: duplicate group {group}, lane {lane}")
        else:
            addresses.add((group, lane))
        product = products.get(region.expected_product_id)
        from .bulk_review import confirmation_issue
        issue = confirmation_issue(product, side.side_id, rid)
        if issue:
            errors.append(f"Position {number}: {issue}")
        elif len(product.name) > 240:
            errors.append(f"Position {number}: identity exceeds the bounded observation schema; use a concise product name")
        keys = row.get("required_attributes")
        if not isinstance(keys, list) or any(type(k) is not str for k in keys) or len(set(keys)) != len(keys):
            errors.append(f"Position {number}: explicitly choose unique required comparison attributes")
            keys = []
        from .inspection_evidence import normalize_key
        if len(keys) > 20:
            errors.append(f"Position {number}: more than 20 required attributes exceeds observation capacity")
        if len({normalize_key(k) for k in keys}) != len(keys):
            errors.append(f"Position {number}: required attribute keys are ambiguous after normalization")
        variants = dict(product.attributes) if product else {}
        for key in keys:
            value = variants.get(key)
            if not key.strip() or len(key) > 80:
                errors.append(f"Position {number}: required attribute key"
                              f"{key!r} is empty or exceeds observation schema limits")
            elif not isinstance(value, str) or not value.strip():
                errors.append(f"Position {number}: required attribute {key!r}"
                              "must contain a nonempty value")
            elif len(value) > 160:
                errors.append(f"Position {number}: required attribute {key!r} exceeds observation schema limits")      
        positions.append(dict(position_id=rid, number=number, group=group, lane=lane,
            expected_product_id=region.expected_product_id, name=product.name if product else "", variants=variants,
            required_attributes=keys, reference_box=region_box(region, side), required_occupied=region.required_occupied))
    if seen != set(expected):
        errors.append("Some saved positions have no structural assignment")
    if not errors:
        for group in sorted({p["group"] for p in positions}):
            lanes = sorted(p["lane"] for p in positions if p["group"] == group)
            if lanes != list(range(1, len(lanes)+1)):
                errors.append(f"Group {group}: lane order must be contiguous starting at 1")
        if sorted({p["group"] for p in positions}) != list(range(1, len({p["group"] for p in positions})+1)):
            errors.append("Physical groups must be ordered contiguously starting at 1")
    physical_order = [p["number"] for p in sorted(positions, key=lambda p: (p["group"], p["lane"]))] if not errors else []
    conflicts = bool(physical_order) and physical_order != list(range(1, len(positions)+1))
    if conflicts and not numbering_acknowledged:
        errors.append(f"Numbering/order conflict: physical order is {physical_order}. Explicitly acknowledge preserving these numbers.")
    if errors:
        raise ValueError("; ".join(errors))
    control = dict(version=CONTROL_VERSION, side_id=side.side_id, reference_dimensions=[side.reference_width, side.reference_height],
                   positions=positions, numbering_conflict=conflicts, numbering_acknowledged=bool(numbering_acknowledged))
    return {**control, "fingerprint": fingerprint(control)}


def validate_control(baseline, side):
    saved = side.comparison_control
    if not isinstance(saved, dict) or saved.get("version") != CONTROL_VERSION:
        raise ValueError(f"{side.name}: reviewed comparison control is missing; review and approve a successor control.")
    rebuilt = build_control(baseline, side, saved.get("positions"), numbering_acknowledged=saved.get("numbering_acknowledged", False))
    if saved != rebuilt:
        raise ValueError(f"{side.name}: comparison control is stale or its fingerprint/content is invalid.")
    return rebuilt


def spatial_preview(rows):
    """Backend-rendered readable layout; all labels escaped, no image generation."""
    groups = {}
    for row in rows:
        groups.setdefault(row.get("group"), []).append(row)
    lines = ['<div style="overflow:auto">']
    for group, entries in sorted(groups.items(), key=lambda pair: (0, pair[0]) if type(pair[0]) is int else (1, str(pair[0]))):
        lines.append(f'<p><b>Group / row {escape(str(group))}</b></p><div style="display:flex;gap:8px;flex-wrap:nowrap">')
        for row in sorted(entries, key=lambda r: (0, r["lane"]) if type(r.get("lane")) is int else (1, str(r.get("lane")))):
            text = escape(json.dumps(row.get("variants", {}), ensure_ascii=False))
            lines.append(f'<div style="border:1px solid #888;padding:10px;flex:0 0 220px;overflow-wrap:anywhere"><b>{escape(str(row["number"]))}. {escape(row["name"])}</b><br>Lane {escape(str(row["lane"]))}<br>{text}</div>')
        lines.append('</div>')
    return "".join(lines)+"</div>"


def save_control_draft(storage, baseline, side_id, rows, *, numbering_acknowledged=False):
    side = next(s for s in baseline.sides if s.side_id == side_id)
    control = build_control(baseline, side, rows, numbering_acknowledged=numbering_acknowledged)
    return storage.save_draft_update(replace(baseline, revision=baseline.revision+1,
        sides=[replace(s, comparison_control=control) if s.side_id == side_id else s for s in baseline.sides]), expected_revision=baseline.revision)


def approve_reviewed_control(storage, baseline, side_id, rows, *, products_acknowledged, coverage_acknowledged, numbering_acknowledged=False):
    """Primary final action: saved products plus reviewed physical structure, no extra confirmation saves."""
    if products_acknowledged is not True or coverage_acknowledged is not True:
        raise ValueError("Explicitly acknowledge the reviewed products/variants and complete physical coverage.")
    baseline = apply_review_edits(baseline, side_id, rows)
    side = next(s for s in baseline.sides if s.side_id == side_id)
    control = build_control(baseline, side, rows, numbering_acknowledged=numbering_acknowledged)
    updated = replace(baseline, revision=baseline.revision+1, status="approved",
        products=[replace(p, confirmed=True) if p.reference_side_id == side_id else p for p in baseline.products],
        sides=[replace(s, comparison_control=control, coverage_confirmed=True, mapping_status="human_reviewed") if s.side_id == side_id else s for s in baseline.sides])
    return storage.approve_reviewed(updated, expected_revision=baseline.revision)


def save_reviewed_side(storage, baseline, side_id, rows, *, products_acknowledged, coverage_acknowledged, numbering_acknowledged=False):
    if products_acknowledged is not True or coverage_acknowledged is not True:
        raise ValueError("Acknowledge reviewed products/variants and physical coverage on this side.")
    baseline = apply_review_edits(baseline, side_id, rows)
    side = next(s for s in baseline.sides if s.side_id == side_id)
    control = build_control(baseline, side, rows, numbering_acknowledged=numbering_acknowledged)
    updated = replace(baseline, revision=baseline.revision+1,
        products=[replace(p, confirmed=True) if p.reference_side_id == side_id else p for p in baseline.products],
        sides=[replace(s, comparison_control=control, coverage_confirmed=True, mapping_status="human_reviewed") if s.side_id == side_id else s for s in baseline.sides])
    return storage.approve_reviewed(updated, expected_revision=baseline.revision, approve=False)


def apply_review_edits(baseline, side_id, rows):
    """Only explicit primary-review edits; old individual/bulk confirmation rules stay unchanged."""
    from .lifecycle import reviewed_product
    side = next(s for s in baseline.sides if s.side_id == side_id)
    products = {p.product_id: p for p in baseline.products}
    edits = {r.get("position_id"): r for r in rows if isinstance(r, dict)}
    for region in side.regions:
        row = edits.get(region.region_id)
        old = products.get(region.expected_product_id)
        if row and old and (row.get("name", old.name) != old.name or row.get("variants", old.attributes) != old.attributes):
            products[old.product_id] = reviewed_product(old, side_id, region.region_id, row.get("name", old.name), row.get("variants", old.attributes), False)
    return replace(baseline, products=list(products.values()))


def successor_draft(storage, baseline):
    """Explicit successor: reuse reference/products/IDs without rewriting the old approved artifact."""
    from uuid import uuid4
    current = storage.load_baseline(baseline.baseline_id)
    if current.status != "approved" or current.revision != baseline.revision:
        raise ValueError("Reload an approved baseline before creating a reviewed successor.")
    copied = replace(current, baseline_id=uuid4().hex, name=current.name+" (control review)", revision=1, status="draft",
                     predecessor=dict(baseline_id=current.baseline_id, revision=current.revision, content_fingerprint=fingerprint(asdict(current))),
                     sides=[replace(s, coverage_confirmed=False, mapping_status="unreviewed", comparison_control=None) for s in current.sides])
    references = {s.side_id: storage.load_side_reference_image_bytes(current, s.side_id) for s in current.sides}
    storage.save_prepared_baseline(copied, references)
    return copied
