"""SVG visual corrections over original reference coordinates; no canvas dependency."""
from dataclasses import replace
from base64 import b64encode
from pathlib import Path
from uuid import uuid4

from .automatic_mapping import ImageTransform, MAX_PROPOSALS
from .mapping import validate_regions
from .models import ProductRegion


def save_visual_corrections(storage, baseline, side_id, payload):
    """Validate the browser boundary and atomically preserve IDs/associations."""
    side = next(s for s in baseline.sides if s.side_id == side_id)
    if not isinstance(payload, dict) or payload.get("coordinate_space") != "display_pixels_xywh":
        raise ValueError("Unknown visual editor coordinate space.")
    if payload.get("revision") != baseline.revision or payload.get("side_id") != side_id:
        raise ValueError("Visual editor is stale or belongs to another side.")
    width, height = payload.get("width"), payload.get("height")
    if any(type(v) is not int or not 1 <= v <= 24000 for v in (width, height)):
        raise ValueError("Invalid editor dimensions.")
    transform = ImageTransform(side.reference_width, side.reference_height, width, height,
                               (0, 0, side.reference_width, side.reference_height))
    boxes = payload.get("boxes")
    if not isinstance(boxes, list) or len(boxes) > MAX_PROPOSALS:
        raise ValueError("Too many or malformed editor boxes.")
    saved = {r.region_id: r for r in side.regions}
    ids, regions = set(), []
    for box in boxes:
        if not isinstance(box, dict) or set(box) != {"id", "bbox"}:
            raise ValueError("Malformed editor box.")
        rid = box["id"]
        if type(rid) is not str or len(rid) > 100 or rid in ids:
            raise ValueError("Duplicate or malformed editor ID.")
        ids.add(rid)
        bbox = transform.to_original(box["bbox"])
        if rid in saved:
            region = saved[rid]
            regions.append(region if region.bbox == bbox else replace(region, bbox=bbox, polygon=(), visual_signature=None))
        elif rid.startswith("new:"):
            regions.append(ProductRegion(
                uuid4().hex, bbox, label=f"Added position {len(regions)+1}"))
        else:
            raise ValueError("Unknown editor position ID.")
    validate_regions(regions, image_width=side.reference_width, image_height=side.reference_height)
    retained = {r.region_id for r in regions}
    updated = replace(baseline, revision=baseline.revision+1,
                      sides=[replace(s, regions=regions) if s.side_id == side_id else s for s in baseline.sides],
                      products=[p for p in baseline.products if p.reference_side_id != side_id or p.reference_region_id in retained])
    return storage.save_draft_update(updated, expected_revision=baseline.revision)


_renderer = None


def render_visual_editor(storage, baseline, side_id):
    """Mount trusted bundled JS; pass all image/metadata values as component data."""
    global _renderer
    import streamlit.components.v2 as components
    if _renderer is None:
        _renderer = components.component(
            "display_compliance_position_editor",
            html='<div class="placement-editor"></div>',
            js=Path(__file__).with_name("position_editor.js").read_text(encoding="utf-8"),
        )
    side = next(s for s in baseline.sides if s.side_id == side_id)
    result = _renderer(
        key=f"visual_{baseline.baseline_id}_{side_id}_{baseline.revision}",
        data=dict(image="data:image/png;base64,"+b64encode(storage.load_side_reference_image_bytes(baseline, side_id)).decode("ascii"),
                  width=side.reference_width, height=side.reference_height, side_id=side_id, revision=baseline.revision,
                  boxes=[dict(id=r.region_id, bbox=list(r.bbox)) for r in side.regions if r.bbox]),
        on_edits_change=lambda: None,
    )
    edits = result.get("edits")
    if edits is not None:
        return save_visual_corrections(storage, baseline, side_id, edits)
    return None
