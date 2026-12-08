"""Automatic photo-to-map contract, transforms, and guarded draft acceptance.

Provider geometry is a suggestion, never evidence of complete lane coverage.
No Streamlit, network client, or production inspection behavior belongs here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import time
from typing import Protocol
from uuid import uuid4

from PIL import Image

from .models import DisplayBaseline, ProductIdentity, ProductRegion
from .storage import LocalBaselineStorage, StaleBaselineRevisionError

MAX_PROPOSALS = 160
MAX_RESPONSE_BYTES = 128_000
MAPPING_VERSION = "front-lanes-v1"


@dataclass(frozen=True)
class ImageTransform:
    """Submitted pixels -> original pixels, optionally through an original crop."""
    original_width: int
    original_height: int
    submitted_width: int
    submitted_height: int
    crop: tuple[int, int, int, int]  # original x, y, width, height

    def __post_init__(self):
        dims = (self.original_width, self.original_height, self.submitted_width, self.submitted_height)
        if any(type(v) is not int or v <= 0 for v in dims):
            raise ValueError("Image dimensions must be positive integers.")
        if not isinstance(self.crop, tuple) or len(self.crop) != 4 or any(type(v) is not int for v in self.crop):
            raise ValueError("Invalid original-image crop.")
        x, y, w, h = self.crop
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > self.original_width or y+h > self.original_height:
            raise ValueError("Crop exceeds the original image.")

    def to_original(self, box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("Box must be [x,y,width,height] in submitted pixels.")
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in box):
            raise ValueError("Box coordinates must be finite numbers.")
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > self.submitted_width or y+h > self.submitted_height:
            raise ValueError("Box is empty or out of bounds.")
        cx, cy, cw, ch = self.crop
        left = round(cx + x*cw/self.submitted_width)
        top = round(cy + y*ch/self.submitted_height)
        right = round(cx + (x+w)*cw/self.submitted_width)
        bottom = round(cy + (y+h)*ch/self.submitted_height)
        if right <= left or bottom <= top:
            raise ValueError("Box degenerates after conversion.")
        return left, top, right-left, bottom-top


@dataclass(frozen=True)
class AutomaticMappingRequest:
    side_id: str
    reference_fingerprint: str
    image: bytes
    transform: ImageTransform
    category: str

    def __post_init__(self):
        if type(self.side_id) is not str or not self.side_id.strip() or len(self.side_id) > 128:
            raise ValueError("Invalid mapping request side.")
        if type(self.reference_fingerprint) is not str or len(self.reference_fingerprint) != 64 or any(c not in "0123456789abcdef" for c in self.reference_fingerprint):
            raise ValueError("Invalid reference fingerprint.")
        if type(self.image) is not bytes or not self.image or len(self.image) > 8_000_000:
            raise ValueError("Invalid or oversized submitted image.")
        if not isinstance(self.transform, ImageTransform) or max(self.transform.submitted_width, self.transform.submitted_height) > 2048:
            raise ValueError("Invalid mapping image transform.")
        if type(self.category) is not str or len(self.category) > 100:
            raise ValueError("Invalid product category.")
        with Image.open(BytesIO(self.image)) as image:
            if image.size != (self.transform.submitted_width, self.transform.submitted_height) or image.format != "JPEG":
                raise ValueError("Submitted bytes and coordinate dimensions differ.")
            image.verify()


@dataclass(frozen=True)
class PlacementProposal:
    proposal_id: str
    bbox: tuple[float, float, float, float]
    name: str | None
    variants: dict[str, str]
    unresolved: bool


@dataclass(frozen=True)
class AutomaticMappingResponse:
    side_id: str
    coordinate_space: str
    width: int
    height: int
    proposals: tuple[PlacementProposal, ...]
    coverage: str
    warnings: tuple[str, ...]
    usage: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, text: str) -> AutomaticMappingResponse:
        if type(text) is not str or len(text.encode("utf-8")) > MAX_RESPONSE_BYTES:
            raise ValueError("Mapping response is too large or missing.")
        try:
            data = json.loads(text)
            expected = {"side_id", "coordinate_space", "width", "height", "proposals", "coverage", "warnings"}
            if not isinstance(data, dict) or set(data) != expected:
                raise ValueError("Incomplete mapping envelope.")
            if not isinstance(data["proposals"], list) or len(data["proposals"]) > MAX_PROPOSALS:
                raise ValueError("Too many or malformed proposals.")
            items = []
            for item in data.pop("proposals"):
                if not isinstance(item, dict) or set(item) != {"proposal_id", "bbox", "name", "variants", "unresolved"}:
                    raise ValueError("Malformed proposal.")
                # API schema uses key/value pairs to permit arbitrary visible variant names.
                variants = item["variants"]
                if not isinstance(variants, list) or len(variants) > 20:
                    raise ValueError("Malformed variants.")
                parsed = {}
                for pair in variants:
                    if not isinstance(pair, dict) or set(pair) != {"key", "value"} or any(type(v) is not str or len(v) > 200 for v in pair.values()) or pair["key"] in parsed:
                        raise ValueError("Invalid or duplicate variant details.")
                    parsed[pair["key"]] = pair["value"]
                items.append(PlacementProposal(item["proposal_id"], item["bbox"], item["name"], parsed, item["unresolved"]))
            return cls(proposals=tuple(items), **data)
        except (TypeError, KeyError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("Malformed automatic mapping response.") from exc

    def validate(self, request: AutomaticMappingRequest) -> tuple[list[tuple[PlacementProposal, tuple]], list[str], int]:
        if self.side_id != request.side_id or self.coordinate_space != "submitted_pixels_xywh":
            raise ValueError("Wrong side or unknown coordinate space.")
        if type(self.width) is not int or type(self.height) is not int or (self.width, self.height) != (request.transform.submitted_width, request.transform.submitted_height):
            raise ValueError("Provider dimensions differ from submitted image.")
        if type(self.coverage) is not str or self.coverage not in {"complete", "incomplete", "uncertain"}:
            raise ValueError("Explicit coverage status is required.")
        if not isinstance(self.warnings, (list, tuple)) or len(self.warnings) > 30 or any(type(w) is not str or len(w) > 500 for w in self.warnings):
            raise ValueError("Invalid coverage warnings.")
        if not isinstance(self.proposals, tuple) or not 1 <= len(self.proposals) <= MAX_PROPOSALS:
            raise ValueError("No usable mapping or too many proposals; saved work retained.")
        accepted, ids, warnings, duplicates = [], set(), list(self.warnings), 0
        for p in self.proposals:
            if not isinstance(p, PlacementProposal) or type(p.proposal_id) is not str or not p.proposal_id.strip() or len(p.proposal_id) > 100 or p.proposal_id in ids:
                raise ValueError("Invalid or duplicate provider proposal ID.")
            ids.add(p.proposal_id)
            if type(p.unresolved) is not bool or (p.name is not None and (type(p.name) is not str or len(p.name) > 300)):
                raise ValueError("Malformed suggested product.")
            if not p.unresolved and (not p.name or not p.name.strip()):
                raise ValueError("Resolved suggestions require a product name.")
            if not isinstance(p.variants, dict) or len(p.variants) > 20 or any(type(k) is not str or type(v) is not str or len(k) > 200 or len(v) > 200 for k, v in p.variants.items()):
                raise ValueError("Malformed visible variants.")
            box = request.transform.to_original(p.bbox)
            overlaps = [box_iou(box, existing) for _, existing in accepted]
            if any(iou >= .9 for iou in overlaps):
                duplicates += 1
                warnings.append("Near-duplicate position removed; review product identity and lane coverage.")
                continue
            if any(iou >= .25 for iou in overlaps):
                warnings.append("Overlapping positions need visual review; packages behind a lane are not separate positions.")
            accepted.append((p, box))
        if len(json.dumps(asdict(self), allow_nan=False).encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("Mapping response exceeds the bounded response size.")
        warnings.append("Automatic coordinates and completeness are unverified. Review every front-facing lane, including missed lanes.")
        return accepted, list(dict.fromkeys(warnings)), duplicates


def box_iou(a, b):
    x, y, w, h = a
    bx, by, bw, bh = b
    overlap = max(0, min(x+w, bx+bw)-max(x, bx))*max(0, min(y+h, by+bh)-max(y, by))
    return overlap/(w*h+bw*bh-overlap)


class AutomaticMappingProvider(Protocol):
    provider_id: str
    model: str
    configuration: dict
    execution_kind: str  # paid_provider, local, or mock

    def propose(self, request: AutomaticMappingRequest) -> AutomaticMappingResponse: ...


@dataclass(frozen=True)
class MappingDraft:
    baseline_id: str
    baseline_revision: int
    side_id: str
    reference_fingerprint: str
    regions: list[ProductRegion]
    products: list[ProductIdentity]
    provenance: dict
    warnings: tuple[str, ...]
    status: str
    reused: bool = False


def prepare_mapping_request(storage, baseline, side, max_side=2048):
    if type(max_side) is not int or not 256 <= max_side <= 2048:
        raise ValueError("Submitted image maximum side must be 256..2048.")
    image_bytes = storage.load_side_reference_image_bytes(baseline, side.side_id)
    with Image.open(BytesIO(image_bytes)) as original:
        image = original.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        transform = ImageTransform(original.width, original.height, image.width, image.height, (0, 0, original.width, original.height))
        encoded = BytesIO()
        image.save(encoded, format="JPEG", quality=90)
    return AutomaticMappingRequest(side.side_id, side.reference_image_sha256, encoded.getvalue(), transform, baseline.category)


def mapping_key(side, provider):
    return sha256(json.dumps([side.reference_image_sha256, provider.provider_id, provider.model, provider.configuration, MAPPING_VERSION], sort_keys=True, allow_nan=False).encode()).hexdigest()


def generate_placement_map(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str,
                           provider: AutomaticMappingProvider, *, regenerate=False) -> MappingDraft:
    """Explicit execution only. Returned draft must be reviewed before acceptance."""
    side = next(s for s in baseline.sides if s.side_id == side_id)
    key = mapping_key(side, provider)
    started = time.monotonic()
    now = lambda: datetime.now(timezone.utc).isoformat()
    record = dict(
        attempt_id=uuid4().hex, started_at=now(), baseline_id=baseline.baseline_id,
        baseline_revision=baseline.revision, side_id=side_id, reference_fingerprint=side.reference_image_sha256,
        required_side_count=len(baseline.sides), sides_processed=[side_id], operation="automatic_placement_mapping",
        phase="one_time_baseline_setup", provider=provider.provider_id, model=provider.model,
        configuration=provider.configuration, mapping_version=MAPPING_VERSION, version=MAPPING_VERSION,
        execution_kind=provider.execution_kind, original_dimensions=[side.reference_width, side.reference_height],
        submitted_dimensions=None, image_count=0, crop_count=0, request_count=0,
        requested_position_count=None, raw_count=0, rejected_count=0, duplicate_count=0, merged_count=0,
        final_count=0, returned_count=0, resolved_count=0, unresolved_count=0, coverage="unknown", warnings=[],
        usage=dict(input=None, cached_input=None, output=None, reasoning=None),
        estimated_api_cost=None, currency=None, pricing_version=None, cost_provenance="unavailable",
        executed=False, reused=False, success=False, error_category=None, stage_durations={},
    )
    if provider.execution_kind in {"mock", "local"}:
        record.update(estimated_api_cost=0, currency="USD", pricing_version="local-no-api-v1", cost_provenance="zero_external_api_cost_by_definition")
    try:
        current = storage.load_baseline(baseline.baseline_id)
        if current.revision != baseline.revision:
            raise StaleBaselineRevisionError("Reload before generating from an obsolete baseline.")
        if current.status != "draft":
            raise ValueError("Approved maps are read-only.")
        if side.mapping_provenance.get("reuse_key") == key and side.regions and not regenerate:
            record.update(reused=True, success=True, final_count=len(side.regions), coverage=side.mapping_status,
                          warnings=list(side.mapping_warnings), returned_count=len(side.regions))
            return MappingDraft(baseline.baseline_id, baseline.revision, side_id, side.reference_image_sha256,
                                side.regions, [p for p in baseline.products if p.reference_side_id == side_id],
                                side.mapping_provenance, side.mapping_warnings, side.mapping_status, True)
        if side.regions and not regenerate:
            raise ValueError("A map already exists. Explicitly allow replacement before regenerating.")
        if getattr(provider, "unavailable_reason", None):
            raise ValueError(provider.unavailable_reason)
        prepare_started = time.monotonic()
        request = prepare_mapping_request(storage, baseline, side, provider.configuration.get("max_side", 2048))
        record["stage_durations"]["prepare"] = time.monotonic()-prepare_started
        record.update(submitted_dimensions=[request.transform.submitted_width, request.transform.submitted_height],
                      transform=asdict(request.transform), image_count=1)
        call_started = time.monotonic()
        record.update(executed=True, request_count=1)
        try:
            response = provider.propose(request)
        finally:
            record["stage_durations"]["provider"] = time.monotonic()-call_started
        if not isinstance(response, AutomaticMappingResponse):
            raise ValueError("Malformed mapping provider response.")
        if not isinstance(response.usage, dict) or any(v is not None and (type(v) is not int or v < 0) for v in response.usage.values()):
            raise ValueError("Invalid reported usage.")
        record["usage"] = {k: response.usage.get(k) for k in record["usage"]}
        record["raw_count"] = len(response.proposals) if isinstance(response.proposals, tuple) else 0
        validate_started = time.monotonic()
        accepted, warnings, duplicates = response.validate(request)
        record["stage_durations"]["validation"] = time.monotonic()-validate_started
        regions, products, proposal_ids = [], [], {}
        for index, (proposal, box) in enumerate(accepted, 1):
            rid, pid = uuid4().hex, uuid4().hex
            proposal_ids[rid] = proposal.proposal_id
            regions.append(ProductRegion(rid, box, label=f"Position {index}", expected_product_id=pid))
            products.append(ProductIdentity(
                pid, proposal.name or "", proposal.variants,
                "mock" if provider.execution_kind == "mock" else "ai", False,
                side_id, rid, key, proposal.unresolved,
            ))
        status = "incomplete" if response.coverage != "complete" or duplicates else "proposed"
        provenance = dict(reuse_key=key, attempt_id=record["attempt_id"], provider=provider.provider_id,
                          model=provider.model, configuration=provider.configuration, mapping_version=MAPPING_VERSION,
                          execution_kind=provider.execution_kind, provider_proposal_ids=proposal_ids,
                          transform={**asdict(request.transform), "crop": list(request.transform.crop)}, provider_coverage=response.coverage)
        record.update(success=True, final_count=len(regions), returned_count=len(regions), duplicate_count=duplicates,
                      resolved_count=sum(not p.unresolved for p in products), unresolved_count=sum(p.unresolved for p in products),
                      coverage=response.coverage, warnings=warnings, quality="unverified_human_review_required")
        return MappingDraft(baseline.baseline_id, baseline.revision, side_id, side.reference_image_sha256,
                            regions, products, provenance, tuple(warnings), status)
    except Exception as exc:
        record["error_category"] = getattr(exc, "category", "validation" if isinstance(exc, ValueError) else "provider_failure")
        record["rejected_count"] = record["raw_count"]
        # Providers may attach reported usage on refusals/incomplete responses, never error text or secrets.
        record["usage"] = getattr(exc, "usage", record["usage"])
        raise
    finally:
        if provider.execution_kind == "paid_provider" and hasattr(provider, "estimate_cost"):
            record.update(provider.estimate_cost(record["usage"]))
        record.update(finished_at=now(), duration_seconds=time.monotonic()-started)
        storage.record_attempt(baseline.baseline_id, record)


def accept_mapping_draft(storage: LocalBaselineStorage, baseline: DisplayBaseline, draft: MappingDraft):
    if draft.reused:
        current = storage.load_baseline(baseline.baseline_id)
        if current.revision != draft.baseline_revision or current.baseline_id != draft.baseline_id:
            raise StaleBaselineRevisionError("Reused map is stale.")
        return current
    if (draft.baseline_id, draft.baseline_revision) != (baseline.baseline_id, baseline.revision):
        raise StaleBaselineRevisionError("Generated map is stale; saved work was preserved.")
    side = next(s for s in baseline.sides if s.side_id == draft.side_id)
    if side.reference_image_sha256 != draft.reference_fingerprint:
        raise ValueError("Generated reference does not match.")
    updated = replace(baseline, revision=baseline.revision+1,
                      sides=[replace(s, regions=draft.regions, coverage_confirmed=False,
                                     mapping_status=draft.status, mapping_warnings=draft.warnings,
                                     mapping_provenance=draft.provenance) if s.side_id == side.side_id else s for s in baseline.sides],
                      products=[p for p in baseline.products if p.reference_side_id != side.side_id]+draft.products)
    return storage.save_draft_update(updated, expected_revision=baseline.revision)
