"""Baseline setup services, independent of Streamlit and production inspection."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import time
from uuid import uuid4
from .models import DisplayBaseline, DisplaySide, ProductIdentity
from .storage import LocalBaselineStorage
from .recognition import MockRecognitionProvider, RecognitionProvider, RecognitionRequest, RecognitionResponse


def invalidate_changed_reviews(current: DisplayBaseline, updated: DisplayBaseline) -> DisplayBaseline:
    old_sides = {s.side_id: s for s in current.sides}
    old_products = {p.product_id: p for p in current.products}
    products = []
    for product in updated.products:
        old = old_products.get(product.product_id)
        sid, rid = product.reference_side_id, product.reference_region_id
        before = next((r for r in old_sides[sid].regions if r.region_id == rid), None) if sid in old_sides else None
        after_side = next((s for s in updated.sides if s.side_id == sid), None)
        after = next((r for r in after_side.regions if r.region_id == rid), None) if after_side else None
        if old is not None and before is not None and sid is not None and rid is not None and after is None:
            continue
        changed = old is not None and (old.name != product.name or old.attributes != product.attributes or old.reference_side_id != sid or old.reference_region_id != rid)
        geometry = old is not None and before is not None and (after is None or before.bbox != after.bbox or before.polygon != after.polygon or before.expected_product_id != after.expected_product_id)
        if changed or geometry:
            product = replace(product, confirmed=False, recognition_key=None)
        products.append(product)
    sides = []
    for side in updated.sides:
        previous = old_sides.get(side.side_id)
        geometry = lambda s: [(r.region_id, r.bbox, r.polygon, r.required_occupied, r.expected_product_id) for r in s.regions]
        identity_changed = any(
            p.reference_side_id == side.side_id and p.product_id in old_products
            and (p.name != old_products[p.product_id].name or p.attributes != old_products[p.product_id].attributes)
            for p in updated.products
        )
        if previous and (geometry(previous) != geometry(side) or identity_changed or previous.comparison_control != side.comparison_control):
            provenance = dict(side.mapping_provenance)
            # A newly accepted generated map carries its own key. Existing keys
            # become stale on manual edits; never reuse them for a different map.
            new_generation = bool(provenance.get("attempt_id")) and provenance.get("attempt_id") != previous.mapping_provenance.get("attempt_id")
            if not new_generation:
                provenance.pop("reuse_key", None)
            side = replace(side, coverage_confirmed=False,
                           mapping_status=side.mapping_status if new_generation else "unreviewed",
                           mapping_provenance=provenance)
        sides.append(side)
    # Keep the prior control as a visible draft proposal, but its fingerprint
    # must revalidate against current products/geometry before any approval.
    return replace(updated, products=products, sides=sides)


def validate_approval(baseline: DisplayBaseline) -> None:
    from .comparison_control import validate_control
    if not baseline.sides:
        raise ValueError("Approval requires at least one side.")
    products = {p.product_id: p for p in baseline.products}
    errors = []
    for side in baseline.sides:
        if not side.coverage_confirmed or side.mapping_status != "human_reviewed":
            errors.append(f"{side.name}: physical coverage is not confirmed")
        try:
            validate_control(baseline, side)
        except ValueError as exc:
            errors.append(str(exc))
        if not side.regions:
            errors.append(f"{side.name}: at least one valid position is required")
        for number, region in enumerate(side.regions, 1):
            if not region.required_occupied:
                continue
            p = products.get(region.expected_product_id)
            if not p or not p.confirmed or not p.name.strip() or p.source == "mock" or p.unresolved or (p.reference_side_id, p.reference_region_id) != (side.side_id, region.region_id):
                errors.append(f"{side.name} position {number}: a confirmed actual product and valid association are required")
    if errors:
        raise ValueError("; ".join(errors))


def recognition_key(side: DisplaySide, provider: RecognitionProvider) -> str:
    return sha256(json.dumps([side.reference_image_sha256, [(r.region_id, r.bbox, r.polygon) for r in side.regions], provider.provider_id, provider.version, getattr(provider, "configuration", {})], sort_keys=True).encode()).hexdigest()


def run_attempt(storage, baseline, side, operation, provider, version, config, work, *, reused=False):
    started = time.monotonic()
    stamp = lambda: datetime.now(timezone.utc).isoformat()
    record = dict(attempt_id=uuid4().hex, started_at=stamp(), baseline_id=baseline.baseline_id, baseline_revision=baseline.revision, side_id=side.side_id, required_side_count=len(baseline.sides), sides_processed=[side.side_id], reference_fingerprint=side.reference_image_sha256, operation=operation, phase="one_time_baseline_setup", provider=provider, model=provider, configuration=config, version=version, requested_position_count=len(side.regions), returned_count=0, unresolved_count=0, rejected_count=0, executed=not reused, reused=reused, usage=dict(input=None, cached_input=None, output=None, reasoning=None), estimated_api_cost=None, currency=None, pricing_version=None, cost_provenance="unavailable", success=False, error_category=None)
    if provider in {"mock-no-recognition", "classical-cv", "sam2-local"}:
        record.update(estimated_api_cost=0, currency="USD", pricing_version="local-no-api-v1", cost_provenance="zero_external_api_cost_by_definition")
    try:
        result = work()
        if isinstance(result, RecognitionResponse):
            record.update(returned_count=len(result.outcomes), unresolved_count=sum(o.unresolved for o in result.outcomes))
        elif hasattr(result, "regions") and operation == "local_position_proposal":
            record["returned_count"] = len(result.regions)
            diagnostics = getattr(result, "diagnostics", None)
            if diagnostics is not None:
                record["provider_diagnostics"] = asdict(diagnostics)
                record["rejected_count"] = sum(value for key, value in asdict(diagnostics).items() if key.startswith("rejected_") and type(value) is int)
        elif hasattr(result, "products") and operation == "mock_product_recognition":
            associated = [p for p in result.products if p.reference_side_id == side.side_id]
            record.update(returned_count=len(associated), unresolved_count=sum(p.unresolved for p in associated))
        record["success"] = True
        return result
    except Exception as exc:
        record["error_category"] = "validation" if isinstance(exc, ValueError) else "operation_failure"
        record["returned_count"] = getattr(exc, "returned_count", 0)
        record["rejected_count"] = record["returned_count"] or len(side.regions)
        raise
    finally:
        record.update(finished_at=stamp(), duration_seconds=time.monotonic()-started)
        storage.record_attempt(baseline.baseline_id, record)


def recognize_products(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str, *, regenerate: bool = False, provider: RecognitionProvider | None = None) -> DisplayBaseline:
    if baseline.status != "draft":
        raise ValueError("Only drafts can generate recognition.")
    side = next(s for s in baseline.sides if s.side_id == side_id)
    provider = provider or MockRecognitionProvider()
    key = recognition_key(side, provider)
    linked = [p for p in baseline.products if p.reference_side_id == side_id]
    reusable = len(linked) == len(side.regions) and all(p.recognition_key == key for p in linked)
    if linked and not reusable and not regenerate:
        raise ValueError("Saved review exists or results are stale; explicitly regenerate to replace it.")
    def work():
        current = storage.load_baseline(baseline.baseline_id)
        if current.revision != baseline.revision or current.status != "draft":
            from .storage import StaleBaselineRevisionError
            raise StaleBaselineRevisionError("Reload before generating from an obsolete revision.")
        if reusable and not regenerate:
            return baseline
        request = RecognitionRequest(side_id, storage.load_side_reference_image_bytes(baseline, side_id), side.reference_image_sha256, tuple(side.regions))
        response = provider.recognize(request)
        if not isinstance(response, RecognitionResponse):
            raise ValueError("Malformed recognition response.")
        try:
            response.validate(request)
        except ValueError as exc:
            exc.returned_count = len(response.outcomes) if isinstance(response.outcomes, (tuple, list)) else 0
            raise
        products = [p for p in baseline.products if p.reference_side_id != side_id]
        regions = []
        for region, outcome in zip(side.regions, [next(o for o in response.outcomes if o.position_id == r.region_id) for r in side.regions]):
            pid = uuid4().hex
            products.append(ProductIdentity(pid, outcome.name or "", dict(outcome.variants), "mock" if provider.provider_id == "mock-no-recognition" else "ai", False, side_id, region.region_id, key, outcome.unresolved))
            regions.append(replace(region, expected_product_id=pid))
        updated = replace(baseline, products=products, sides=[replace(s, regions=regions) if s.side_id == side_id else s for s in baseline.sides], revision=baseline.revision+1)
        return storage.save_draft_update(updated, expected_revision=baseline.revision)
    return run_attempt(storage, baseline, side, "mock_product_recognition", provider.provider_id, provider.version, getattr(provider, "configuration", {}), work, reused=reusable and not regenerate)


def reviewed_product(old: ProductIdentity | None, side_id: str, position_id: str,
                     name: str, attributes: dict[str, str], confirmed: bool) -> ProductIdentity:
    """Shared individual/bulk correction rules; no persistence or confirmation inference."""
    if type(name) is not str or not isinstance(attributes, dict) or any(type(k) is not str or type(v) is not str for k, v in attributes.items()):
        raise ValueError("Product name and string-valued variant details are required.")
    if confirmed and (not name.strip() or name.startswith("MOCK")):
        raise ValueError("Enter an actual product before confirming.")
    pid = old.product_id if old else uuid4().hex
    changed = old and (old.name != name.strip() or old.attributes != attributes or old.source == "mock")
    return ProductIdentity(pid, name.strip(), dict(attributes), "manual", confirmed and not changed, side_id, position_id, None if changed else (old.recognition_key if old else None))


def save_product_review(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str, position_id: str, name: str, attributes: dict[str, str], confirmed: bool) -> DisplayBaseline:
    side = next(s for s in baseline.sides if s.side_id == side_id)
    region = next(r for r in side.regions if r.region_id == position_id)
    old = next((p for p in baseline.products if p.product_id == region.expected_product_id), None)
    product = reviewed_product(old, side_id, position_id, name, attributes, confirmed)
    pid = product.product_id
    updated = replace(baseline, products=[p for p in baseline.products if p.product_id != pid]+[product], sides=[replace(s, regions=[replace(r, expected_product_id=pid) if r.region_id == position_id else r for r in s.regions]) if s.side_id == side_id else s for s in baseline.sides], revision=baseline.revision+1)
    return storage.save_draft_update(updated, expected_revision=baseline.revision)


def confirm_coverage(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str) -> DisplayBaseline:
    """Explicit human attestation; provider completeness never confirms coverage."""
    side = next(s for s in baseline.sides if s.side_id == side_id)
    if not side.regions:
        raise ValueError("An empty map cannot have complete coverage.")
    products = {p.product_id: p for p in baseline.products}
    if any(not products.get(r.expected_product_id) or not products[r.expected_product_id].confirmed
           or products[r.expected_product_id].unresolved for r in side.regions if r.required_occupied):
        raise ValueError("Resolve and confirm required products before confirming coverage.")
    updated = replace(baseline, revision=baseline.revision + 1, sides=[
        replace(s, coverage_confirmed=True, mapping_status="human_reviewed") if s.side_id == side_id else s
        for s in baseline.sides
    ])
    return storage.save_draft_update(updated, expected_revision=baseline.revision)
