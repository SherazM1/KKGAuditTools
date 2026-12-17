"""Approved-side photo inspection orchestration, independent of Streamlit.

No baseline writes, generation calls, or baseline-image reads. One production
photo is compared with saved approved identities and normalized layout geometry.
Reference-layout coordinates are not production pixel coordinates. Ambiguous
structural/perspective correspondence must be unresolved. Accuracy needs live validation.
"""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone, timedelta
from hashlib import sha256
from io import BytesIO
import csv
import json
import time
from uuid import uuid4

from PIL import Image

from .baseline import prepare_reference_image
from .comparison import inspect_image
from .inspection_models import (
    PreparedInspectionImage, ExpectedPosition, ComparisonRequest, ComparisonResponse, PositionException, PositionObservation, ObservedComparison,
    CHECKER_VERSION, IMAGE_VERSION, PROMPT_VERSION, SCHEMA_VERSION, MAX_POSITIONS, REFERENCE_MODE,
)
from .inspection_provider import request_allowance, estimated_cost, PRICING_VERSION
from .storage import validate_baseline, _atomic_write_bytes
from .inspection_evidence import compare_observations, reviewed_layout
from .comparison_control import validate_control, CONTROL_VERSION
from .inspection_provider import comparison_prompt, response_schema

MAX_BATCH_BYTES = 80*1024*1024
MAX_BATCH_PIXELS = 48_000_000


def now():
    return datetime.now(timezone.utc).isoformat()


def lifecycle_event(batch, event):
    batch["lifecycle"] = (batch.get("lifecycle", [])+[dict(event=event, at=now(), status=batch.get("status"),
        request_count=sum(i.get("request_count", 0) for i in batch.get("items", [])))])[-32:]


def polling_active(batch, *, local_worker_active=False):
    """No timers for terminal/interrupted records. Unknown claims never retry."""
    if batch["status"] in ("completed", "worker_interrupted", "budget_review_required"):
        return False
    if local_worker_active:
        return True
    deadline = batch.get("worker_deadline")
    if deadline and datetime.fromisoformat(deadline) <= datetime.now(timezone.utc):
        return False
    return batch.get("worker_state") in ("starting", "active") or any(i["status"] == "processing" for i in batch["items"])


def batch_work_active(batch, *, local_worker_active=False, at=None):
    """Conservative admission guard, including legacy records without tokens."""
    if any(i.get("status") == "processing" or i.get("submission_state") == "uncertain"
           for i in batch.get("items", [])):
        return True
    if batch.get("status") == "completed":
        return False
    if local_worker_active or batch.get("worker_state") == "active":
        return True
    if batch.get("worker_state") == "idle":
        return False
    if batch.get("status") in ("stopped", "worker_interrupted", "budget_review_required"):
        return True
    if batch.get("worker_state") == "starting" and batch.get("ownership_token"):
        return lease_valid(batch, at=at)
    return True  # Legacy/uncertain records require explicit investigation.


def lease_valid(batch, *, at=None):
    try:
        return datetime.fromisoformat(batch["worker_deadline"]) > (at or datetime.now(timezone.utc))
    except (KeyError, TypeError, ValueError):
        return False


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def prepare_inspection_image(image_bytes, max_side):
    prepared = prepare_reference_image(image_bytes)
    with Image.open(BytesIO(prepared.image_bytes)) as image:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        encoded = BytesIO()
        image.save(encoded, format="JPEG", quality=90)
        size = image.size
    return PreparedInspectionImage(prepared.image_sha256, prepared.image_bytes, encoded.getvalue(),
                                   (prepared.width, prepared.height), size)


def approved_context(store, baseline_id, side_id):
    baseline = store.load_baseline(baseline_id)
    validate_baseline(baseline)
    if baseline.status != "approved":
        raise ValueError("Inspect only an approved baseline; reference and mapping remain read-only.")
    side = next((s for s in baseline.sides if s.side_id == side_id), None)
    if side is None or not 1 <= len(side.regions) <= MAX_POSITIONS:
        raise ValueError("Select an approved side with 1..160 mapped positions.")
    products = {p.product_id: p for p in baseline.products}
    control = validate_control(baseline, side)
    positions = []
    regions = {r.region_id: r for r in side.regions}
    for entry in control["positions"]:
        number, region = entry["number"], regions[entry["position_id"]]
        p = products.get(region.expected_product_id)
        if not p or not p.confirmed or p.unresolved or p.source == "mock" or not p.name.strip() or (p.reference_side_id, p.reference_region_id) != (side_id, region.region_id):
            raise ValueError("Every inspected position requires a valid approved identity and variants.")
        positions.append(ExpectedPosition(region.region_id, number, p.name, {k: entry["variants"][k] for k in entry["required_attributes"]},
                                         tuple(entry["reference_box"]), entry["group"], entry["lane"]))
    return baseline, side, tuple(positions), digest(asdict(baseline))


def inspection_key(request, provider):
    return digest([request.production.fingerprint, request.baseline_fingerprint, request.baseline_revision,
                   request.side_id, provider.provider_id, provider.execution_kind, request.configuration,
                   CHECKER_VERSION, IMAGE_VERSION, PROMPT_VERSION, SCHEMA_VERSION, request.reference_mode, request.control_fingerprint])


def validated_cached(store, key, positions):
    cached = store.cached(key)
    if not isinstance(cached, dict) or cached.get("cache_key") != key or cached.get("reference_mode") != REFERENCE_MODE or cached.get("schema_version") != SCHEMA_VERSION or cached.get("checker_version") != CHECKER_VERSION:
        return None
    try:
        response = cached["response"]
        parsed = ComparisonResponse(response["outcome"], response["coverage"], response["correspondence"],
                                    tuple(response["checked"]), tuple(response["unresolved"]),
                                    tuple(PositionException(**e) for e in response["exceptions"]),
                                    observations=tuple(PositionObservation(**o) for o in response["observations"]),
                                    localization=response["localization"], provider_correspondence=response["provider_correspondence"],
                                    backend_validation=response["backend_validation"], row_spans=tuple(response["row_spans"]))
        # An old all-IDs-checked assertion is not usable evidence, even if a
        # cache envelope is misplaced under a current key.
        ObservedComparison(parsed.provider_correspondence, parsed.observations, localization=parsed.localization, row_spans=parsed.row_spans).validate(positions)
        status = parsed.validate({p.position_id for p in positions})
        recomputed = compare_observations(positions, ObservedComparison(parsed.provider_correspondence, parsed.observations, localization=parsed.localization, row_spans=parsed.row_spans))
        if cached["status"] != status or any(getattr(parsed, key) != getattr(recomputed, key) for key in ("outcome", "coverage", "correspondence", "checked", "unresolved", "exceptions", "backend_validation")):
            return None
        return cached
    except (KeyError, ValueError, TypeError):
        return None


@dataclass(frozen=True)
class InspectionPlan:
    baseline_id: str
    baseline_revision: int
    baseline_fingerprint: str
    side_id: str
    side_name: str
    requests: tuple[ComparisonRequest, ...]
    uploads: tuple[dict, ...]
    projected_microusd: int
    reuse_count: int
    positions: tuple[ExpectedPosition, ...]


def plan_batch(store, baseline_id, side_id, uploads, settings, provider):
    """Decode/bound all uploads and preview cost/reuse without any provider call."""
    settings.validate()
    if not isinstance(uploads, list) or not 1 <= len(uploads) <= settings.max_images:
        raise ValueError(f"Upload 1..{settings.max_images} images for this side-photo batch.")
    if sum(len(content) for _, content in uploads) > MAX_BATCH_BYTES:
        raise ValueError("Batch uploads exceed 80 MB.")
    baseline, side, positions, fingerprint = approved_context(store.baselines, baseline_id, side_id)
    requests, entries, seen, projected, reusable, pixels = [], [], {}, 0, 0, 0
    for index, (filename, content) in enumerate(uploads, 1):
        if type(filename) is not str or len(filename) > 512:
            raise ValueError(f"Upload {index}: invalid filename.")
        try:
            image = prepare_inspection_image(content, settings.max_side)
        except ValueError as exc:
            raise ValueError(f"Upload {index} ({filename}): {exc}") from exc
        pixels += image.original_size[0]*image.original_size[1]
        if pixels > MAX_BATCH_PIXELS:
            raise ValueError("Batch decoded pixels exceed 48 million.")
        request = ComparisonRequest(baseline_id, baseline.revision, fingerprint, side_id, positions,
                                    (side.reference_width, side.reference_height), image, settings.configuration,
                                    control_fingerprint=side.comparison_control["fingerprint"])
        allowance = request_allowance(request, settings)
        key = inspection_key(request, provider)
        duplicate = seen.get(image.fingerprint)
        cached = validated_cached(store, key, positions)
        if cached or duplicate:
            reusable += 1
        else:
            projected += allowance["reservation_microusd"]
        uid = uuid4().hex
        seen.setdefault(image.fingerprint, uid)
        entries.append(dict(upload_id=uid, index=index, filename=filename, image_fingerprint=image.fingerprint,
                            original_dimensions=list(image.original_size), submitted_dimensions=list(image.submitted_size),
                            cache_key=key, duplicate_of=duplicate, allowance=allowance))
        requests.append(request)
    return InspectionPlan(baseline_id, baseline.revision, fingerprint, side_id, side.name, tuple(requests), tuple(entries), projected, reusable, positions)


def create_batch(store, plan, settings, provider):
    settings.validate()
    if plan.projected_microusd > settings.budget_microusd:
        raise ValueError("Projected request reservations exceed the configured batch allowance. Reduce the batch or explicitly configure an adequate allowance.")
    baseline, _, _, fingerprint = approved_context(store.baselines, plan.baseline_id, plan.side_id)
    if fingerprint != plan.baseline_fingerprint:
        raise ValueError("Approved baseline changed after preflight.")
    bid = uuid4().hex
    items = []
    batch = dict(batch_id=bid, created_at=now(), phase="recurring_side_photo_inspection", baseline_id=plan.baseline_id,
                 baseline_revision=plan.baseline_revision, baseline_fingerprint=plan.baseline_fingerprint,
                 side_id=plan.side_id, side_name=plan.side_name, configuration=settings.configuration,
                 reference_mode=REFERENCE_MODE, reference_image_count=0,
                 reference_dimensions=list(plan.requests[0].reference_dimensions),
                 uploaded_production_image_count=len(plan.uploads),
                 model=settings.model, provider=provider.provider_id, execution_kind=provider.execution_kind,
                 prompt_version=PROMPT_VERSION, schema_version=SCHEMA_VERSION, checker_version=CHECKER_VERSION,
                 image_version=IMAGE_VERSION, pricing_version=PRICING_VERSION,
                 budget_microusd=settings.budget_microusd, projected_microusd=plan.projected_microusd,
                 expected_positions=[asdict(p) for p in plan.positions], status="ready", stop_requested=False, items=items)
    batch["ownership_token"] = uuid4().hex
    batch["worker_state"] = "starting"
    batch["worker_deadline"] = (
        datetime.fromisoformat(batch["created_at"]) + timedelta(seconds=settings.timeout + 30)
    ).isoformat()
    batch["layout"] = reviewed_layout(plan.positions)
    batch.update(control_fingerprint=plan.requests[0].control_fingerprint, control_version=CONTROL_VERSION, lifecycle=[])
    with store.start_lock(plan.baseline_id, plan.side_id):
        if any(batch_work_active(existing) for existing in store.batches(plan.baseline_id, plan.side_id)):
            raise ValueError("An inspection batch for this approved baseline and side is already active or uncertain. New work is blocked until safe completion; expiry does not release a submission.")
        with store.lock(bid):
            store.directory(bid).mkdir(parents=True, exist_ok=False)
            for entry, request in zip(plan.uploads, plan.requests):
                _atomic_write_bytes(store.image_path(bid, entry["upload_id"]), request.production.normalized)
                items.append(dict(**entry, status="pending", attempt_id=None, response=None, error_category=None,
                                  executed=False, reused=False, request_count=0, reservation_microusd=0,
                                  submitted_image_count=0, production_image_count=0, reference_image_count=0,
                                  reference_mode=REFERENCE_MODE, crop_count=0,
                                  accounted_microusd=0, estimated_cost_microusd=None, usage_unknown=False,
                                  expected_count=len(plan.positions), checked_count=None, mismatched_count=None, unresolved_count=None,
                                  usage=dict(input=None, cached_input=None, output=None, reasoning=None)))
            store.write(batch)
            store.assign_owner(batch)
    return batch


def stop_batch(store, batch_id):
    with store.lock(batch_id):
        batch = store.load(batch_id)
        batch["stop_requested"] = True
        for item in batch["items"]:
            if item["status"] == "pending":
                item["status"] = "stopped"
        batch["status"] = "stopped"
        lifecycle_event(batch, "stop_requested")
        store.write(batch)
    return batch


def resume_batch(store, batch_id):
    """Resume only never-submitted work; failures/in-flight claims are not retried."""
    saved = store.load(batch_id)
    with store.start_lock(saved["baseline_id"], saved["side_id"]):
        if any(
            other["batch_id"] != batch_id and batch_work_active(other)
            for other in store.batches(saved["baseline_id"], saved["side_id"])
        ):
            raise ValueError("Another inspection batch for this approved baseline and side is active.")
        with store.lock(batch_id):
            batch = store.load(batch_id)
            if batch.get("worker_state") == "active" or any(
                i["status"] == "processing" or i.get("submission_state") == "uncertain" for i in batch["items"]
            ):
                raise ValueError("Worker or submission remains uncertain; resume is blocked.")
            if batch["status"] != "stopped":
                raise ValueError("Only safely stopped work can be resumed.")
            batch["ownership_token"] = uuid4().hex
            batch["stop_requested"] = False
            for item in batch["items"]:
                if item["status"] == "stopped":
                    item["status"] = "pending"
            batch["status"] = "ready"
            batch["worker_state"] = "starting"
            batch["worker_deadline"] = (
                datetime.now(timezone.utc)
                + timedelta(seconds=batch["configuration"]["timeout"] + 30)
            ).isoformat()
            lifecycle_event(batch, "resume_requested")
            store.write(batch)
            store.assign_owner(batch)
    return batch


def process_next(store, batch_id, settings, provider, *, ownership_token=None):
    """One sequential claim; reservation is durable before the network boundary."""
    settings.validate()
    token = ownership_token if ownership_token is not None else store.load(batch_id).get("ownership_token")
    with store.execution_lock(batch_id):
        batch = store.load(batch_id)
        if not store.owns(batch, token) or not lease_valid(batch):
            return None
        if any(i.get("submission_state") == "uncertain" for i in batch["items"]):
            return None
        if batch["configuration"] != settings.configuration or batch["provider"] != provider.provider_id or batch["execution_kind"] != provider.execution_kind:
            raise ValueError("Inspection configuration/provider changed; create a new batch.")
        if batch["stop_requested"] or any(i["status"] == "processing" for i in batch["items"]):
            return None
        item = next((i for i in batch["items"] if i["status"] == "pending"), None)
        if item is None:
            if batch["status"] != "completed":
                batch["status"] = "completed"
                lifecycle_event(batch, "batch_completed")
                store.write(batch)
            return None
        # Claim before preparation too; competing sessions must not process another image.
        item.update(status="processing", attempt_id=uuid4().hex, started_at=now(), ownership_token=token)
        batch["status"] = "running"
        batch["worker_deadline"] = (datetime.now(timezone.utc)+timedelta(seconds=settings.timeout+30)).isoformat()
        lifecycle_event(batch, "image_claimed")
        store.write(batch)
        upload_id, attempt_id = item["upload_id"], item["attempt_id"]
    started = time.monotonic()
    result = dict(item)
    try:
        baseline, side, positions, fingerprint = approved_context(store.baselines, batch["baseline_id"], batch["side_id"])
        if fingerprint != batch["baseline_fingerprint"]:
            raise ValueError("Approved baseline content changed.")
        production = prepare_inspection_image(store.image_path(batch_id, upload_id).read_bytes(), settings.max_side)
        request = ComparisonRequest(baseline.baseline_id, baseline.revision, fingerprint, side.side_id, positions,
                                    (side.reference_width, side.reference_height), production, settings.configuration,
                                    control_fingerprint=side.comparison_control["fingerprint"])
        result.update(submitted_image_fingerprint=sha256(production.submitted).hexdigest(),
                      neutral_request_context_hash=digest(dict(prompt=comparison_prompt(request), schema=response_schema())),
                      control_fingerprint=request.control_fingerprint)
        key = inspection_key(request, provider)
        if key != item["cache_key"]:
            raise ValueError("Image or checker configuration changed.")
        cached = validated_cached(store, key, positions)
        if cached:
            result.update(status=cached["status"], response=cached["response"], reused=True,
                          estimated_cost_microusd=0, reused_from_attempt=cached["attempt_id"],
                          original_analysis_cost=cached["cost_provenance"])
        elif item["duplicate_of"]:
            result.update(status="skipped", error_category="duplicate_analysis_not_available")
        else:
            allowance = request_allowance(request, settings)
            reserve = allowance["reservation_microusd"]
            with store.execution_lock(batch_id):
                current = store.load(batch_id)
                current_item = next(i for i in current["items"] if i["upload_id"] == upload_id)
                if (not store.owns(current, token) or not lease_valid(current)
                        or current_item["attempt_id"] != attempt_id or current_item["status"] != "processing"):
                    result.update(status="stopped", error_category="ownership_expired")
                    reserve = None
                elif current["stop_requested"]:
                    result.update(status="stopped")
                    reserve = None
                elif sum(i["accounted_microusd"] for i in current["items"])+reserve > current["budget_microusd"]:
                    result.update(status="budget_skipped", error_category="batch_allowance_exhausted")
                    reserve = None
                else:
                    current_item.update(submission_state="may_be_in_flight", reservation_microusd=reserve, accounted_microusd=reserve, usage_unknown=True,
                                        executed=True, request_count=1, submitted_image_count=1,
                                        production_image_count=1, reference_image_count=0, allowance=allowance)
                    result.update(current_item)
                    store.write(current)
            # The durable processing claim and may_be_in_flight marker block
            # every transfer even if we pause here, before entering the provider.
            # Expiry never clears either. No side lock is held during the call.
            if reserve is not None:
                provider_started = time.monotonic()
                try:
                    response = inspect_image(request=request, provider=provider)
                finally:
                    result["provider_seconds"] = time.monotonic()-provider_started
                result.update(usage=response.usage, provider_request_id=response.request_id)
                status = response.validate({p.position_id for p in positions})
                result.update(status=status, response=json.loads(json.dumps(asdict(response), allow_nan=False)), checked_count=len(response.checked),
                              unresolved_count=len(response.unresolved),
                              mismatched_count=sum(e.kind != "unable_to_verify" for e in response.exceptions))
    except Exception as exc:
        category = getattr(exc, "category", "validation" if isinstance(exc, ValueError) else "processing_failure")
        if category not in ("validation", "processing_failure", "timeout", "authentication", "rate_limit", "provider_failure", "invalid_response", "incomplete_or_refused"):
            category = "provider_failure"
        result.update(status="error", error_category=category)
        if hasattr(exc, "observed_evidence"):
            result["observed_evidence"] = exc.observed_evidence
        if hasattr(exc, "usage"):
            result["usage"] = exc.usage
        request_id = getattr(exc, "request_id", None)
        result["provider_request_id"] = request_id if type(request_id) is str and len(request_id) <= 200 else None
    result.update(finished_at=now(), duration_seconds=time.monotonic()-started, expected_count=len(batch["expected_positions"]))
    if result["response"] is not None:
        result.update(checked_count=len(result["response"]["checked"]), unresolved_count=len(result["response"]["unresolved"]),
                      mismatched_count=sum(e["kind"] != "unable_to_verify" for e in result["response"]["exceptions"]))
    if result["executed"]:
        usage = result["usage"]
        if not isinstance(usage, dict) or any(v is not None and (type(v) is not int or v < 0) for v in usage.values()):
            usage = dict(input=None, cached_input=None, output=None, reasoning=None)
            result.update(status="error", error_category="invalid_usage", response=None)
        result["usage"] = {k: usage.get(k) for k in ("input", "cached_input", "output", "reasoning")}
        cost = estimated_cost(result["usage"])
        result.update(estimated_cost_microusd=cost, usage_unknown=cost is None,
                      accounted_microusd=result["reservation_microusd"] if cost is None else cost)
    result["pricing_provenance"] = dict(version=PRICING_VERSION, currency="USD", estimate_not_invoice=True,
                                         mock=provider.execution_kind == "mock")
    if result["executed"]:
        # A transport failure without a response cannot establish remote completion.
        uncertain = (result["error_category"] in ("timeout", "processing_failure", "provider_failure")
                     and result["response"] is None and not result.get("provider_request_id")
                     and all(v is None for v in result["usage"].values()))
        result["submission_state"] = "uncertain" if uncertain else "settled"
    if (
        result["response"] is not None
        and result["status"] in ("match", "mismatch", "needs_review")
        and not result["reused"]
    ):
        try:
            store.cache(
                item["cache_key"],
                dict(
                    cache_key=item["cache_key"],
                    reference_mode=REFERENCE_MODE,
                    schema_version=SCHEMA_VERSION,
                    checker_version=CHECKER_VERSION,
                    status=result["status"],
                    response=result["response"],
                    attempt_id=attempt_id,
                    cost_provenance=dict(
                        estimated_cost_microusd=(
                            result["estimated_cost_microusd"]
                        ),
                        usage=result["usage"],
                        pricing_version=PRICING_VERSION,
                        execution_kind=provider.execution_kind,
                        provider_request_id=result.get(
                            "provider_request_id"
                        ),
                    ),
                ),
            )
        except OSError:
            result["cache_warning"] = (
                "Analysis completed, but saving its reusable cache "
                "failed. The result is retained in this batch."
            )
    with store.lock(batch_id):
        latest = store.load(batch_id)
        settled = False
        for i, entry in enumerate(latest["items"]):
            if entry["upload_id"] == upload_id and entry["attempt_id"] == attempt_id:
                latest["items"][i] = result
                settled = True
        if not settled:
            return result  # A late result can settle only its original claim.
        if result.get("submission_state") == "uncertain":
            latest["status"] = "worker_interrupted"
        if sum(i["accounted_microusd"] for i in latest["items"]) > latest["budget_microusd"]:
            latest["stop_requested"] = True
            latest["status"] = "budget_review_required"
        store.write(latest)
    return result


def run_batch(store, batch_id, settings, provider, *, ownership_token=None):
    token = ownership_token if ownership_token is not None else store.load(batch_id).get("ownership_token")
    while process_next(store, batch_id, settings, provider, ownership_token=token) is not None:
        pass


def batch_summary(batch):
    items = batch["items"]
    counts = {s: sum(i["status"] == s for i in items) for s in ("match", "mismatch", "needs_review", "error", "pending", "processing", "stopped", "budget_skipped", "skipped")}
    if counts["match"] == len(items):
        message = f"All {len(items)} images match the approved {batch['side_name']} layout."
    else:
        attention = counts["mismatch"]+counts["needs_review"]+counts["error"]
        unchecked = sum(counts[s] for s in ("pending", "processing", "stopped", "budget_skipped", "skipped"))
        message = f"{attention} of {len(items)} images need attention."
        if unchecked:
            message += f" {unchecked} images remain unchecked."
    duplicates = sum(bool(i["duplicate_of"]) for i in items)
    if duplicates:
        message += f" {duplicates} duplicate uploads are not independent physical-display evidence."
    elif any(i["reused"] for i in items):
        message += " Reused photo analyses are not independent physical-display evidence."
    known_costs = [i["estimated_cost_microusd"] for i in items if i["estimated_cost_microusd"] is not None]
    return dict(message=message, counts=counts, reused=sum(i["reused"] for i in items),
                processing_seconds=sum(i.get("duration_seconds", 0) for i in items),
                request_count=sum(i["request_count"] for i in items),
                reserved_microusd=sum(i["reservation_microusd"] for i in items),
                accounted_microusd=sum(i["accounted_microusd"] for i in items),
                reported_estimated_microusd=sum(known_costs) if known_costs else None,
                estimated_total_microusd=None if any(i["usage_unknown"] or i["status"] in ("pending", "processing", "stopped") for i in items) else sum(known_costs),
                unknown_usage_count=sum(i["usage_unknown"] for i in items))


def export_diagnostics(batch):
    rows = []
    for item in batch["items"]:
        row = {k: v for k, v in batch.items() if k not in ("items", "expected_positions")}
        row.update(item)
        row["batch_totals"] = batch_summary(batch)
        rows.append(row)
    # CSV values for unknown counters remain JSON null, never invented zeros.
    import io
    text = io.StringIO()
    fields = sorted({key for row in rows for key in row})
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    def csv_value(value):
        if isinstance(value, (dict, list)) or value is None:
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
            return "'"+value
        return value
    writer.writerows([{k: csv_value(v) for k, v in row.items()} for row in rows])
    return json.dumps(dict(batch=batch, totals=batch_summary(batch)), indent=2, ensure_ascii=False), text.getvalue()
