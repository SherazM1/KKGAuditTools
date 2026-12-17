"""Side-photo inspection software tests. Stubs do not establish recognition accuracy."""
from concurrent.futures import ThreadPoolExecutor
from display_control_helpers import reviewed_structure, localized_evidence, observation_wire
from dataclasses import asdict, replace
from datetime import datetime, timezone, timedelta
from io import BytesIO
import json
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from display_compliance.baseline import prepare_baseline, ReferenceUpload
from display_compliance.comparison_control import build_control, control_rows
from display_compliance.models import ProductIdentity, ProductRegion
from display_compliance.lifecycle import confirm_coverage
from display_compliance.storage import LocalBaselineStorage
from display_compliance.inspection_models import ComparisonResponse, PositionException, ObservedComparison, PositionObservation, REFERENCE_MODE, PROMPT_VERSION, CHECKER_VERSION, MAX_POSITIONS
from display_compliance import inspection_provider
from display_compliance.inspection_provider import (
    InspectionSettings, InspectionUnavailable, InspectionProviderError, OpenAIComparisonProvider,
    MODEL, PRICING_VERSION, request_allowance, estimated_cost,
)
from display_compliance.inspection_service import (
    approved_context, plan_batch, create_batch, process_next, run_batch, stop_batch, resume_batch,
    batch_summary, export_diagnostics, prepare_inspection_image, inspection_key,
)
from display_compliance.inspection_storage import InspectionStorage


def photo(color="white", size=(120, 160)):
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def setup(tmp_path):
    baselines = LocalBaselineStorage(tmp_path)
    prepared = prepare_baseline(name="Approved battery/card test", category="mixed", uploads=[ReferenceUpload("Front", "ref.png", photo())])
    b = prepared.baseline
    baselines.save_prepared_baseline(b, prepared.reference_images)
    sid = b.sides[0].side_id
    products = [ProductIdentity("product1", "Battery brand A", {"pack_count": "4"}, "manual", True, sid, "p1"),
                ProductIdentity("product2", "Gift card brand A", {"denomination": "$25"}, "manual", True, sid, "p2")]
    b = baselines.save_draft_update(replace(b, revision=2, products=products,
        sides=[replace(b.sides[0], regions=[ProductRegion("p1", (0, 0, 40, 50), expected_product_id="product1"),
                                           ProductRegion("p2", (40, 0, 40, 50), expected_product_id="product2")])]), expected_revision=1)
    b = confirm_coverage(baselines, b, sid)
    b = reviewed_structure(baselines, b)
    b = baselines.approve(b.baseline_id, expected_revision=b.revision)
    settings = InspectionSettings(enabled=True, api_key="stub-only-not-a-key", model=MODEL, pricing_version=PRICING_VERSION)
    return InspectionStorage(baselines), b, settings


class Stub:
    provider_id = "comparison-test-stub"
    execution_kind = "mock"
    def __init__(self, responses=None):
        self.calls = []
        self.responses = list(responses or [])
    def compare(self, request):
        self.calls.append(request)
        if self.responses:
            result = self.responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return localized_evidence(request.positions, result) if isinstance(result, ObservedComparison) else result
        return localized_evidence(request.positions, ObservedComparison("established", tuple(PositionObservation(p.number, "Battery brand A" if p.number == 1 else "Gift card brand A", {"pack_count": "4"} if p.number == 1 else {"denomination": "$25"}, "observed") for p in request.positions),
                                  dict(input=1000, cached_input=0, output=100, reasoning=0), "stub-request"))


def create(store, b, settings, provider, uploads=None):
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, uploads or [("new.png", photo("red"))], settings, provider)
    return create_batch(store, plan, settings, provider)


def test_match_compact_context_and_baseline_immutable(setup):
    store, b, settings = setup
    provider = Stub()
    metadata_path = store.baselines.root / b.baseline_id / "baseline.json"
    original = metadata_path.read_bytes()
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("correct.png", photo("red"))], settings, provider)
    assert not provider.calls and plan.projected_microusd == 318000
    batch = create_batch(store, plan, settings, provider)
    assert not provider.calls
    assert batch["reference_dimensions"] == [120, 160] and batch["reference_image_count"] == 0
    assert "reference_submitted_dimensions" not in batch
    run_batch(store, batch["batch_id"], settings, provider)
    saved = store.load(batch["batch_id"])
    result, = saved["items"]
    assert result["status"] == "match" and result["checked_count"] == 2 and result["request_count"] == 1
    assert result["reservation_microusd"] == 318000 and result["estimated_cost_microusd"] == 1200
    assert result["duration_seconds"] >= result["provider_seconds"] >= 0
    assert result["reference_mode"] == "structured_map_only"
    assert result["reference_image_count"] == 0 and result["production_image_count"] == 1
    assert result["submitted_image_count"] == 1 and result["crop_count"] == 0
    assert batch_summary(saved)["message"] == "All 1 images match the approved Front layout."
    assert metadata_path.read_bytes() == original and store.baselines.load_baseline(b.baseline_id) == b
    neutral, = provider.calls
    assert not hasattr(neutral.positions[0], "name") and not hasattr(neutral.positions[0], "variants")
    request = plan.requests[0]
    assert request.positions[1].variants == {"denomination": "$25"}
    from display_compliance.inspection_provider import comparison_prompt
    prompt = comparison_prompt(request)
    assert "pack_count" in prompt and "denomination" in prompt and "confirmation" not in prompt and "diagnostics" not in prompt
    compact = json.loads(prompt.rsplit("\n", 1)[1])
    assert compact["reference_mode"] == "structured_map_only"
    assert compact["reference_dimensions"] == [120, 160]
    assert "baseline_fingerprint" not in compact
    assert compact["positions"][0] == dict(n=1, required_attribute_keys=["pack_count"], reference_xywh=[0, 0, 1/3, .3125], row=1, column_in_row=1)
    assert "NOT guaranteed pixel locations" in prompt and "EXACTLY ONCE" in prompt
    assert not hasattr(request, "reference")
    json_text, csv_text = export_diagnostics(saved)
    assert json.loads(json_text)["batch"]["phase"] == "recurring_side_photo_inspection"
    assert json.loads(json_text)["batch"]["reference_mode"] == "structured_map_only"
    assert "reference_image_count" in csv_text and "production_image_count" in csv_text and "structured_map_only" in csv_text
    assert "provider_seconds" in csv_text and "stub-only-not-a-key" not in json_text


@pytest.mark.parametrize("identity,variants", [("Battery brand B", {"pack_count": "4"}), ("Battery brand A", {"pack_count": "8"})])
def test_swaps_report_each_affected_position(setup, identity, variants):
    store, b, settings = setup
    response = ObservedComparison("established", (
        PositionObservation(1, identity, variants, "observed"),
        PositionObservation(2, "Gift card brand A", {"denomination": "$50"}, "observed")))
    provider = Stub([response])
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "mismatch" and item["mismatched_count"] == 2
    assert {e["position_id"] for e in item["response"]["exceptions"]} == {"p1", "p2"}


def test_empty_unreadable_and_known_mismatch_remain_distinct(setup):
    store, b, settings = setup
    response = ObservedComparison("established", (
        PositionObservation(1, None, {}, "empty"), PositionObservation(2, None, {}, "unable_to_verify")))
    provider = Stub([response])
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "mismatch" and item["unresolved_count"] == 1
    assert [e["kind"] for e in item["response"]["exceptions"]] == ["empty", "unable_to_verify"]


@pytest.mark.parametrize("changes", [
    dict(checked=("p1",)), dict(checked=("p1", "p1")), dict(checked=("p1", "unknown")),
    dict(unresolved=("p2",)), dict(coverage="incomplete"), dict(correspondence="uncertain"),
    dict(outcome="needs_review"), dict(exceptions=(PositionException("p1", "unable_to_verify", "Unreadable"),)),
    dict(exceptions=(PositionException("p1", "empty", "Vacant"),)),
    dict(exceptions=(PositionException("unknown", "empty", "Vacant"),)),
    dict(checked=2), dict(exceptions=(PositionException("p1", "empty", "x"*241),)),
])
def test_invalid_accounting_never_passes_or_caches(setup, changes):
    store, b, settings = setup
    response = replace(ComparisonResponse("match", "complete", "established", ("p1", "p2"), (), ()), **changes)
    provider = Stub([response])
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "error" and store.cached(item["cache_key"]) is None
    assert item["accounted_microusd"] == item["reservation_microusd"]  # Unknown usage is retained.


def test_parser_bounds_and_duplicate_exception_ids():
    for text in ("{}", "[]", "not json", " "*64001, '{"outcome":"match","outcome":"match"}'):
        with pytest.raises(ValueError):
            ObservedComparison.from_json(text)
    response = ComparisonResponse("mismatch", "complete", "established", ("p1", "p2"), (),
        (PositionException("p1", "wrong_product", "Wrong"), PositionException("p1", "empty", "Vacant")))
    with pytest.raises(ValueError):
        response.validate({"p1", "p2"})


def test_settings_fail_closed_and_do_not_inherit_baseline_or_shelf_settings():
    generic = dict(OPENAI_API_KEY="shelf-secret", DISPLAY_COMPLIANCE_ENABLED="true", DISPLAY_COMPLIANCE_MODEL="gpt-5.5-2026-04-23")
    with pytest.raises(InspectionUnavailable):
        InspectionSettings.from_server(environ=generic)
    env = dict(DISPLAY_COMPLIANCE_OPENAI_API_KEY="inspection-stub", DISPLAY_COMPLIANCE_INSPECTION_ENABLED="true",
               DISPLAY_COMPLIANCE_INSPECTION_MODEL=MODEL, DISPLAY_COMPLIANCE_INSPECTION_PRICING_VERSION=PRICING_VERSION)
    settings = InspectionSettings.from_server(environ=env)
    assert settings.model == MODEL and "inspection-stub" not in repr(settings)
    for changes in (dict(enabled=False), dict(model="unpriced"), dict(pricing_version=""), dict(detail="auto"), dict(timeout=float("nan")), dict(max_images=11), dict(max_batch_usd="NaN")):
        with pytest.raises((ValueError, ArithmeticError)):
            replace(settings, **changes).validate()


def test_approved_only_upload_limits_orientation_and_metadata(setup):
    store, b, settings = setup
    provider = Stub()
    path = store.baselines.root/b.baseline_id/"baseline.json"
    payload = json.loads(path.read_text())
    payload["status"] = "draft"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="approved"):
        create(store, b, settings, provider)
    payload["status"] = "approved"
    path.write_text(json.dumps(payload))
    for uploads in ([('bad.png', b'not an image')], [(str(i), photo()) for i in range(3)], [("huge.png", b"x"*(20*1024*1024+1))]):
        with pytest.raises(ValueError):
            plan_batch(store, b.baseline_id, b.sides[0].side_id, uploads, settings, provider)
    exif = Image.Exif()
    exif[274] = 6
    jpeg = BytesIO()
    Image.new("RGB", (80, 40), "red").save(jpeg, format="JPEG", exif=exif)
    im = prepare_inspection_image(jpeg.getvalue(), 512)
    assert im.original_size == (40, 80)
    with Image.open(BytesIO(im.normalized)) as normalized:
        assert not normalized.getexif()
    assert not provider.calls


def test_duplicate_filenames_identical_photos_and_cached_reopening(setup):
    store, b, settings = setup
    provider = Stub()
    uploads = [("same.png", photo("red")), ("same.png", photo("blue"))]
    batch = create(store, b, settings, provider, uploads)
    run_batch(store, batch["batch_id"], settings, provider)
    assert len(provider.calls) == 2
    saved = store.load(batch["batch_id"])
    assert len({i["upload_id"] for i in saved["items"]}) == 2
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("renamed.png", photo("red")), ("renamed.png", photo("red"))], settings, provider)
    assert plan.projected_microusd == 0 and plan.reuse_count == 2
    batch = create_batch(store, plan, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    saved = store.load(batch["batch_id"])
    assert len(provider.calls) == 2 and all(i["reused"] for i in saved["items"])
    assert all(i["request_count"] == 0 and i["estimated_cost_microusd"] == 0 for i in saved["items"])
    assert all(i["reference_image_count"] == 0 and i["production_image_count"] == 0 for i in saved["items"])
    assert saved["items"][1]["duplicate_of"] == saved["items"][0]["upload_id"]
    assert "not independent" in batch_summary(saved)["message"]
    export_diagnostics(saved)
    store.load(batch["batch_id"])
    assert len(provider.calls) == 2


def test_failures_do_not_erase_completed_results_or_retry_duplicates(setup):
    store, b, settings = setup
    provider = Stub([InspectionProviderError("timeout")])
    batch = create(store, b, settings, provider, [("same.png", photo("red")), ("same.png", photo("red"))])
    run_batch(store, batch["batch_id"], settings, provider)
    saved = store.load(batch["batch_id"])
    assert [i["status"] for i in saved["items"]] == ["error", "pending"] and len(provider.calls) == 1
    assert saved["items"][0]["submission_state"] == "uncertain"
    assert saved["items"][0]["accounted_microusd"] == saved["items"][0]["reservation_microusd"] > 0
    assert "unchecked" in batch_summary(saved)["message"] and not batch_summary(saved)["message"].startswith("All")
    with pytest.raises(ValueError, match="already active"):
        create(store, b, settings, Stub())


def test_failure_does_not_erase_previously_completed_result(setup):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider, [("correct.png", photo("blue")), ("error.png", photo("green"))])
    first = process_next(store, batch["batch_id"], settings, provider)
    provider.responses = [InspectionProviderError("provider_failure")]
    run_batch(store, batch["batch_id"], settings, provider)
    assert store.load(batch["batch_id"])["items"][0] == first
    assert store.load(batch["batch_id"])["items"][1]["status"] == "error"


def test_cache_write_failure_keeps_result_usage_and_cost_in_batch_ledger(setup, monkeypatch):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider)

    def fail_cache(*args, **kwargs):
        raise OSError("cache unavailable")

    monkeypatch.setattr(store, "cache", fail_cache)
    result = process_next(store, batch["batch_id"], settings, provider)

    saved_item = store.load(batch["batch_id"])["items"][0]
    assert len(provider.calls) == 1
    assert result["status"] == saved_item["status"] == "match"
    assert result["cache_warning"] in saved_item["cache_warning"]
    assert saved_item["response"] is not None
    assert saved_item["usage"] == dict(input=1000, cached_input=0, output=100, reasoning=0)
    assert saved_item["estimated_cost_microusd"] == estimated_cost(saved_item["usage"])


def test_first_completion_transition_records_one_lifecycle_event(setup):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider)

    assert process_next(store, batch["batch_id"], settings, provider)["status"] == "match"
    assert process_next(store, batch["batch_id"], settings, provider) is None

    completed = store.load(batch["batch_id"])
    events = [event for event in completed["lifecycle"] if event["event"] == "batch_completed"]
    assert completed["status"] == "completed"
    assert len(events) == 1 and events[0]["status"] == "completed"


def test_completed_process_next_does_not_write_or_call_provider(setup, monkeypatch):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider)
    process_next(store, batch["batch_id"], settings, provider)
    process_next(store, batch["batch_id"], settings, provider)
    calls = len(provider.calls)
    writes = []
    monkeypatch.setattr(store, "write", lambda batch: writes.append(batch))

    assert process_next(store, batch["batch_id"], settings, provider) is None
    assert writes == []
    assert len(provider.calls) == calls == 1


def test_stop_resume_preserves_completed_and_never_retries_attempts(setup):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider, [("one.png", photo("red")), ("two.png", photo("blue"))])
    first = process_next(store, batch["batch_id"], settings, provider)
    stopped = stop_batch(store, batch["batch_id"])
    assert stopped["items"][0] == first and stopped["items"][1]["status"] == "stopped"
    assert process_next(store, batch["batch_id"], settings, provider) is None and len(provider.calls) == 1
    resume_batch(store, batch["batch_id"])
    run_batch(store, batch["batch_id"], settings, provider)
    assert len(provider.calls) == 2 and store.load(batch["batch_id"])["items"][0] == first


def test_atomic_concurrent_claim_and_unknown_usage_reservation(setup):
    store, b, settings = setup
    entered, release = threading.Event(), threading.Event()
    class Slow(Stub):
        def compare(self, request):
            self.calls.append(request)
            entered.set()
            assert release.wait(5)
            return localized_evidence(request.positions, ObservedComparison("established", (PositionObservation(1, "Battery brand A", {"pack_count": "4"}, "observed"), PositionObservation(2, "Gift card brand A", {"denomination": "$25"}, "observed"))))
    provider = Slow()
    batch = create(store, b, settings, provider)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(process_next, store, batch["batch_id"], settings, provider)
        assert entered.wait(5)
        ledger = store.load(batch["batch_id"])
        assert ledger["items"][0]["accounted_microusd"] == 318000
        assert pool.submit(process_next, store, batch["batch_id"], settings, provider).result(5) is None
        release.set()
        assert first.result(5)["usage_unknown"]
    assert len(provider.calls) == 1
    item = store.load(batch["batch_id"])["items"][0]
    assert item["estimated_cost_microusd"] is None and item["accounted_microusd"] == 318000
    assert batch_summary(store.load(batch["batch_id"]))["reported_estimated_microusd"] is None
    assert batch_summary(store.load(batch["batch_id"]))["estimated_total_microusd"] is None


def test_budget_exhaustion_cache_eviction_is_rechecked_before_every_request(setup):
    store, b, settings = setup
    provider = Stub()
    warmup = create(store, b, settings, provider, [("warm.png", photo("red"))])
    run_batch(store, warmup["batch_id"], settings, provider)
    settings = replace(settings, max_batch_usd="0.4")
    # Warm again with the changed config because cache keys include it.
    warmup = create(store, b, settings, provider, [("warm.png", photo("red"))])
    run_batch(store, warmup["batch_id"], settings, provider)
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("one.png", photo("red")), ("two.png", photo("blue"))], settings, provider)
    assert plan.projected_microusd == 318000
    batch = create_batch(store, plan, settings, provider)
    store.cache_path(plan.uploads[0]["cache_key"]).unlink()
    # First fresh request returns no usage, so its reservation cannot be released.
    provider.responses = [ObservedComparison("established", (PositionObservation(1, "Battery brand A", {"pack_count": "4"}, "observed"), PositionObservation(2, "Gift card brand A", {"denomination": "$25"}, "observed")))]
    calls_before = len(provider.calls)
    run_batch(store, batch["batch_id"], settings, provider)
    saved = store.load(batch["batch_id"])
    assert len(provider.calls) == calls_before+1
    assert saved["items"][1]["status"] == "budget_skipped"
    assert batch_summary(saved)["accounted_microusd"] == 318000
    with pytest.raises(ValueError, match="allowance"):
        create(store, b, replace(settings, max_batch_usd="0.01"), provider)


def test_cache_invalidation_baseline_and_checker_configuration(setup, monkeypatch):
    import display_compliance.inspection_service as service
    store, b, settings = setup
    provider = Stub()
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("one.png", photo("red"))], settings, provider)
    request = plan.requests[0]
    key = inspection_key(request, provider)
    assert inspection_key(replace(request, baseline_revision=request.baseline_revision+1), provider) != key
    assert inspection_key(replace(request, baseline_fingerprint="changed"), provider) != key
    assert inspection_key(replace(request, side_id="other"), provider) != key
    assert inspection_key(replace(request, configuration={**request.configuration, "detail": "original"}), provider) != key
    monkeypatch.setattr(service, "CHECKER_VERSION", "next")
    assert inspection_key(request, provider) != key


def test_injected_sdk_request_limits_no_retries_and_usage(setup):
    store, b, settings = setup
    calls, initialization = [], []
    response_data = observation_wire(Stub().compare(SimpleNamespace(positions=approved_context(store.baselines, b.baseline_id, b.sides[0].side_id)[2])))
    def create_response(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status="completed", output_text=json.dumps(response_data), _request_id="test-id",
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100, input_tokens_details=SimpleNamespace(cached_tokens=200), output_tokens_details=SimpleNamespace(reasoning_tokens=20)))
    def factory(**kwargs):
        initialization.append(kwargs)
        return SimpleNamespace(responses=SimpleNamespace(create=create_response), close=lambda: None)
    provider = OpenAIComparisonProvider(settings, client_factory=factory)
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    assert len(calls) == 1 and initialization[0]["max_retries"] == 0 and initialization[0]["timeout"] == 90
    assert calls[0]["max_output_tokens"] == 4000 and calls[0]["reasoning"] == {"effort": "none"}
    content = calls[0]["input"][0]["content"]
    assert len(content) == 2
    images = [c for c in content if c["type"] == "input_image"]
    assert len(images) == 1
    import base64
    assert base64.b64decode(images[0]["image_url"].split(",", 1)[1]) == prepare_inspection_image(photo("red"), settings.max_side).submitted
    assert all(k not in calls[0] for k in ("previous_response_id", "conversation", "tools"))
    item = store.load(batch["batch_id"])["items"][0]
    assert item["usage"]["cached_input"] == 200 and item["usage"]["reasoning"] == 20
    assert item["estimated_cost_microusd"] == estimated_cost(dict(input=1000, cached_input=200, output=100, reasoning=20))
    assert item["provider_request_id"] == "test-id" and batch["execution_kind"] == "mock"


def test_local_prompt_failure_precedes_client_creation(setup, monkeypatch):
    store, b, settings = setup
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, Stub())
    factory_calls = []
    provider = OpenAIComparisonProvider(settings, client_factory=lambda **kwargs: factory_calls.append(kwargs))

    def invalid_prompt(request):
        raise InspectionUnavailable("Invalid local prompt context.")

    monkeypatch.setattr(inspection_provider, "comparison_prompt", invalid_prompt)
    with pytest.raises(InspectionUnavailable, match="Invalid local prompt context"):
        provider.compare(plan.requests[0].neutral())
    assert not factory_calls


def test_map_only_never_reads_baseline_imagery_or_generates_baseline(setup, monkeypatch):
    from display_compliance import automatic_mapping, lifecycle
    store, b, settings = setup
    provider = Stub()
    def forbidden(*args, **kwargs):
        pytest.fail("Comparison attempted to read reference imagery or generate baseline work")
    monkeypatch.setattr(store.baselines, "load_side_reference_image_bytes", forbidden)
    monkeypatch.setattr(store.baselines, "load_reference_image_bytes", forbidden)
    monkeypatch.setattr(automatic_mapping, "generate_placement_map", forbidden)
    monkeypatch.setattr(lifecycle, "recognize_products", forbidden)
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    assert store.load(batch["batch_id"])["items"][0]["status"] == "match"
    assert len(provider.calls) == 1 and store.baselines.load_baseline(b.baseline_id) == b


def test_allowance_counts_only_production_and_actual_map_context(setup):
    store, b, settings = setup
    provider = Stub()
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, provider)
    request = plan.requests[0]
    allowance = request_allowance(request, settings)
    neutral_allowance = request_allowance(request.neutral(), settings)
    assert neutral_allowance["required_observation_token_floor"] == allowance["required_observation_token_floor"]
    assert allowance["reference_mode"] == "structured_map_only"
    assert allowance["reference_image_count"] == 0 and allowance["production_image_count"] == 1
    assert allowance["image_patch_counts"] == [20]  # ceil(120/32)*ceil(160/32)
    assert allowance["image_token_upper_bound"] == 24
    more_map_text = replace(request, positions=(replace(request.positions[0], variants={"pack_count": "4", "size": "AA long visible detail"}), request.positions[1]))
    assert request_allowance(more_map_text, settings)["context_utf8_bytes"] > allowance["context_utf8_bytes"]
    # Reference layout dimensions are metadata, never image-token charges.
    larger_layout = replace(request, reference_dimensions=(3024, 4032))
    assert request_allowance(larger_layout, settings)["image_token_upper_bound"] == 24


def test_allowance_floor_ignores_retained_optional_variants(setup):
    store, b, settings = setup
    side = b.sides[0]
    products = [
        replace(product, attributes={**product.attributes, "promo_text": "Optional seasonal line"})
        if product.product_id == "product1" else product
        for product in b.products
    ]
    expanded = replace(b, products=products)
    expanded_side = expanded.sides[0]
    rows, _ = control_rows(expanded, expanded_side)
    control = build_control(expanded, expanded_side, rows, numbering_acknowledged=True)
    expanded = replace(expanded, sides=[
        replace(candidate, comparison_control=control) if candidate.side_id == side.side_id else candidate
        for candidate in expanded.sides
    ])

    class BaselineReader:
        def load_baseline(self, baseline_id):
            return expanded

    _, _, positions, _ = approved_context(BaselineReader(), b.baseline_id, side.side_id)
    plan = plan_batch(store, b.baseline_id, side.side_id, [("new.png", photo("red"))], settings, Stub())
    request = replace(plan.requests[0], positions=positions)
    assert any("promo_text" in position["variants"] for position in control["positions"])
    assert request.positions[0].variants == {"pack_count": "4"}
    assert request_allowance(request, settings)["required_observation_token_floor"] == 608


@pytest.mark.parametrize("number", [0, MAX_POSITIONS + 1])
def test_comparison_request_rejects_out_of_range_position_numbers(setup, number):
    store, b, settings = setup
    request = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, Stub()).requests[0]
    with pytest.raises(ValueError, match=f"unique integers from 1 to {MAX_POSITIONS}"):
        replace(request, positions=(replace(request.positions[0], number=number), request.positions[1]))


def test_neutral_conversion_rejects_invalid_slot_attributes(setup):
    store, b, settings = setup
    request = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, Stub()).requests[0]
    invalid_position = replace(request.positions[0], variants={"x" * 81: "value"})
    invalid_request = replace(request, positions=(invalid_position, request.positions[1]))

    with pytest.raises(ValueError, match="attribute keys exceed schema limits"):
        invalid_request.neutral()


@pytest.mark.parametrize("field,value", [
    ("reference_dimensions", None), ("reference_dimensions", (0, 160)), ("reference_dimensions", (120, float("nan"))),
    ("positions", ()), ("reference_mode", "reference_photo"),
])
def test_missing_layout_contract_cannot_reach_provider(setup, field, value):
    store, b, settings = setup
    provider = Stub()
    request = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, provider).requests[0]
    with pytest.raises(ValueError):
        replace(request, **{field: value})
    assert not provider.calls


@pytest.mark.parametrize("box", [None, (0, 0, 0, .5), (0, 0, float("nan"), .5), (.9, .9, .5, .5)])
def test_invalid_position_geometry_cannot_silently_pass(setup, box):
    store, b, settings = setup
    provider = Stub()
    request = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, provider).requests[0]
    with pytest.raises(ValueError):
        replace(request, positions=(replace(request.positions[0], reference_box=box), request.positions[1]))
    assert not provider.calls


def test_indistinguishable_saved_locations_block_before_paid_work(setup):
    store, b, settings = setup
    provider = Stub()
    path = store.baselines.root/b.baseline_id/"baseline.json"
    data = json.loads(path.read_text())
    data["sides"][0]["regions"][1]["bbox"] = data["sides"][0]["regions"][0]["bbox"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="control is stale"):
        create(store, b, settings, provider)
    assert not provider.calls


def test_old_reference_mode_and_versions_cannot_reuse_old_results(setup):
    from display_compliance.inspection_service import digest, validated_cached
    store, b, settings = setup
    provider = Stub()
    plan = plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, provider)
    request = plan.requests[0]
    new_key = inspection_key(request, provider)
    old_config = {k: v for k, v in settings.configuration.items() if k not in ("reference_mode", "configuration_version")}
    old_config["prompt_version"] = "side-correspondence-v1"
    old_key = digest([request.production.fingerprint, request.baseline_fingerprint, request.baseline_revision,
                      request.side_id, provider.provider_id, provider.execution_kind, old_config,
                      "side-checker-v1", "oriented-rgb-jpeg90-v1", "side-correspondence-v1", "exceptions-v1"])
    assert old_key != new_key and PROMPT_VERSION != "side-correspondence-v1" and CHECKER_VERSION != "side-checker-v1"
    old_cached = dict(cache_key=old_key, status="match", response=asdict(ComparisonResponse("match", "complete", "established", ("p1", "p2"), (), ())), attempt_id="old", cost_provenance={})
    store.cache(old_key, old_cached)
    assert plan_batch(store, b.baseline_id, b.sides[0].side_id, [("new.png", photo("red"))], settings, provider).reuse_count == 0
    # Even an old envelope misplaced under the new key must not be trusted.
    store.cache(new_key, {**old_cached, "cache_key": new_key, "reference_mode": "reference_photo"})
    assert validated_cached(store, new_key, request.positions) is None
    batch = create_batch(store, plan, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    assert len(provider.calls) == 1 and not store.load(batch["batch_id"])["items"][0]["reused"]


@pytest.mark.parametrize("status,text", [("incomplete", ""), ("failed", ""), ("completed", ""), ("completed", "invalid-json")])
def test_sdk_incomplete_refused_invalid_results_record_usage_and_never_cache(setup, status, text):
    store, b, settings = setup
    calls = []
    def respond(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status=status, output_text=text, _request_id="refused-test",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10, input_tokens_details=SimpleNamespace(cached_tokens=0)))
    provider = OpenAIComparisonProvider(settings, client_factory=lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(create=respond), close=lambda: None))
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "error" and len(calls) == 1 and item["usage"]["input"] == 100
    assert item["estimated_cost_microusd"] == 120 and store.cached(item["cache_key"]) is None


@pytest.mark.parametrize("known_usage", [True, False])
@pytest.mark.parametrize("payload", ["match", "mismatch", "truncated"])
def test_output_limit_never_promotes_partial_evidence_or_retries(setup, known_usage, payload):
    store, b, settings = setup
    positions = approved_context(store.baselines, b.baseline_id, b.sides[0].side_id)[2]
    evidence = Stub().compare(SimpleNamespace(positions=positions))
    if payload == "mismatch":
        evidence = replace(evidence, observations=(replace(evidence.observations[0], identity="Unexpected product"), *evidence.observations[1:]))
    text = json.dumps(observation_wire(evidence))
    if payload == "truncated":
        text = text[:-20]
    calls, initializations = [], []
    def factory(**kwargs):
        initializations.append(kwargs)
        def respond(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(status="incomplete", output_text=text,
                incomplete_details=SimpleNamespace(reason="max_output_tokens"), _request_id="output-limit-test",
                usage=SimpleNamespace(input_tokens=100, output_tokens=4000,
                    input_tokens_details=SimpleNamespace(cached_tokens=0)) if known_usage else None)
        return SimpleNamespace(responses=SimpleNamespace(create=respond), close=lambda: None)
    provider = OpenAIComparisonProvider(settings, client_factory=factory)
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "error" and item["error_category"] == "incomplete_or_refused"
    assert item["response"] is None and item["checked_count"] is None
    assert item["provider_request_id"] == "output-limit-test"
    assert len(calls) == item["request_count"] == 1 and initializations[0]["max_retries"] == 0
    assert calls[0]["max_output_tokens"] == 4000 and store.cached(item["cache_key"]) is None
    if known_usage:
        assert item["usage"]["input"] == 100 and item["usage"]["output"] == 4000
        assert item["estimated_cost_microusd"] == item["accounted_microusd"] == 18075
        assert not item["usage_unknown"]
    else:
        assert all(value is None for value in item["usage"].values())
        assert item["estimated_cost_microusd"] is None and item["usage_unknown"]
        assert item["accounted_microusd"] == item["reservation_microusd"] == 318000


def test_stop_during_request_keeps_inflight_result_and_does_not_start_next(setup):
    store, b, settings = setup
    entered, release = threading.Event(), threading.Event()
    class Slow(Stub):
        def compare(self, request):
            entered.set()
            assert release.wait(5)
            return super().compare(request)
    provider = Slow()
    batch = create(store, b, settings, provider, [("one.png", photo("red")), ("two.png", photo("blue"))])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_batch, store, batch["batch_id"], settings, provider)
        assert entered.wait(5)
        stop_batch(store, batch["batch_id"])
        release.set()
        future.result(5)
    saved = store.load(batch["batch_id"])
    assert [i["status"] for i in saved["items"]] == ["match", "stopped"] and len(provider.calls) == 1


def test_same_side_batch_creation_is_serialized_across_concurrent_sessions(setup):
    store, b, settings = setup
    provider = Stub()
    plans = [
        plan_batch(store, b.baseline_id, b.sides[0].side_id, [(f"{color}.png", photo(color))], settings, provider)
        for color in ("red", "blue")
    ]
    gate = threading.Barrier(2)

    def start(plan):
        gate.wait(5)
        try:
            return create_batch(store, plan, settings, provider)
        except ValueError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(start, plans))
    created = [result for result in results if isinstance(result, dict)]
    blocked = [result for result in results if isinstance(result, ValueError)]
    assert len(created) == len(blocked) == 1
    assert "already active" in str(blocked[0])
    assert len(store.batches(b.baseline_id, b.sides[0].side_id)) == 1
    assert not provider.calls


def test_completed_and_interrupted_batches_allow_explicit_new_test(setup):
    store, b, settings = setup
    provider = Stub()
    first = create(store, b, settings, provider, [("first.png", photo("red"))])
    run_batch(store, first["batch_id"], settings, provider)
    assert store.load(first["batch_id"])["status"] == "completed"
    second = create(store, b, settings, provider, [("second.png", photo("blue"))])
    interrupted = store.load(second["batch_id"])
    interrupted["status"] = "worker_interrupted"
    interrupted["worker_state"] = "idle"
    store.write(interrupted)
    third = create(store, b, settings, provider, [("third.png", photo("green"))])
    assert len({first["batch_id"], second["batch_id"], third["batch_id"]}) == 3


def test_stopped_idle_batch_allows_new_test_but_retains_resume_record(setup):
    store, b, settings = setup
    provider = Stub()
    stopped = create(store, b, settings, provider)
    ledger = store.load(stopped["batch_id"])
    ledger["status"] = "stopped"
    ledger["worker_state"] = "idle"
    ledger["items"][0]["status"] = "stopped"
    store.write(ledger)
    new_batch = create(store, b, settings, provider, [("fresh.png", photo("blue"))])
    assert new_batch["batch_id"] != stopped["batch_id"]
    assert store.load(stopped["batch_id"])["items"][0]["status"] == "stopped"


def test_expired_unknown_claim_blocks_replacement_and_preserves_reservation(setup):
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider)
    ledger = store.load(batch["batch_id"])
    ledger["status"] = "running"
    ledger["worker_state"] = "active"
    ledger["worker_deadline"] = (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
    ledger["items"][0].update(status="processing", reservation_microusd=318000,
                              accounted_microusd=318000, usage_unknown=True)
    store.write(ledger)
    with pytest.raises(ValueError, match="already active"):
        create(store, b, settings, provider, [("explicit-new.png", photo("blue"))])
    preserved = store.load(batch["batch_id"])
    assert preserved["items"][0]["status"] == "processing"
    assert preserved["items"][0]["reservation_microusd"] == 318000
    assert preserved["items"][0]["accounted_microusd"] == 318000
    assert preserved["items"][0]["usage_unknown"] is True
    assert not provider.calls


def test_active_batch_disables_check_images_with_explanation(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, inspection_page

    store, b, settings = setup
    provider = Stub()
    create(store, b, settings, provider)
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store.baselines)
    monkeypatch.setattr(inspection_page.InspectionSettings, "from_server", lambda secrets: settings)
    monkeypatch.setattr(inspection_page, "OpenAIComparisonProvider", lambda settings: provider)
    def fake_uploader(label, *args, **kwargs):
        if label == "Production photos":
            return [SimpleNamespace(name="new.png", getvalue=lambda: photo("blue"))]
        return None
    monkeypatch.setattr(inspection_page.st, "file_uploader", fake_uploader)
    monkeypatch.setattr(
        inspection_page,
        "plan_batch",
        lambda *args, **kwargs: SimpleNamespace(projected_microusd=0, reuse_count=0),
    )
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    app.selectbox(key=f"inspection_side_{b.baseline_id}").select(b.sides[0].side_id).run()
    assert not app.exception
    assert app.button(key=f"inspection_check_{b.baseline_id}_{b.revision}_{b.sides[0].side_id}").disabled
    assert any("active" in element.value.lower() for element in app.info)


def test_ui_open_rerun_results_downloads_do_not_execute(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, inspection_provider
    store, b, settings = setup
    provider = Stub()
    batch = create(store, b, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store.baselines)
    monkeypatch.setattr(inspection_provider.InspectionSettings, "from_server", lambda secrets: settings)
    monkeypatch.setattr(inspection_provider.OpenAIComparisonProvider, "compare", lambda *a: pytest.fail("Rerun invoked provider"))
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    app.selectbox(key=f"inspection_side_{b.baseline_id}").select(b.sides[0].side_id).run()
    assert not app.exception
    assert any("All 1 images match" in element.value for element in app.markdown)
    app.run()
    assert not app.exception and len(provider.calls) == 1
    assert len(app.get("download_button")) >= 2
