"""Software boundary tests only. Synthetic images and API stubs prove no localization quality."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from display_compliance.automatic_mapping import (
    AutomaticMappingResponse, ImageTransform, PlacementProposal, MAX_RESPONSE_BYTES,
    accept_mapping_draft, generate_placement_map, prepare_mapping_request,
)
from display_compliance.baseline import ReferenceUpload, prepare_baseline
from display_compliance.lifecycle import confirm_coverage, save_product_review
from display_compliance.storage import LocalBaselineStorage, StaleBaselineRevisionError
from display_compliance.vision_provider import (
    MappingSettings, MappingProviderFailure, MappingProviderUnavailable, OpenAIAutomaticMappingProvider,
)
from display_compliance.visual_editor import save_visual_corrections

FIXTURE = Path(__file__).parent / "fixtures/display_compliance/automatic_mapping_stub.json"


@pytest.fixture
def setup(tmp_path):
    image = BytesIO()
    Image.new("RGB", (300, 400), "white").save(image, format="PNG")
    prepared = prepare_baseline(name="Software test only", category="batteries", uploads=[ReferenceUpload("Front", "synthetic-test.png", image.getvalue())])
    store = LocalBaselineStorage(tmp_path)
    store.save_prepared_baseline(prepared.baseline, prepared.reference_images)
    return store, prepared.baseline


class StubClient:
    def __init__(self, side_id, *, status="completed", payload=None):
        self.calls = []
        self.init_args = None
        self.closed = False
        self.data = json.loads(FIXTURE.read_text())
        self.data["side_id"] = side_id
        self.status = status
        self.payload = payload
        self.responses = SimpleNamespace(create=self.create)

    def factory(self, **kwargs):
        self.init_args = kwargs
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(status=self.status, output_text=self.payload if self.payload is not None else json.dumps(self.data),
                               usage=SimpleNamespace(input_tokens=400, output_tokens=200,
                                   input_tokens_details=SimpleNamespace(cached_tokens=120), output_tokens_details=SimpleNamespace(reasoning_tokens=25)))

    def close(self):
        self.closed = True


def configured_stub(baseline, **kwargs):
    client = StubClient(baseline.sides[0].side_id, **kwargs)
    provider = OpenAIAutomaticMappingProvider(MappingSettings(enabled=True, api_key="stub-not-a-key", max_side=256), client_factory=client.factory)
    return client, provider


def request_and_response(store, b):
    request = prepare_mapping_request(store, b, b.sides[0], 256)
    data = json.loads(FIXTURE.read_text())
    data["side_id"] = request.side_id
    return request, AutomaticMappingResponse.from_json(json.dumps(data))


def test_resizing_crop_and_editor_transform():
    # This is geometry arithmetic, not a real-photo detection result.
    transform = ImageTransform(3024, 4032, 756, 1008, (0, 0, 3024, 4032))
    assert transform.to_original((10, 20, 100, 50)) == (40, 80, 400, 200)
    crop = ImageTransform(3024, 4032, 500, 400, (100, 200, 1000, 800))
    assert crop.to_original((25, 50, 100, 100)) == (150, 300, 200, 200)
    with pytest.raises(ValueError):
        crop.to_original((0, 0, float("nan"), 10))


def test_generate_accept_reuse_and_diagnostics(setup):
    store, b = setup
    client, provider = configured_stub(b)
    draft = generate_placement_map(store, b, b.sides[0].side_id, provider)
    assert store.load_baseline(b.baseline_id) == b  # Generation is reviewable and non-destructive.
    assert draft.status == "incomplete" and len(draft.regions) == 2
    assert draft.regions[0].bbox == (25, 31, 63, 78)
    assert all(not p.confirmed and p.source == "mock" for p in draft.products)
    assert draft.products[1].unresolved
    assert draft.provenance["execution_kind"] == "mock"
    assert client.init_args["max_retries"] == 0 and client.init_args["timeout"] == 90
    call, = client.calls
    assert call["store"] is False and call["max_output_tokens"] == 12000
    assert call["model"] == provider.model and call["text"]["format"]["strict"]
    assert len(call["input"][0]["content"]) == 2 and client.closed
    b = accept_mapping_draft(store, b, draft)
    assert not b.sides[0].coverage_confirmed
    assert store.load_baseline(b.baseline_id) == b
    reused = generate_placement_map(store, b, b.sides[0].side_id, provider)
    assert reused.reused and reused.regions == b.sides[0].regions and len(client.calls) == 1
    records = store.load_attempts(b.baseline_id)
    executed = next(r for r in records if r["executed"])
    assert executed["usage"] == dict(input=400, output=200, cached_input=120, reasoning=25)
    assert executed["raw_count"] == 2 and executed["unresolved_count"] == 1
    assert executed["submitted_dimensions"] == [192, 256]
    assert executed["execution_kind"] == "mock" and executed["estimated_api_cost"] == 0
    reuse = next(r for r in records if r["reused"])
    assert reuse["request_count"] == 0 and all(v is None for v in reuse["usage"].values())
    json.dumps(records, allow_nan=False)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(side_id="wrong"),
    lambda d: d.update(coordinate_space="normalized"),
    lambda d: d.update(width=300),
    lambda d: d.update(height=True),
    lambda d: d.update(coverage=""),
    lambda d: d.update(proposals=[]),
    lambda d: d["proposals"][0].update(bbox=[-1, 0, 2, 2]),
    lambda d: d["proposals"][0].update(bbox=[0, 0, 0, 2]),
    lambda d: d["proposals"][0].update(bbox=[190, 0, 20, 20]),
    lambda d: d["proposals"][0].update(bbox=[0, 0, float("inf"), 2]),
    lambda d: d["proposals"][1].update(proposal_id="stub-lane-1"),
    lambda d: d["proposals"][0].pop("unresolved"),
    lambda d: d["proposals"][0].update(unresolved="false"),
    lambda d: d["proposals"][0].update(name=None, unresolved=False),
    lambda d: d.update(warnings=[123]),
    lambda d: d.update(proposals=d["proposals"]*161),
    lambda d: d.pop("coverage"),
])
def test_malformed_results_fail_without_overwriting(setup, mutation):
    store, b = setup
    client, provider = configured_stub(b)
    mutation(client.data)
    with pytest.raises(ValueError):
        generate_placement_map(store, b, b.sides[0].side_id, provider)
    assert store.load_baseline(b.baseline_id) == b
    record, = store.load_attempts(b.baseline_id)
    assert not record["success"] and record["error_category"] == "validation"
    assert "stub-not-a-key" not in json.dumps(record)


def test_response_size_and_bad_envelopes():
    for text in ("{}", "null", "[]", "no json", " "*(MAX_RESPONSE_BYTES+1)):
        with pytest.raises(ValueError):
            AutomaticMappingResponse.from_json(text)


def test_duplicate_and_overlapping_geometry_flagged(setup):
    store, b = setup
    request, response = request_and_response(store, b)
    first = response.proposals[0]
    duplicate = replace(first, proposal_id="other-id")
    accepted, warnings, duplicates = replace(response, proposals=(first, duplicate)).validate(request)
    assert len(accepted) == 1 and duplicates == 1 and any("duplicate" in w for w in warnings)
    overlap = replace(first, proposal_id="overlap", bbox=(30, 20, 40, 50))
    accepted, warnings, duplicates = replace(response, proposals=(first, overlap)).validate(request)
    assert len(accepted) == 2 and duplicates == 0 and any("Overlapping" in w for w in warnings)


@pytest.mark.parametrize("status,payload", [("incomplete", None), ("failed", None), ("completed", ""), ("completed", "not json")])
def test_refused_incomplete_and_malformed_provider(setup, status, payload):
    store, b = setup
    client, provider = configured_stub(b, status=status, payload=payload)
    with pytest.raises((ValueError, MappingProviderFailure)):
        generate_placement_map(store, b, b.sides[0].side_id, provider)
    record, = store.load_attempts(b.baseline_id)
    assert record["usage"]["input"] == 400 and not record["success"]
    assert store.load_baseline(b.baseline_id) == b


def test_server_config_separate_and_fail_closed(setup):
    store, b = setup
    settings = MappingSettings.from_server(environ={"OPENAI_API_KEY": "unrelated-shelf-audit"})
    assert not settings.enabled and settings.api_key == ""
    assert "unrelated-shelf-audit" not in repr(settings)
    for settings in (MappingSettings(), MappingSettings(enabled=True)):
        provider = OpenAIAutomaticMappingProvider(settings, client_factory=lambda **kw: pytest.fail("Network client created"))
        with pytest.raises(ValueError, match="unavailable"):
            generate_placement_map(store, b, b.sides[0].side_id, provider)
    assert all(r["request_count"] == 0 and not r["executed"] for r in store.load_attempts(b.baseline_id))
    with pytest.raises(MappingProviderUnavailable):
        MappingSettings.from_server(environ={"DISPLAY_COMPLIANCE_TIMEOUT_SECONDS": "999"})
    configured = MappingSettings.from_server(environ={"DISPLAY_COMPLIANCE_ENABLED": "true", "DISPLAY_COMPLIANCE_OPENAI_API_KEY": "stub-not-a-key"})
    assert configured.unavailable_reason is None
    assert "stub-not-a-key" not in repr(configured)


def test_api_failure_sanitized_and_unknown_cost(setup):
    store, b = setup
    client, provider = configured_stub(b)
    # Exercise the real adapter's cost provenance without any actual network.
    provider.execution_kind = "paid_provider"
    def failure(**kwargs):
        raise RuntimeError("sensitive body and stub-not-a-key")
    client.responses.create = failure
    with pytest.raises(MappingProviderFailure, match="No map was replaced") as error:
        generate_placement_map(store, b, b.sides[0].side_id, provider)
    assert "sensitive" not in str(error.value) and len(client.calls) == 0
    record, = store.load_attempts(b.baseline_id)
    assert record["estimated_api_cost"] is None and record["pricing_version"] is None
    assert all(v is None for v in record["usage"].values())
    assert "sensitive" not in json.dumps(record)


def test_cost_estimation_uses_reported_usage_and_pinned_pricing_only():
    provider = OpenAIAutomaticMappingProvider(MappingSettings())
    estimate = provider.estimate_cost(dict(input=400, cached_input=120, output=200, reasoning=25))
    assert estimate["estimated_api_cost"] == pytest.approx(.00746)
    assert estimate["pricing_version"] == "openai-gpt-5.5-standard-2026-12-08"
    assert provider.estimate_cost(dict(input=400, output=200)) == {}
    assert provider.estimate_cost(dict(input=1, cached_input=2, output=1)) == {}
    provider.model = "unpriced-model"
    assert provider.estimate_cost(dict(input=400, cached_input=120, output=200)) == {}


def test_visual_corrections_keep_ids_and_invalidate_coverage(setup):
    store, b = setup
    client, provider = configured_stub(b)
    draft = generate_placement_map(store, b, b.sides[0].side_id, provider)
    b = accept_mapping_draft(store, b, draft)
    sid = b.sides[0].side_id
    for region in b.sides[0].regions:
        b = save_product_review(store, b, sid, region.region_id, "Actual product", {"type": "AA"}, False)
        b = save_product_review(store, b, sid, region.region_id, "Actual product", {"type": "AA"}, True)
    with pytest.raises(ValueError, match="coverage"):
        store.approve(b.baseline_id, expected_revision=b.revision)
    b = confirm_coverage(store, b, sid)
    assert b.sides[0].coverage_confirmed
    r0, r1 = b.sides[0].regions
    payload = dict(coordinate_space="display_pixels_xywh", revision=b.revision, side_id=sid,
                   width=150, height=200, boxes=[dict(id=r0.region_id, bbox=[10, 10, 30, 40])])
    edited = save_visual_corrections(store, b, sid, payload)
    r, = edited.sides[0].regions
    assert r.region_id == r0.region_id and r.expected_product_id == r0.expected_product_id
    assert r.bbox == (20, 20, 60, 80)
    assert not edited.products[0].confirmed and not edited.sides[0].coverage_confirmed
    assert "reuse_key" not in edited.sides[0].mapping_provenance
    assert len(edited.products) == 1 and store.load_baseline(b.baseline_id) == edited
    with pytest.raises(ValueError):
        store.approve(b.baseline_id, expected_revision=edited.revision)
    with pytest.raises(StaleBaselineRevisionError):
        save_visual_corrections(store, b, sid, payload)
    payload.update(revision=edited.revision, boxes=[dict(id=r.region_id, bbox=[10, 10, 30, 40]), dict(id="new:browser-id", bbox=[80, 90, 10, 10])])
    added = save_visual_corrections(store, edited, sid, payload)
    assert added.sides[0].regions[0] == r and len(added.sides[0].regions) == 2
    assert added.sides[0].regions[1].region_id != "new:browser-id"


def test_failed_regeneration_preserves_review_and_stale_acceptance(setup):
    store, b = setup
    client, provider = configured_stub(b)
    draft = generate_placement_map(store, b, b.sides[0].side_id, provider)
    b = accept_mapping_draft(store, b, draft)
    before = b
    client.payload = "not json"
    with pytest.raises(ValueError):
        generate_placement_map(store, b, b.sides[0].side_id, provider, regenerate=True)
    assert store.load_baseline(b.baseline_id) == before
    with pytest.raises(StaleBaselineRevisionError):
        accept_mapping_draft(store, b, draft)
    provider.configuration["prompt_version"] = "changed"
    with pytest.raises(ValueError, match="Explicitly"):
        generate_placement_map(store, b, b.sides[0].side_id, provider)


def test_explicit_regeneration_has_fresh_provenance_and_reuses_after_accept(setup):
    store, b = setup
    client, provider = configured_stub(b)
    first = generate_placement_map(store, b, b.sides[0].side_id, provider)
    b = accept_mapping_draft(store, b, first)
    second = generate_placement_map(store, b, b.sides[0].side_id, provider, regenerate=True)
    assert first.provenance["attempt_id"] != second.provenance["attempt_id"]
    assert first.regions[0].region_id != second.regions[0].region_id
    b = accept_mapping_draft(store, b, second)
    assert b.sides[0].mapping_status == "incomplete"
    assert b.sides[0].mapping_provenance["reuse_key"] == second.provenance["reuse_key"]
    assert generate_placement_map(store, b, b.sides[0].side_id, provider).reused
    assert len(client.calls) == 2


def test_legacy_side_coverage_defaults_not_assumed(setup):
    from dataclasses import asdict
    from display_compliance.storage import baseline_from_dict
    store, b = setup
    payload = asdict(b)
    for s in payload["sides"]:
        for field in ("coverage_confirmed", "mapping_status", "mapping_warnings", "mapping_provenance"):
            s.pop(field)
    assert not baseline_from_dict(payload).sides[0].coverage_confirmed


def test_automatic_first_page_and_rerun_do_not_repeat_calls(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, vision_provider
    store, b = setup
    client, provider = configured_stub(b)
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    monkeypatch.setattr(vision_provider.MappingSettings, "from_server", lambda secrets: provider.settings)
    monkeypatch.setattr(vision_provider, "OpenAIAutomaticMappingProvider", lambda settings: provider)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    assert not app.exception and not client.calls
    context = f"{b.baseline_id}_{b.sides[0].side_id}_{b.revision}"
    app.checkbox(key=f"auto_enabled_{context}").check().run()
    app.button(key=f"generate_map_{context}").click().run()
    assert not app.exception and len(client.calls) == 1
    assert store.load_baseline(b.baseline_id) == b
    assert any("MOCK/API-STUB" in w.value for w in app.warning)
    app.button(key=f"generate_map_{context}").click().run()
    assert len(client.calls) == 1
    app.button(key=f"accept_map_{context}").click().run()
    assert not app.exception
    saved = store.load_baseline(b.baseline_id)
    assert saved.sides[0].regions and not saved.sides[0].coverage_confirmed
    app.run()
    assert not app.exception and len(client.calls) == 1
    context = f"{saved.baseline_id}_{saved.sides[0].side_id}_{saved.revision}"
    app.checkbox(key=f"open_visual_{context}").check().run()
    assert not app.exception and len(client.calls) == 1


def test_missing_configuration_disables_generation_but_not_editor(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, vision_provider
    store, b = setup
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    monkeypatch.setattr(vision_provider.MappingSettings, "from_server", lambda secrets: MappingSettings())
    monkeypatch.setattr(vision_provider.OpenAIAutomaticMappingProvider, "propose", lambda *a: pytest.fail("Unexpected provider execution"))
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    context = f"{b.baseline_id}_{b.sides[0].side_id}_{b.revision}"
    assert app.button(key=f"generate_map_{context}").disabled
    assert not app.checkbox(key=f"open_visual_{context}").disabled
    assert any("Automatic mapping unavailable" in item.value for item in app.info)
    assert not app.exception and not store.load_attempts(b.baseline_id)
