"""Synthetic localization evidence checks; these do not measure photo detection."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from display_control_helpers import localized_evidence, observation_wire
from display_compliance.inspection_models import ExpectedPosition, PositionObservation, ObservedComparison, ComparisonRequest
from display_compliance.inspection_evidence import compare_observations
from display_compliance.inspection_provider import InspectionSettings, InspectionUnavailable, MODEL, PRICING_VERSION, OpenAIComparisonProvider, comparison_prompt
from display_compliance.inspection_service import prepare_inspection_image, create_batch, plan_batch, run_batch, validated_cached, export_diagnostics
from test_display_compliance_inspection import setup, Stub, photo


@pytest.fixture
def positions():
    # Stable numbers deliberately differ from physical order. Variable row lengths.
    return tuple(ExpectedPosition(f"id-{n}", n, f"Service {n}", {}, (.1,.1,.2,.2), group, lane)
                 for n, group, lane in ((8,1,1), (2,1,2), (7,2,1), (3,2,2), (9,2,3), (5,3,1)))


def evidence(positions):
    return localized_evidence(positions, ObservedComparison("established", tuple(
        PositionObservation(p.number, p.name, {}, "observed") for p in positions)))


def changed(sample, index, **kwargs):
    observations = list(sample.observations)
    observations[index] = replace(observations[index], **kwargs)
    return replace(sample, observations=tuple(observations))


def test_provider_claim_without_production_localization_never_passes(positions):
    sample = replace(evidence(positions), localization={})
    result = compare_observations(positions, sample)
    assert result.outcome == "needs_review" and not result.checked
    assert result.provider_correspondence == "established"
    assert result.backend_validation["backend_correspondence"] == "uncertain"
    assert "missing_or_malformed_localization" in result.backend_validation["localization"]["reasons"]


@pytest.mark.parametrize("surface", ["header", "signage", "background", "side_stack"])
def test_extra_background_or_signage_first_row_cannot_establish_correspondence(positions, surface):
    sample = changed(evidence(positions), 0, identity="Unrelated background merchandise", surface=surface,
                     box=(.1,0,.2,.03))
    result = compare_observations(positions, sample)
    assert result.outcome == "needs_review" and not result.checked
    reasons = result.backend_validation["localization"]
    assert 8 in reasons["affected_positions"]
    assert "slot_outside_product_area" in reasons["reasons"]


def shifted_background_scene():
    """Four generic physical rows: falsely count a sign row, lose the real last row.

    All reported regions are deliberately labelled front_slot/located and are
    INSIDE the enlarged boundary. Coverage claims also assert success. No correct
    surface classification or explicit missing-slot flag is provided to help the
    validator. Identities describe the shifted physical observations, not repairs.
    """
    rows, lanes = 4, 3
    positions = tuple(ExpectedPosition(f"slot-{r}-{c}", r*lanes+c+1,
                                      f"Service {r*lanes+c+1}", {}, (.1,.1,.2,.2), r+1,c+1)
                      for r in range(rows) for c in range(lanes))
    observations = []
    for p in positions:
        y, height = (.07,.08) if p.group == 1 else (.25+(p.group-2)*.17,.12)
        identity = "Background panel" if p.group == 1 else positions[p.number-lanes-1].name
        observations.append(PositionObservation(p.number,identity,{},"observed","located",
                                               (.15+(p.lane-1)*.25,y,.18,height),"front_slot",()))
    def edge(group):
        return dict(state="located",numbers=[p.number for p in positions if p.group == group])
    spans = []
    for group in range(1,rows+1):
        top,height = (.07,.08) if group==1 else (.25+(group-2)*.17,.12)
        spans.append(dict(group=group,top_left=[.15,top],top_right=[.83,top],
            bottom_left=[.15,top+height],bottom_right=[.83,top+height],visibility="located",reasons=[]))
    sample = ObservedComparison("established",tuple(observations),row_spans=tuple(spans),localization=dict(
        coordinate_space="normalized_production_xywh_top_left",
        boundary=[[.08,.04],[.92,.04],[.92,.96],[.08,.96]],scope="front_facing",
        first_row=edge(1),last_row=edge(rows),reasons=[]))
    return positions,sample


def test_mislabelled_background_expanded_boundary_and_shifted_rows_lose_bottom():
    positions,sample = shifted_background_scene()
    result = compare_observations(positions,sample)
    decision = result.backend_validation["localization"]
    assert sample.correspondence == result.provider_correspondence == "established"
    assert all(o.surface == "front_slot" and o.location_state == "located" for o in sample.observations)
    # Isolate the actual structural failure: every supplied box is contained and
    # rows/lanes are ordered, but no assigned last-row box reaches the area bottom.
    assert "last_row_edge_not_supported" in decision["reasons"]
    assert "last_row_span_edge_not_supported" in decision["reasons"]
    assert decision["affected_positions"] == sample.localization["last_row"]["numbers"]
    assert not decision["established"] and result.correspondence == "uncertain"
    assert result.outcome == "needs_review" and not result.checked


def test_self_consistent_wrong_area_can_pass_structural_checks():
    positions,sample = shifted_background_scene()
    # Now the provider also wrongly excludes the real bottom product row from
    # its claimed area. Signage plus shifted rows fit that false scope perfectly.
    sample = replace(sample,localization={**sample.localization,
                     "boundary":[[.08,.04],[.92,.04],[.92,.73],[.08,.73]]})
    result = compare_observations(positions,sample)
    assert result.backend_validation["localization"]["established"]
    assert result.backend_validation["localization"]["reasons"] == []
    assert result.correspondence == "established"
    assert result.outcome == "mismatch"  # Readable identities still conflict.
    # If another wrong area supplies the same identities (e.g. a duplicate
    # fixture), these checks can even yield match. Synthetic evidence cannot
    # prove that the model selected the intended fixture or truthful geometry.
    same_identities = tuple(replace(o,identity=p.name) for p,o in zip(positions,sample.observations))
    assert compare_observations(positions,replace(sample,observations=same_identities)).outcome == "match"


def test_extra_observation_is_not_truncated_into_saved_structure(positions):
    sample = evidence(positions)
    with pytest.raises(ValueError, match="exactly one"):
        compare_observations(positions, replace(sample, observations=sample.observations+(replace(sample.observations[0], number=99),)))


def test_shifted_rows_and_missing_bottom_coverage_cannot_pass(positions):
    sample = evidence(positions)
    # Assign later-row regions to first-row addresses without repairing numbering.
    shifted = changed(sample, 0, box=sample.observations[2].box)
    result = compare_observations(positions, shifted)
    assert result.outcome == "needs_review"
    assert "first_row_edge_not_supported" in result.backend_validation["localization"]["reasons"]
    missing = changed(sample, -1, box=None, location_state="unlocatable", location_reasons=("cropped",))
    result = compare_observations(positions, missing)
    assert result.outcome == "needs_review"
    assert "last_row_edge_not_supported" in result.backend_validation["localization"]["reasons"]
    assert result.observations[-1].number == 5 and result.observations[-1].box is None


def test_last_row_claim_needs_geometry_near_product_area_bottom(positions):
    sample = evidence(positions)
    bottom = sample.observations[-1]
    x,y,w,h = bottom.box
    sample = changed(sample, -1, box=(x,y-.2,w,h))
    result = compare_observations(positions, sample)
    assert result.outcome == "needs_review"
    assert "last_row_edge_not_supported" in result.backend_validation["localization"]["reasons"]


def test_valid_perspective_variable_rows_and_stable_numbers(positions):
    sample = evidence(positions)
    # Independent analytic perspective transform for the synthetic production plane.
    def production(u,v):
        denominator = 1-.08*u+.06*v
        return ((.12+.72*u-.08*v)/denominator, (.08+.10*u+.74*v)/denominator)
    boundary = [list(production(u,v)) for u,v in ((0,0),(1,0),(1,1),(0,1))]
    observations = []
    for o in sample.observations:
        x,y,w,h = o.box
        corners = []
        for px,py in ((x,y),(x+w,y),(x+w,y+h),(x,y+h)):
            px,py = (px-.05)/.9, (py-.05)/.9
            corners.append(production(px,py))
        left,top = min(p[0] for p in corners), min(p[1] for p in corners)
        observations.append(replace(o, box=(left,top,max(p[0] for p in corners)-left,max(p[1] for p in corners)-top)))
    spans = []
    for span in sample.row_spans:
        spans.append({**span, **{key:list(production((span[key][0]-.05)/.9,(span[key][1]-.05)/.9))
                                 for key in ("top_left","top_right","bottom_left","bottom_right")}})
    sample = replace(sample, observations=tuple(observations), row_spans=tuple(spans), localization={**sample.localization,"boundary":boundary})
    result = compare_observations(positions, sample)
    assert result.outcome == "match"
    assert result.observations == sample.observations
    assert result.checked == tuple(p.position_id for p in positions)


@pytest.mark.parametrize("box", [(0,0,0,.1), (-.1,.1,.2,.2), (.9,.9,.2,.2), (True,.1,.1,.1), [0,.1,.2], "bad"])
def test_malformed_or_out_of_bounds_boxes_never_pass(positions, box):
    result = compare_observations(positions, changed(evidence(positions),0,box=box))
    assert result.outcome == "needs_review"


def test_nonfinite_geometry_is_rejected(positions):
    for value in (float("nan"),float("inf")):
        with pytest.raises(ValueError):
            compare_observations(positions, changed(evidence(positions),0,box=(value,.1,.1,.1)))


def test_duplicate_boxes_rejected_but_legitimate_overlap_permitted(positions):
    sample = evidence(positions)
    assert compare_observations(positions, changed(sample,1,box=sample.observations[0].box)).outcome == "needs_review"
    first = sample.observations[0]
    x,y,w,h = first.box
    overlapping = changed(sample,0,box=(x,y,w+.1,h))
    assert compare_observations(positions, overlapping).outcome == "match"


def test_reversed_lanes_or_rows_never_reordered_to_pass(positions):
    sample = evidence(positions)
    swapped = changed(changed(sample,0,box=sample.observations[1].box),1,box=sample.observations[0].box)
    result = compare_observations(positions, swapped)
    assert "lane_order_conflict" in result.backend_validation["localization"]["reasons"]
    assert result.outcome == "needs_review" and result.observations == swapped.observations
    observations = tuple(replace(o,box=(o.box[0],1-o.box[1]-o.box[3],o.box[2],o.box[3])) for o in sample.observations)
    result = compare_observations(positions, replace(sample,observations=observations))
    assert "row_order_conflict" in result.backend_validation["localization"]["reasons"]


def test_empty_obscured_and_unexpected_products_keep_physical_addresses(positions):
    sample = evidence(positions)
    sample = changed(sample,0,identity=None,variants={},state="empty")
    sample = changed(sample,1,identity=None,state="unable_to_verify")
    sample = changed(sample,2,identity="Unexpected chocolate")
    result = compare_observations(positions,sample)
    assert result.correspondence == "established"  # Readability is a separate decision.
    assert result.outcome == "mismatch"
    assert {e.position_id:e.kind for e in result.exceptions} == {"id-8":"empty","id-2":"unable_to_verify","id-7":"wrong_product"}
    assert [o.number for o in result.observations] == [8,2,7,3,9,5]


@pytest.mark.parametrize("mutation", ["slot_uncertain","scope_uncertain","edge_uncertain","wrong_edge_numbers","missing_boundary"])
def test_uncertain_localization_never_passes(positions,mutation):
    sample = evidence(positions)
    if mutation == "slot_uncertain":
        sample = changed(sample,2,location_state="uncertain",location_reasons=("ambiguous_slot",))
    else:
        loc = dict(sample.localization)
        if mutation == "scope_uncertain": loc["scope"] = "uncertain"
        elif mutation == "edge_uncertain": loc["last_row"] = dict(state="uncertain",numbers=[5])
        elif mutation == "wrong_edge_numbers": loc["first_row"] = dict(state="located",numbers=[2,8])
        else: loc["boundary"] = None
        sample = replace(sample,localization=loc)
    assert compare_observations(positions,sample).outcome == "needs_review"


def test_wire_roundtrip_neutral_prompt_and_capacity_before_client(positions):
    sample = evidence(positions)
    parsed = ObservedComparison.from_json(json.dumps(observation_wire(sample)))
    assert compare_observations(positions,parsed).outcome == "match"
    settings = InspectionSettings(enabled=True,api_key="stub",model=MODEL,pricing_version=PRICING_VERSION,output_cap=1000)
    # Six slots with one required key exceed the unchanged 1000-token test setting.
    positions = tuple(replace(p,variants={"attribute":"EXPECTED_SECRET_VALUE"}) for p in positions)
    request = ComparisonRequest("b",1,"f"*64,"s",positions,(100,100),prepare_inspection_image(photo(),1536),settings.configuration,control_fingerprint="c"*64)
    prompt = comparison_prompt(request)
    assert "EXPECTED_SECRET_VALUE" not in prompt and all(p.name not in prompt for p in positions)
    assert "24" not in prompt and "6×4" not in prompt
    factories = []
    provider = OpenAIComparisonProvider(settings,client_factory=lambda **kwargs: factories.append(kwargs))
    with pytest.raises(InspectionUnavailable,match="output capacity"):
        provider.compare(request.neutral())
    assert not factories


def test_old_cache_and_historical_result_without_geometry(setup):
    store,baseline,settings = setup
    provider = Stub()
    plan = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,[("test.png",photo())],settings,provider)
    batch = create_batch(store,plan,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    saved = store.load(batch["batch_id"])
    key = plan.uploads[0]["cache_key"]
    cached = store.cached(key)
    assert validated_cached(store,key,plan.positions)
    historical = json.loads(json.dumps(cached))
    historical["schema_version"] = "position-observations-v2"
    store.cache(key,historical)
    assert validated_cached(store,key,plan.positions) is None
    # Even moving incompatible evidence under a current envelope cannot reuse it.
    cached["response"].pop("localization")
    for o in cached["response"]["observations"]:
        for field in ("box","location_state","location_reasons","surface"): o.pop(field)
    store.cache(key,cached)
    assert validated_cached(store,key,plan.positions) is None
    saved["items"][0]["response"] = cached["response"]
    before = json.dumps(saved,sort_keys=True)
    exported,csv = export_diagnostics(saved)
    assert "match" in exported and "observations" in csv
    assert json.dumps(saved,sort_keys=True) == before


@pytest.mark.parametrize("corruption", ["slot_geometry", "missing_localization", "invalid_boundary"])
def test_current_cache_revalidates_localization_instead_of_trusting_saved_match(setup,monkeypatch,corruption):
    from display_compliance import inspection_evidence
    store,baseline,settings = setup
    provider = Stub()
    plan = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,[("cache.png",photo())],settings,provider)
    batch = create_batch(store,plan,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    key = plan.uploads[0]["cache_key"]
    original = store.cached(key)
    validations = []
    validator = inspection_evidence.validate_localization
    def validate(positions,evidence,layout):
        decision = validator(positions,evidence,layout)
        validations.append((evidence,decision))
        return decision
    monkeypatch.setattr(inspection_evidence,"validate_localization",validate)
    assert validated_cached(store,key,plan.positions) == original
    assert len(validations) == 1 and validations[0][1]["established"]
    assert validations[0][0].localization == original["response"]["localization"]
    assert validations[0][0].observations[0].box == original["response"]["observations"][0]["box"]
    corrupted = json.loads(json.dumps(original))
    if corruption == "slot_geometry":
        corrupted["response"]["observations"][0]["box"] = corrupted["response"]["observations"][1]["box"]
    elif corruption == "missing_localization":
        corrupted["response"].pop("localization")
    else:
        corrupted["response"]["localization"]["boundary"] = [[.1,.1],[.9,.9],[.9,.1],[.1,.9]]
    # The envelope, saved match, complete coverage, and backend success claims
    # are deliberately unchanged. Only the underlying localization is corrupted.
    assert {k:v for k,v in corrupted.items() if k != "response"} == {k:v for k,v in original.items() if k != "response"}
    assert corrupted["status"] == corrupted["response"]["outcome"] == "match"
    assert corrupted["response"]["backend_validation"] == original["response"]["backend_validation"]
    store.cache(key,corrupted)
    assert validated_cached(store,key,plan.positions) is None
    if corruption != "missing_localization":
        assert len(validations) == 2 and not validations[-1][1]["established"]
        reason = "reused_slot_region" if corruption == "slot_geometry" else "degenerate_or_unordered_product_boundary"
        assert reason in validations[-1][1]["reasons"]
    else:
        assert len(validations) == 1  # Missing required evidence rejects before scoring.
        historical = store.load(batch["batch_id"])
        historical["items"][0]["response"] = corrupted["response"]
        before = json.dumps(historical,sort_keys=True)
        exported,csv = export_diagnostics(historical)
        assert "match" in exported and "observations" in csv
        assert json.dumps(historical,sort_keys=True) == before
    # Revalidation only reads; it neither repairs cache evidence nor calls AI.
    assert store.cached(key) == corrupted and len(provider.calls) == 1


def test_historical_result_ui_is_readable_without_geometry(setup,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, inspection_page
    store,baseline,settings = setup
    provider = Stub()
    batch = create_batch(store,plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,[("old.png",photo())],settings,provider),settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    historical = store.load(batch["batch_id"])
    historical["configuration"]["schema_version"] = "position-observations-v2"
    response = historical["items"][0]["response"]
    response.pop("localization")
    response.pop("backend_validation")
    for observation in response["observations"]:
        for field in ("box","location_state","location_reasons","surface"):
            observation.pop(field)
    store.write(historical)
    original = (store.directory(batch["batch_id"])/"batch.json").read_bytes()
    monkeypatch.setattr(page,"LocalBaselineStorage",lambda:store.baselines)
    monkeypatch.setattr(inspection_page.InspectionSettings,"from_server",lambda secrets:settings)
    def forbidden(*args,**kwargs):
        pytest.fail("Historical result read started polling or a worker")
    monkeypatch.setattr(inspection_page,"_start",forbidden)
    monkeypatch.setattr(inspection_page,"_poll_batch",forbidden)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()",default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(baseline.baseline_id).run()
    app.selectbox(key=f"inspection_side_{baseline.baseline_id}").select(baseline.sides[0].side_id).run()
    assert not app.exception and len(app.get("download_button")) >= 2
    assert (store.directory(batch["batch_id"])/"batch.json").read_bytes() == original


def test_invalid_localization_wire_retains_evidence_accounting_and_never_retries(setup):
    store,baseline,settings = setup
    calls = []
    def factory(**kwargs):
        assert kwargs["max_retries"] == 0
        def respond(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(status="completed",output_text=json.dumps(payload),usage=None)
        return SimpleNamespace(responses=SimpleNamespace(create=respond),close=lambda:None)
    provider = OpenAIComparisonProvider(settings,client_factory=factory)
    plan = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,[("bad.png",photo())],settings,provider)
    payload = observation_wire(evidence(plan.positions))
    payload["observations"][0].pop("box")
    batch = create_batch(store,plan,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    item = store.load(batch["batch_id"])["items"][0]
    assert item["status"] == "error" and item["error_category"] == "invalid_response"
    assert item["observed_evidence"]["localization"] == payload["localization"]
    assert item["observed_evidence"]["backend_validation"]["backend_correspondence"] == "unavailable"
    assert item["accounted_microusd"] == item["reservation_microusd"] > 0
    assert len(calls) == item["request_count"] == 1
    assert store.cached(item["cache_key"]) is None
