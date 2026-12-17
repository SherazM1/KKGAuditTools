"""Decision-contract regressions and exact saved failures; no accuracy claims."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from display_compliance.inspection_models import ExpectedPosition, ObservedComparison, CHECKER_VERSION, SCHEMA_VERSION, REFERENCE_MODE
from display_compliance.inspection_evidence import compare_observations
from display_compliance.inspection_page import _finding_rows
from display_compliance.inspection_service import validated_cached
from test_display_compliance_localization import positions, evidence, changed

FIXTURE = Path(__file__).parent/"fixtures/display_compliance/crop_reliability_9364a582.json"


@pytest.mark.parametrize("index", [0,1])
def test_exact_saved_crop_failures_keep_unsupported_correspondence_unverified(index):
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert recorded["source_batch_id"] == "9364a58294a54ef88104edde2020928e"
    original = deepcopy(recorded)
    p = tuple(ExpectedPosition(**dict(entry,reference_box=tuple(entry["reference_box"]))) for entry in recorded["expected_positions"])
    item = recorded["items"][index]
    from display_compliance.inspection_models import PositionObservation
    observations = tuple(PositionObservation(**o) for o in item["observations"])
    sample = ObservedComparison(item["provider_correspondence"],observations,localization=item["localization"])
    result = compare_observations(p,sample)
    verification = result.backend_validation["localization"]
    assert result.outcome == "needs_review" and not result.checked
    assert len(result.unresolved) == 24
    assert verification["global_verification"]["state"] == "unverified"
    assert all(v["state"] == "unverified" for v in verification["positions"].values())
    if index == 1:
        assert "competing_slot_assignments" in verification["reasons"]
        for number in (18,22):
            slot = next(slot for slot in p if slot.number == number)
            assert {18,22}.issubset(verification["positions"][slot.position_id]["dependencies"])
    else:
        assert "missing_slot_geometry" in verification["reasons"]
    rendered = _finding_rows(dict(expected_positions=recorded["expected_positions"]),dict(filename=item["filename"],response=asdict(result)))
    row = next(row for row in rendered if row["Position"] == 18)
    assert row["Observed"] == item["observations"][17]["identity"]
    assert row["Filename"] == item["filename"]
    assert row["Finding"] == "Review required; not compared"
    assert row["LocalizationReasons"] and row["AmbiguityDependencies"] != "[]"
    assert result.observations == sample.observations and recorded == original


def partial_sample(positions):
    sample = evidence(positions)
    # A complete interior row remains geometrically assigned, but one slot is
    # explicitly occluded. This never authorizes identity-based relocation.
    return changed(sample,2,location_state="uncertain",location_reasons=("occluded",))


def test_independent_mismatch_can_coexist_with_unverified_interior_row(positions):
    sample = changed(partial_sample(positions),0,identity="Unexpected chocolate")
    result = compare_observations(positions,sample)
    verification = result.backend_validation["localization"]
    assert result.outcome == "mismatch" and result.coverage == "incomplete"
    assert result.correspondence == "uncertain"
    assert verification["global_verification"]["state"] == "verified"
    assert verification["rows"]["2"]["state"] == "unverified"
    assert set(result.unresolved) == {p.position_id for p in positions if p.group == 2}
    assert any(e.position_id == positions[0].position_id and e.kind == "wrong_product" for e in result.exceptions)
    assert all(verification["positions"][pid]["state"] == "verified" for pid in result.checked)
    result.validate({p.position_id for p in positions})
    forged = replace(result, checked=result.checked+(positions[2].position_id,),
                     unresolved=tuple(pid for pid in result.unresolved if pid != positions[2].position_id),
                     exceptions=tuple(e for e in result.exceptions if e.position_id != positions[2].position_id))
    with pytest.raises(ValueError,match="independently supported"):
        forged.validate({p.position_id for p in positions})


def test_uncertain_row_identity_conflict_is_not_a_confirmed_mismatch(positions):
    sample = changed(partial_sample(positions),2,identity="Unexpected chocolate")
    result = compare_observations(positions,sample)
    assert result.outcome == "needs_review"
    assert all(e.kind == "unable_to_verify" for e in result.exceptions)
    assert result.coverage == "incomplete"


@pytest.mark.parametrize("failure", ["missing_box","cropped","ambiguous","edge_occlusion"])
def test_uncertainty_that_could_shift_rows_is_not_isolated_by_identity(positions,failure):
    sample = evidence(positions)
    if failure == "missing_box": sample = changed(sample,2,box=None,location_state="unlocatable")
    elif failure == "cropped": sample = changed(sample,2,location_reasons=("cropped",))
    elif failure == "ambiguous": sample = changed(sample,2,location_reasons=("ambiguous_slot",))
    else: sample = changed(sample,0,location_state="uncertain",location_reasons=("occluded",))
    result = compare_observations(positions,sample)
    assert result.outcome == "needs_review" and not result.checked
    assert len(result.unresolved) == len(positions)


def test_correct_identities_with_competing_boxes_cannot_be_compared(positions):
    sample = evidence(positions)
    first = sample.observations[0].box
    # A nested assignment across physical groups is ambiguous even when each
    # identity happens to equal its expected value.
    x,y,w,h = first
    sample = changed(sample,2,box=(x+.01,y+.01,w-.02,h-.02))
    result = compare_observations(positions,sample)
    assert "competing_slot_assignments" in result.backend_validation["localization"]["reasons"]
    assert not result.checked and result.outcome == "needs_review"


def test_complete_evidence_passes_only_with_explicit_positive_verification(positions):
    result = compare_observations(positions,evidence(positions))
    assert result.outcome == "match" and result.coverage == "complete"
    verification = result.backend_validation["localization"]
    assert verification["global_verification"]["state"] == "verified"
    assert all(v["state"] == "verified" and v["checks"] for v in verification["positions"].values())
    tampered = deepcopy(result)
    tampered.backend_validation["localization"]["positions"].pop(positions[0].position_id)
    with pytest.raises(ValueError,match="every position"):
        tampered.validate({p.position_id for p in positions})
    tampered = deepcopy(result)
    tampered.backend_validation["localization"]["positions"][positions[0].position_id]["checks"] = []
    with pytest.raises(ValueError,match="affirmative"):
        tampered.validate({p.position_id for p in positions})


@pytest.mark.parametrize("checks", [[{}], [[]]])
def test_verified_positions_reject_non_string_checks(positions, checks):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    state = next(iter(result.backend_validation["localization"]["positions"].values()))
    state["checks"] = checks
    with pytest.raises(ValueError, match="list of strings"):
        result.validate({p.position_id for p in positions})


@pytest.mark.parametrize(("field", "message"), [
    ("backend_validation", "Backend validation"),
    ("localization", "Localization verification"),
    ("positions", "Position verification records"),
    ("global_verification", "Global verification"),
    ("rows", "Row verification records"),
])
def test_malformed_verification_objects_raise_value_error(positions, field, message):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    if field == "backend_validation":
        result = replace(result, backend_validation=[])
    elif field == "localization":
        result.backend_validation["localization"] = []
    else:
        result.backend_validation["localization"][field] = []
    with pytest.raises(ValueError, match=message):
        result.validate({p.position_id for p in positions})


@pytest.mark.parametrize("record_type", ["position", "row"])
def test_malformed_verification_records_raise_value_error(positions, record_type):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    verification = result.backend_validation["localization"]
    records = verification["positions"] if record_type == "position" else verification["rows"]
    records[next(iter(records))] = []
    message = "Position verification records" if record_type == "position" else "Row verification records"
    with pytest.raises(ValueError, match=message):
        result.validate({p.position_id for p in positions})


@pytest.mark.parametrize("number", [True, 1.0])
def test_position_verification_rejects_non_integer_addresses(positions, number):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    state = next(iter(result.backend_validation["localization"]["positions"].values()))
    state["number"] = number
    with pytest.raises(ValueError, match="addresses must be integers"):
        result.validate({p.position_id for p in positions})


@pytest.mark.parametrize("number", [True, 1.0])
def test_row_verification_rejects_non_integer_members(positions, number):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    row = next(iter(result.backend_validation["localization"]["rows"].values()))
    row["positions"][0] = number
    with pytest.raises(ValueError, match="must be integers"):
        result.validate({p.position_id for p in positions})


def test_row_verification_rejects_duplicate_members_within_a_row(positions):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    row = next(iter(result.backend_validation["localization"]["rows"].values()))
    row["positions"][1] = row["positions"][0]
    with pytest.raises(ValueError, match="unique within each row"):
        result.validate({p.position_id for p in positions})


def test_row_verification_rejects_duplicate_members_across_rows(positions):
    result = deepcopy(compare_observations(positions, evidence(positions)))
    rows = list(result.backend_validation["localization"]["rows"].values())
    rows[1]["positions"][0] = rows[0]["positions"][0]
    with pytest.raises(ValueError, match="unique across rows"):
        result.validate({p.position_id for p in positions})


def test_partial_cache_recomputes_proofs_and_rejects_old_or_forged_contracts(positions):
    result = compare_observations(positions,partial_sample(positions))
    key = "a"*64
    cache = json.loads(json.dumps(dict(cache_key=key,reference_mode=REFERENCE_MODE,schema_version=SCHEMA_VERSION,
                                      checker_version=CHECKER_VERSION,status=result.outcome,response=asdict(result))))
    store = SimpleNamespace(cached=lambda k:cache)
    assert validated_cached(store,key,positions) == cache
    original = deepcopy(cache)
    state = cache["response"]["backend_validation"]["localization"]["positions"][positions[2].position_id]
    state.update(state="verified",reasons=[],checks=["forged"])
    assert validated_cached(store,key,positions) is None
    cache.clear();cache.update(original)
    cache["checker_version"] = "production-localization-checker-v5"
    assert validated_cached(store,key,positions) is None


def test_historical_evidence_stays_readable_without_becoming_current_verification():
    old = json.loads(FIXTURE.read_text(encoding="utf-8"))
    item = old["items"][0]
    response = dict(item,outcome="needs_review")
    rendered = _finding_rows(dict(expected_positions=old["expected_positions"]),dict(filename=item["filename"],response=response))
    assert rendered[17]["Observed"] == item["observations"][17]["identity"]
    assert rendered[21]["PositionalVerification"].startswith("Historical")
    assert "cropped" in rendered[21]["LocalizationReasons"]
    assert rendered[21]["Finding"].startswith("Historical")


def test_passed_evidence_render_reopen_and_exports_never_request_or_rewrite(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from test_display_compliance_inspection import setup, Stub, photo, create
    from display_compliance import page, inspection_page
    from display_compliance.inspection_service import run_batch, export_diagnostics
    store,baseline,settings = setup.__wrapped__(tmp_path)
    provider = Stub()
    batch = create(store,baseline,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    path = store.directory(batch["batch_id"])/"batch.json"
    before = path.read_bytes()
    monkeypatch.setattr(page,"LocalBaselineStorage",lambda:store.baselines)
    monkeypatch.setattr(inspection_page.InspectionSettings,"from_server",lambda secrets:settings)
    def forbidden(*args,**kwargs):
        pytest.fail("Reading evidence or downloading invoked a worker/provider")
    monkeypatch.setattr(inspection_page,"_start",forbidden)
    monkeypatch.setattr(inspection_page,"_poll_batch",forbidden)
    monkeypatch.setattr(provider,"compare",forbidden)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()",default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(baseline.baseline_id).run()
    app.selectbox(key=f"inspection_side_{baseline.baseline_id}").select(baseline.sides[0].side_id).run()
    app.checkbox(key=f"inspection_show_passed_{batch['batch_id']}").check().run()
    app.checkbox(key=f"inspection_regions_{batch['batch_id']}_{batch['items'][0]['upload_id']}").check().run()
    app.run()
    assert not app.exception
    findings = [frame.value for frame in app.dataframe if "PositionalVerification" in frame.value.columns]
    assert len(findings) == 1
    assert set(findings[0]["Finding"]) == {"Verified match"}
    assert set(findings[0]["Filename"]) == {"new.png"}
    assert len(app.get("download_button")) >= 2
    exported,csv = export_diagnostics(store.load(batch["batch_id"]))
    assert "row-span-position-verification-v2" in exported and "backend_validation" in csv
    assert len(provider.calls) == 1 and path.read_bytes() == before
