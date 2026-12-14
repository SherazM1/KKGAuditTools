"""Focused baseline lifecycle and recognition contract acceptance checks."""
from display_control_helpers import reviewed_structure
from dataclasses import replace
from io import BytesIO
import json
from hashlib import sha256
import pytest
from PIL import Image
from display_compliance.baseline import prepare_baseline, ReferenceUpload
from display_compliance.models import ProductRegion
from display_compliance.storage import LocalBaselineStorage, StaleBaselineRevisionError
from display_compliance.lifecycle import recognize_products, save_product_review, confirm_coverage
from display_compliance.recognition import RecognitionRequest, RecognitionResponse, RecognitionOutcome, MockRecognitionProvider

@pytest.fixture
def draft(tmp_path):
    out = BytesIO()
    Image.new("RGB", (40, 40)).save(out, format="PNG")
    prepared = prepare_baseline(name="Battery QC", category="batteries", uploads=[ReferenceUpload("Front", "ref.png", out.getvalue())])
    store = LocalBaselineStorage(tmp_path)
    store.save_prepared_baseline(prepared.baseline, prepared.reference_images)
    b = prepared.baseline
    b = store.save_draft_update(replace(b, revision=2, sides=[replace(b.sides[0], regions=[ProductRegion("peg-1", (0, 0, 20, 20), label="A")])]), expected_revision=1)
    return store, b


def test_complete_flow_and_stale_guards(draft):
    store, baseline = draft
    with pytest.raises(ValueError):
        store.approve(baseline.baseline_id, expected_revision=baseline.revision)
    suggested = recognize_products(store, baseline, baseline.sides[0].side_id)
    assert suggested.products[0].source == "mock"
    assert not suggested.products[0].confirmed
    with pytest.raises(ValueError):
        store.approve(suggested.baseline_id, expected_revision=suggested.revision)
    assert recognize_products(store, suggested, suggested.sides[0].side_id) == suggested
    b = save_product_review(store, suggested, suggested.sides[0].side_id, "peg-1", "Actual battery", {"size": "AA"}, True)
    assert not b.products[0].confirmed  # Changed identity must be reviewed again.
    b = save_product_review(store, b, b.sides[0].side_id, "peg-1", "Actual battery", {"size": "AA"}, True)
    assert store.load_baseline(b.baseline_id).products[0].confirmed
    with pytest.raises(StaleBaselineRevisionError):
        store.approve(b.baseline_id, expected_revision=baseline.revision)
    with pytest.raises(ValueError, match="coverage"):
        store.approve(b.baseline_id, expected_revision=b.revision)
    b = confirm_coverage(store, b, b.sides[0].side_id)
    b = reviewed_structure(store, b)
    approved = store.approve(b.baseline_id, expected_revision=b.revision)
    assert store.load_baseline(b.baseline_id) == approved
    with pytest.raises(ValueError):
        store.save_draft_update(replace(approved, status="draft", revision=approved.revision+1), expected_revision=approved.revision)
    with pytest.raises(ValueError):
        recognize_products(store, approved, approved.sides[0].side_id)
    records = store.load_attempts(b.baseline_id)
    assert len(records) == 2 and records[1]["usage"]["input"] is None
    assert all(r["estimated_api_cost"] == 0 for r in records)
    assert {r["reused"] for r in records} == {True, False}
    assert all(r["unresolved_count"] == 1 for r in records)
    json.dumps(records, allow_nan=False)

@pytest.mark.parametrize("outcomes", [(), (RecognitionOutcome("s", "unknown"),), (RecognitionOutcome("s", "p"), RecognitionOutcome("s", "p")), (RecognitionOutcome("other", "p"),), (RecognitionOutcome("s", "p", name=12),), ("malformed",)])
def test_reject_bad_outcomes(outcomes):
    request = RecognitionRequest("s", b"ref", sha256(b"ref").hexdigest(), (ProductRegion("p", (0, 0, 1, 1)),))
    with pytest.raises(ValueError):
        RecognitionResponse(outcomes).validate(request)


def test_mock_deterministic():
    request = RecognitionRequest("s", b"ref", sha256(b"ref").hexdigest(), (ProductRegion("p", (0, 0, 1, 1)),))
    provider = MockRecognitionProvider()
    assert provider.recognize(request) == provider.recognize(request)
    provider.recognize(request).validate(request)
    assert provider.recognize(request).outcomes[0].name.startswith("MOCK")


def test_failure_preserves_saved_work_and_records_attempt(draft):
    store, b = draft
    class Bad:
        provider_id = "broken"
        version = "1"
        def recognize(self, request):
            return RecognitionResponse(())
    with pytest.raises(ValueError):
        recognize_products(store, b, b.sides[0].side_id, provider=Bad())
    assert store.load_baseline(b.baseline_id) == b
    record, = store.load_attempts(b.baseline_id)
    assert not record["success"] and record["error_category"] == "validation"
    assert record["estimated_api_cost"] is None
    assert record["usage"]["input"] is None


def test_geometry_and_identity_invalidate(draft):
    store, b = draft
    sid = b.sides[0].side_id
    b = save_product_review(store, b, sid, "peg-1", "Actual", {}, True)
    assert b.products[0].confirmed
    side = b.sides[0]
    changed = replace(b, revision=b.revision+1, sides=[replace(side, regions=[replace(side.regions[0], bbox=(1, 1, 20, 20))])])
    b = store.save_draft_update(changed, expected_revision=b.revision)
    assert not b.products[0].confirmed and b.products[0].recognition_key is None
    b = save_product_review(store, b, sid, "peg-1", "Actual", {}, True)
    changed = replace(b, revision=b.revision+1, products=[replace(b.products[0], name="Different", confirmed=True)])
    b = store.save_draft_update(changed, expected_revision=b.revision)
    assert not b.products[0].confirmed


def test_stale_save_and_regeneration(draft):
    store, b = draft
    recognized = recognize_products(store, b, b.sides[0].side_id)
    with pytest.raises(StaleBaselineRevisionError):
        store.save_draft_update(replace(b, revision=b.revision+1), expected_revision=b.revision)
    reviewed = save_product_review(store, recognized, b.sides[0].side_id, "peg-1", "Actual", {}, False)
    with pytest.raises(ValueError, match="explicitly regenerate"):
        recognize_products(store, reviewed, b.sides[0].side_id)
    regenerated = recognize_products(store, reviewed, b.sides[0].side_id, regenerate=True)
    assert regenerated.products[0].source == "mock"


def test_page_reopens_without_provider_calls(draft, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page
    store, b = draft
    b = recognize_products(store, b, b.sides[0].side_id)
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    def forbidden(*args):
        raise AssertionError("Page rerun invoked recognition")
    monkeypatch.setattr(MockRecognitionProvider, "recognize", forbidden)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    assert not app.exception
    assert not any(w.label in {"Attributes That Must Match", "Placement Rules / Acceptable Variations"} for w in app.text_input)
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    assert not app.exception
    assert any("MOCK" in w.value for w in app.warning)
    app.run()
    assert not app.exception
    assert len(store.load_attempts(b.baseline_id)) == 1
    sid = b.sides[0].side_id
    b = save_product_review(store, b, sid, "peg-1", "Actual battery", {}, False)
    b = save_product_review(store, b, sid, "peg-1", "Actual battery", {}, True)
    b = confirm_coverage(store, b, b.sides[0].side_id)
    b = reviewed_structure(store, b)
    b = store.approve(b.baseline_id, expected_revision=b.revision)
    app.run()
    assert not app.exception
    assert all(w.disabled for w in app.text_input if w.label == "Expected Product")
    assert not any(w.label == "Approve Baseline" for w in app.button)
    assert len(store.load_attempts(b.baseline_id)) == 1


def test_multiside_required_and_manual_approval(tmp_path):
    image = BytesIO()
    Image.new("RGB", (30, 30)).save(image, format="PNG")
    prep = prepare_baseline(name="Two sides", category="batteries", uploads=[ReferenceUpload(n, "ref.png", image.getvalue()) for n in ("Front", "Back")])
    store = LocalBaselineStorage(tmp_path)
    store.save_prepared_baseline(prep.baseline, prep.reference_images)
    b = prep.baseline
    b = store.save_draft_update(replace(b, revision=2, sides=[replace(s, regions=[ProductRegion("same-local-id", (0, 0, 10, 10))]) for s in b.sides]), expected_revision=1)
    b = save_product_review(store, b, b.sides[0].side_id, "same-local-id", "Front product", {}, True)
    with pytest.raises(ValueError):
        store.approve(b.baseline_id, expected_revision=b.revision)
    b = save_product_review(store, b, b.sides[1].side_id, "same-local-id", "Back product", {}, True)
    for side in b.sides:
        b = confirm_coverage(store, b, side.side_id)
    b = reviewed_structure(store, b)
    assert store.approve(b.baseline_id, expected_revision=b.revision).status == "approved"

@pytest.mark.parametrize("changes", [dict(side_id=12), dict(reference="image"), dict(fingerprint="bad"), dict(positions=()), dict(positions=(ProductRegion("p", (0, 0, 0, 1)),))])
def test_invalid_recognition_request(changes):
    args = dict(side_id="s", reference=b"ref", fingerprint=sha256(b"ref").hexdigest(), positions=(ProductRegion("p", (0, 0, 1, 1)),))
    with pytest.raises(ValueError):
        RecognitionRequest(**(args | changes))
