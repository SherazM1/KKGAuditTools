"""Bulk review is a single atomic draft update, isolated by side and revision."""
from display_control_helpers import reviewed_structure
from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from display_compliance.baseline import ReferenceUpload, prepare_baseline
from display_compliance.bulk_review import (
    ReviewEdit, confirm_selected_saved_products, save_selected_reviews, product_review_state, selected_issues,
)
from display_compliance.lifecycle import confirm_coverage
from display_compliance.models import ProductIdentity, ProductRegion
from display_compliance.storage import LocalBaselineStorage, StaleBaselineRevisionError


def create(store, name="Review"):
    image = BytesIO()
    Image.new("RGB", (100, 100)).save(image, format="PNG")
    prepared = prepare_baseline(name=name, category="batteries", uploads=[ReferenceUpload(n, "test.png", image.getvalue()) for n in ("Front", "Back")])
    b = prepared.baseline
    store.save_prepared_baseline(b, prepared.reference_images)
    products, sides = [], []
    for side in b.sides:
        regions = []
        for i in (1, 2):
            pid = f"{side.side_id}_product{i}"
            regions.append(ProductRegion(f"p{i}", (i*10, i*10, 10, 10), label=f"Lane {i}", expected_product_id=pid))
            products.append(ProductIdentity(pid, f"Product {i}", {"size": "AA"}, "ai", False, side.side_id, f"p{i}"))
        sides.append(replace(side, regions=regions))
    return store.save_draft_update(replace(b, sides=sides, products=products, revision=2), expected_revision=1)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from display_compliance.recognition import MockRecognitionProvider
    from display_compliance.vision_provider import OpenAIAutomaticMappingProvider
    monkeypatch.setattr(MockRecognitionProvider, "recognize", lambda *a: pytest.fail("Review called recognition"))
    monkeypatch.setattr(OpenAIAutomaticMappingProvider, "propose", lambda *a: pytest.fail("Review called provider"))
    store = LocalBaselineStorage(tmp_path)
    return store, create(store)


def side_products(b, side_id):
    return [p for p in b.products if p.reference_side_id == side_id]


def test_partial_save_then_bulk_confirm_persist_once(setup, monkeypatch):
    store, b = setup
    sid = b.sides[0].side_id
    other_side = b.sides[1]
    calls = []
    original = store.save_draft_update
    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "save_draft_update", spy)
    saved = save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("Corrected battery", {"size": "AAA", "pack": "4"})})
    assert len(calls) == 1 and saved.revision == b.revision+1
    first, second = side_products(saved, sid)
    assert first.name == "Corrected battery" and not first.confirmed and second == side_products(b, sid)[1]
    assert saved.sides[1] == other_side
    confirmed = confirm_selected_saved_products(store, saved, sid, ["p1", "p2"], acknowledged=True)
    assert len(calls) == 2 and confirmed.revision == saved.revision+1
    assert all(p.confirmed for p in side_products(confirmed, sid))
    assert not any(p.confirmed for p in side_products(confirmed, b.sides[1].side_id))
    assert store.load_baseline(b.baseline_id) == confirmed
    assert all(a.region_id == c.region_id and a.expected_product_id == c.expected_product_id for a, c in zip(b.sides[0].regions, confirmed.sides[0].regions))
    assert not confirmed.sides[0].coverage_confirmed and confirmed.status == "draft"
    with pytest.raises(ValueError, match="coverage"):
        store.approve(confirmed.baseline_id, expected_revision=confirmed.revision)
    assert store.load_attempts(b.baseline_id) == []


@pytest.mark.parametrize("bad", [
    dict(name=""), dict(unresolved=True), dict(source="mock"), dict(name="MOCK placeholder", source="manual"),
    dict(name="API-STUB product", source="manual"), dict(reference_region_id="p1"),
])
def test_one_ineligible_saved_product_blocks_whole_operation(setup, bad):
    store, b = setup
    sid = b.sides[0].side_id
    product = side_products(b, sid)[1]
    b = store.save_draft_update(replace(b, revision=b.revision+1, products=[replace(p, **bad) if p.product_id == product.product_id else p for p in b.products]), expected_revision=b.revision)
    issues = selected_issues(b, sid, ["p1", "p2"])
    assert "p2" in issues
    with pytest.raises(ValueError, match="No products confirmed"):
        confirm_selected_saved_products(store, b, sid, ["p1", "p2"], acknowledged=True)
    assert store.load_baseline(b.baseline_id) == b
    assert not any(p.confirmed for p in side_products(b, sid))


def test_missing_identity_blocks_all_and_manual_correction_becomes_eligible(setup):
    store, b = setup
    sid = b.sides[0].side_id
    side = b.sides[0]
    removed = side.regions[1].expected_product_id
    b = store.save_draft_update(replace(b, revision=b.revision+1,
        products=[p for p in b.products if p.product_id != removed],
        sides=[replace(side, regions=[side.regions[0], replace(side.regions[1], expected_product_id=None)]), b.sides[1]]), expected_revision=b.revision)
    with pytest.raises(ValueError, match="No products confirmed"):
        confirm_selected_saved_products(store, b, sid, ["p1", "p2"], acknowledged=True)
    b = save_selected_reviews(store, b, sid, ["p2"], {"p2": ReviewEdit("Actual battery", {"size": "AAA"})})
    assert not selected_issues(b, sid, ["p1", "p2"])
    b = confirm_selected_saved_products(store, b, sid, ["p1", "p2"], acknowledged=True)
    assert all(p.confirmed for p in side_products(b, sid))


def test_unresolved_mock_corrected_using_existing_rules(setup):
    store, b = setup
    sid = b.sides[0].side_id
    pid = b.sides[0].regions[0].expected_product_id
    b = store.save_draft_update(replace(b, revision=b.revision+1, products=[replace(p, source="mock", unresolved=True, name="MOCK placeholder") if p.product_id == pid else p for p in b.products]), expected_revision=b.revision)
    b = save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("Actual battery", {"pack": "8"})})
    corrected = side_products(b, sid)[0]
    assert corrected.source == "manual" and not corrected.unresolved and not corrected.confirmed
    b = confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=True)
    assert side_products(b, sid)[0].confirmed


@pytest.mark.parametrize("fields", [dict(source="mock"), dict(unresolved=True)])
def test_saving_unchanged_suggestion_does_not_resolve_it(setup, fields):
    store, b = setup
    sid = b.sides[0].side_id
    pid = b.sides[0].regions[0].expected_product_id
    b = store.save_draft_update(replace(b, revision=b.revision+1, products=[replace(p, **fields) if p.product_id == pid else p for p in b.products]), expected_revision=b.revision)
    b = save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("Product 1", {"size": "AA"})})
    with pytest.raises(ValueError, match="No products confirmed"):
        confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=True)
    assert store.load_baseline(b.baseline_id) == b


def test_unsaved_changes_and_missing_acknowledgement_block_all(setup):
    store, b = setup
    sid = b.sides[0].side_id
    pending = {"p2": ReviewEdit("Pending new name", {})}
    with pytest.raises(ValueError, match="Unsaved changes"):
        confirm_selected_saved_products(store, b, sid, ["p1", "p2"], acknowledged=True, pending=pending)
    with pytest.raises(ValueError, match="Acknowledge"):
        confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=False)
    assert store.load_baseline(b.baseline_id) == b
    # Unsaved edits to an unselected position do not block the selected saved identity.
    b = confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=True, pending=pending)
    assert side_products(b, sid)[0].confirmed and not side_products(b, sid)[1].confirmed


def test_stale_revisions_approved_and_baseline_side_isolation(setup):
    store, b = setup
    other = create(store, "Other baseline")
    sid = b.sides[0].side_id
    confirmed = confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=True)
    with pytest.raises(StaleBaselineRevisionError):
        confirm_selected_saved_products(store, b, sid, ["p1"], acknowledged=True)
    with pytest.raises(StaleBaselineRevisionError):
        save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("Stale", {})})
    with pytest.raises(ValueError):
        confirm_selected_saved_products(store, other, sid, ["p1"], acknowledged=True)
    with pytest.raises(ValueError):
        save_selected_reviews(store, confirmed, "wrong-side", ["p1"], {"p1": ReviewEdit("Wrong", {})})
    assert store.load_baseline(other.baseline_id) == other
    for side in confirmed.sides:
        confirmed = confirm_selected_saved_products(store, confirmed, side.side_id, ["p1", "p2"], acknowledged=True)
        confirmed = confirm_coverage(store, confirmed, side.side_id)
    confirmed = reviewed_structure(store, confirmed)
    approved = store.approve(confirmed.baseline_id, expected_revision=confirmed.revision)
    for action in (
        lambda: confirm_selected_saved_products(store, approved, sid, ["p1"], acknowledged=True),
        lambda: save_selected_reviews(store, approved, sid, ["p1"], {"p1": ReviewEdit("Changed", {})}),
    ):
        with pytest.raises(ValueError, match="draft"):
            action()
    assert store.load_baseline(approved.baseline_id) == approved


def test_invalid_batch_save_does_not_write_and_changes_invalidate(setup):
    store, b = setup
    sid = b.sides[0].side_id
    with pytest.raises(ValueError):
        save_selected_reviews(store, b, sid, ["p1", "p2"], {"p1": ReviewEdit("Change", {})})
    invalid_edit = ReviewEdit("Other", {})
    invalid_edit.attributes["pack"] = 12
    with pytest.raises(ValueError):
        save_selected_reviews(store, b, sid, ["p1", "p2"], {"p1": ReviewEdit("Change", {}), "p2": invalid_edit})
    assert store.load_baseline(b.baseline_id) == b
    b = confirm_selected_saved_products(store, b, sid, ["p1", "p2"], acknowledged=True)
    b = confirm_coverage(store, b, sid)
    b = save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("Changed", {"pack": "12"})})
    assert not side_products(b, sid)[0].confirmed and side_products(b, sid)[1].confirmed
    assert not b.sides[0].coverage_confirmed and side_products(b, sid)[0].recognition_key is None


def test_review_state_labels():
    assert product_review_state(None) == "Unresolved / needs correction"
    assert product_review_state(ProductIdentity("p", "Product", source="ai")) == "Suggested / awaiting confirmation"
    assert product_review_state(ProductIdentity("p", "Product", confirmed=True)) == "Confirmed"
    assert product_review_state(ProductIdentity("p", "Product", unresolved=True)) == "Unresolved / needs correction"


def review_app(store, baseline, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(baseline.baseline_id).run()
    assert not app.exception
    return app


def test_ui_partial_selection_select_all_save_and_confirm(setup, monkeypatch):
    store, b = setup
    app = review_app(store, b, monkeypatch)
    sid = b.sides[0].side_id
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    assert not app.checkbox(key=f"bulk_ack_{context}").value
    app.text_input(key=f"name_{context}_p1").set_value("Pending first").run()
    app.selectbox(key=f"review_{context}").select("p2").run()
    app.text_input(key=f"name_{context}_p2").set_value("Pending second").run()
    app.multiselect(key=f"bulk_select_{context}").set_value(["p1"]).run()
    assert app.button(key=f"bulk_confirm_{context}").disabled
    assert any("Selected positions: 1 of 2" in item.value for item in app.caption)
    app.button(key=f"bulk_save_{context}").click().run()
    assert not app.exception
    b = store.load_baseline(b.baseline_id)
    assert side_products(b, sid)[0].name == "Pending first"
    assert side_products(b, sid)[1].name == "Product 2"
    assert not any(p.confirmed for p in side_products(b, sid))
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    # Unselected pending edits survive saving the selected subset.
    app.selectbox(key=f"review_{context}").select("p2").run()
    assert app.text_input(key=f"name_{context}_p2").value == "Pending second"
    app.button(key=f"bulk_all_{context}").click().run()
    assert app.multiselect(key=f"bulk_select_{context}").value == ["p1", "p2"]
    assert app.button(key=f"bulk_confirm_{context}").disabled
    app.button(key=f"bulk_save_{context}").click().run()
    b = store.load_baseline(b.baseline_id)
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    assert side_products(b, sid)[1].name == "Pending second"
    app.button(key=f"bulk_all_{context}").click().run()
    app.checkbox(key=f"bulk_ack_{context}").check().run()
    app.button(key=f"bulk_confirm_{context}").click().run()
    assert not app.exception
    b = store.load_baseline(b.baseline_id)
    assert all(p.confirmed for p in side_products(b, sid)) and not b.sides[0].coverage_confirmed
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    assert not app.checkbox(key=f"bulk_ack_{context}").value
    assert store.load_attempts(b.baseline_id) == []


def test_ui_ack_resets_on_selection_edit_side_baseline_and_revision(setup, monkeypatch):
    store, b = setup
    other = create(store, "Other")
    app = review_app(store, b, monkeypatch)
    sid = b.sides[0].side_id
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    app.button(key=f"bulk_all_{context}").click().run()
    app.checkbox(key=f"bulk_ack_{context}").check().run()
    app.multiselect(key=f"bulk_select_{context}").set_value(["p1"]).run()
    assert not app.checkbox(key=f"bulk_ack_{context}").value
    app.checkbox(key=f"bulk_ack_{context}").check().run()
    app.text_area(key=f"variants_{context}_p1").set_value('{"size":"AAA"}').run()
    assert not app.checkbox(key=f"bulk_ack_{context}").value and app.button(key=f"bulk_confirm_{context}").disabled
    app.button(key=f"bulk_clear_{context}").click().run()
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    app.selectbox(key=f"display_compliance_selected_side_{b.baseline_id}").select(b.sides[1].side_id).run()
    other_context = f"{b.baseline_id}_{b.revision}_{b.sides[1].side_id}"
    assert app.multiselect(key=f"bulk_select_{other_context}").value == []
    app.selectbox(key=f"display_compliance_selected_side_{b.baseline_id}").select(sid).run()
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    app.button(key=f"bulk_all_{context}").click().run()
    app.checkbox(key=f"bulk_ack_{context}").check().run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(other.baseline_id).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    assert app.multiselect(key=f"bulk_select_{context}").value == []
    assert not app.checkbox(key=f"bulk_ack_{context}").value
    app.button(key=f"bulk_all_{context}").click().run()
    app.checkbox(key=f"bulk_ack_{context}").check().run()
    b = save_selected_reviews(store, b, sid, ["p1"], {"p1": ReviewEdit("External edit", {})})
    app.run()
    context = f"{b.baseline_id}_{b.revision}_{sid}"
    assert not app.exception and app.multiselect(key=f"bulk_select_{context}").value == []
    assert not app.checkbox(key=f"bulk_ack_{context}").value
