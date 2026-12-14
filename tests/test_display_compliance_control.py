"""Reviewed controls, neutral observations, and idle lifecycle: software regressions only."""
from display_control_helpers import localized_evidence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone, timedelta
from io import BytesIO
import json
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from display_compliance.baseline import prepare_baseline, ReferenceUpload
from display_compliance.models import ProductRegion, ProductIdentity
from display_compliance.storage import LocalBaselineStorage, StaleBaselineRevisionError
from display_compliance.comparison_control import (
    control_rows, propose_structure, build_control, validate_control, spatial_preview,
    approve_reviewed_control, save_reviewed_side, successor_draft,
)
from display_compliance.inspection_service import (
    approved_context, plan_batch, create_batch, run_batch, polling_active, stop_batch, resume_batch, inspection_key,
)
from display_compliance.inspection_provider import (
    InspectionSettings, MODEL, PRICING_VERSION, comparison_prompt, request_allowance, InspectionUnavailable,
)
from display_compliance.inspection_storage import InspectionStorage
from display_compliance.inspection_models import ObservedComparison, PositionObservation, CONFIG_VERSION


def image_bytes(color="white"):
    stream = BytesIO()
    Image.new("RGB", (500, 700), color).save(stream, format="PNG")
    return stream.getvalue()


def make_draft(tmp_path, row_lengths=(4, 4, 4, 4, 4, 4), sides=1):
    store = LocalBaselineStorage(tmp_path)
    prepared = prepare_baseline(name="Control regression", category="gift_cards", uploads=[ReferenceUpload(f"Side {i+1}", "synthetic.png", image_bytes()) for i in range(sides)])
    b = prepared.baseline
    store.save_prepared_baseline(b, prepared.reference_images)
    products, updated_sides = [], []
    for side in b.sides:
        regions = []
        for group, length in enumerate(row_lengths):
            for lane in range(length):
                n = len(regions)+1
                rid, pid = f"stable-{n}", f"{side.side_id}-product-{n}"
                regions.append(ProductRegion(rid, (20+lane*100, 20+group*80+lane*10, 130, 100), expected_product_id=pid))
                products.append(ProductIdentity(pid, f"EXPECTED_PRODUCT_SENTINEL_{n}", {"denomination": "$25", "promo_text": "EXPECTED_PROMO_VALUE_SENTINEL"}, "ai", False, side.side_id, rid))
        updated_sides.append(replace(side, regions=regions))
    return store, store.save_draft_update(replace(b, revision=2, sides=updated_sides, products=products), expected_revision=1)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from display_compliance import automatic_mapping, vision_provider, recognition
    no_calls = lambda *a, **k: pytest.fail("Unexpected generation/recognition call")
    monkeypatch.setattr(automatic_mapping, "generate_placement_map", no_calls)
    monkeypatch.setattr(vision_provider.OpenAIAutomaticMappingProvider, "propose", no_calls)
    monkeypatch.setattr(recognition.MockRecognitionProvider, "recognize", no_calls)
    store, b = make_draft(tmp_path)
    return store, b, InspectionSettings(enabled=True, api_key="stub-only", model=MODEL, pricing_version=PRICING_VERSION)


def approve(store, b, rows=None, order=False):
    side = b.sides[0]
    if rows is None:
        rows, _ = control_rows(b, side)
    return approve_reviewed_control(store, b, side.side_id, rows, products_acknowledged=True,
                                    coverage_acknowledged=True, numbering_acknowledged=order)


def test_overlapping_perspective_boxes_and_unequal_rows_are_proposed(tmp_path):
    store, b = make_draft(tmp_path)
    assignments, _ = propose_structure(b.sides[0])
    assert assignments["stable-18"] == (5, 2) and assignments["stable-22"] == (6, 2)
    assert len({g for g, lane in assignments.values()}) == 6
    store, ragged = make_draft(tmp_path/"other", (2, 4, 3))
    assignments, _ = propose_structure(ragged.sides[0])
    assert [sum(g == row for g, lane in assignments.values()) for row in (1, 2, 3)] == [2, 4, 3]
    # Human structure overrides any proposal without changing crop geometry.
    rows, _ = control_rows(ragged, ragged.sides[0])
    assert [(r["group"], r["lane"]) for r in rows] == list(assignments.values())


def test_amount_and_battery_size_are_required_defaults(tmp_path):
    store, b = make_draft(tmp_path)
    product = b.products[0]
    changed = replace(product, attributes={"amount": "$25", "battery_size": "AA", "promo_text": "Optional"})
    baseline = replace(b, products=[changed if p.product_id == product.product_id else p for p in b.products])
    rows, _ = control_rows(baseline, baseline.sides[0])
    assert rows[0]["required_attributes"] == ["amount", "battery_size"]


@pytest.mark.parametrize("mutate", [
    lambda rows: rows.pop(),
    lambda rows: rows.__setitem__(1, dict(rows[0])),
    lambda rows: rows[1].update(group=rows[0]["group"], lane=rows[0]["lane"]),
    lambda rows: rows[0].update(lane=0),
    lambda rows: rows[0].update(number=99),
    lambda rows: rows[0].update(required_attributes=["missing_attribute"]),
])
def test_incomplete_duplicate_invalid_assignments_block_atomically(setup, mutate):
    store, b, settings = setup
    rows, _ = control_rows(b, b.sides[0])
    mutate(rows)
    with pytest.raises(ValueError):
        approve(store, b, rows)
    assert store.load_baseline(b.baseline_id) == b


def test_primary_approval_saves_exact_edited_control_once_and_reopens(setup, monkeypatch):
    from display_compliance import storage
    store, b, settings = setup
    rows, _ = control_rows(b, b.sides[0])
    assert rows[0]["required_attributes"] == ["denomination"]
    rows[0]["name"] = "Reviewed actual product"
    rows[0]["variants"]["denomination"] = "$50"
    writes, writer = [], storage._write_baseline_metadata
    def record(*args):
        writes.append(args)
        return writer(*args)
    monkeypatch.setattr(storage, "_write_baseline_metadata", record)
    approved = approve(store, b, rows)
    assert len(writes) == 1 and approved.status == "approved" and approved.revision == b.revision+1
    assert all(p.confirmed for p in approved.products) and approved.sides[0].coverage_confirmed
    assert store.load_baseline(b.baseline_id) == approved
    control = validate_control(approved, approved.sides[0])
    assert control["positions"][0]["name"] == "Reviewed actual product"
    assert control["positions"][0]["variants"]["promo_text"] == "EXPECTED_PROMO_VALUE_SENTINEL"
    assert control["positions"][0]["required_attributes"] == ["denomination"]
    assert [(r.region_id, i) for i, r in enumerate(approved.sides[0].regions, 1)] == [(r.region_id, i) for i, r in enumerate(b.sides[0].regions, 1)]
    assert approved.sides[0].regions == b.sides[0].regions
    _, _, positions, _ = approved_context(store, b.baseline_id, b.sides[0].side_id)
    assert [(p.number, p.group, p.lane) for p in positions] == [(p["number"], p["group"], p["lane"]) for p in control["positions"]]
    assert positions[0].variants == {"denomination": "$50"}


def test_numbering_conflict_requires_explicit_ack_without_renumbering(setup):
    store, b, settings = setup
    rows, _ = control_rows(b, b.sides[0])
    rows[0]["lane"], rows[1]["lane"] = rows[1]["lane"], rows[0]["lane"]
    with pytest.raises(ValueError, match="Numbering/order conflict"):
        approve(store, b, rows)
    approved = approve(store, b, rows, order=True)
    saved = approved.sides[0].comparison_control
    assert saved["numbering_conflict"] and saved["positions"][0]["number"] == 1 and saved["positions"][0]["lane"] == 2
    assert saved["positions"][1]["number"] == 2 and saved["positions"][1]["lane"] == 1


def test_acknowledgements_stale_revision_and_old_approval_without_control_reject(setup):
    store, b, settings = setup
    rows, _ = control_rows(b, b.sides[0])
    with pytest.raises(ValueError, match="acknowledge"):
        approve_reviewed_control(store, b, b.sides[0].side_id, rows, products_acknowledged=False, coverage_acknowledged=True)
    approved = approve(store, b)
    with pytest.raises(StaleBaselineRevisionError):
        approve(store, b)
    with pytest.raises(ValueError):
        approve(store, approved)
    assert store.load_baseline(b.baseline_id) == approved


def test_legacy_successor_is_explicit_preserves_history_and_reuses_ids(setup):
    store, b, settings = setup
    path = store.root/b.baseline_id/"baseline.json"
    legacy = asdict(b)
    legacy["status"] = "approved"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    original = path.read_bytes()
    old = store.load_baseline(b.baseline_id)
    with pytest.raises(ValueError, match="successor"):
        approved_context(store, old.baseline_id, old.sides[0].side_id)
    inspections = InspectionStorage(store)
    historical = dict(batch_id="history", baseline_id=old.baseline_id, side_id=old.sides[0].side_id, created_at="earlier", items=[])
    inspections.write(historical)
    successor = successor_draft(store, old)
    assert successor.status == "draft" and successor.baseline_id != old.baseline_id
    assert successor.predecessor["baseline_id"] == old.baseline_id
    assert successor.sides[0].regions == old.sides[0].regions and successor.products == old.products
    assert path.read_bytes() == original and inspections.load("history") == historical
    successor = approve(store, successor)
    assert successor.status == "approved" and path.read_bytes() == original


def test_neutral_payload_backend_control_and_diagnostics(setup):
    store, b, settings = setup
    approved = approve(store, b)
    side = approved.sides[0]
    provider = SimpleNamespace(provider_id="neutral-stub", execution_kind="mock")
    captured = []
    def compare(request):
        captured.append(request)
        expected = {e["number"]: e for e in side.comparison_control["positions"]}
        assert not hasattr(request.positions[0], "name") and not hasattr(request.positions[0], "variants")
        observed = [PositionObservation(p.number, expected[p.number]["name"], {k: expected[p.number]["variants"][k] for k in p.required_attributes}, "observed") for p in request.positions]
        if len(captured) == 1:
            observed[17] = replace(observed[17], identity=expected[22]["name"])
            observed[21] = replace(observed[21], identity=expected[18]["name"])
        return localized_evidence(request.positions, ObservedComparison("established", tuple(observed)))
    provider.compare = compare
    inspections = InspectionStorage(store)
    plan = plan_batch(inspections, approved.baseline_id, side.side_id, [("swap.png", image_bytes("red")), ("clean.png", image_bytes("blue"))], settings, provider)
    request = plan.requests[0]
    prompt = comparison_prompt(request)
    assert all(p.name not in prompt for p in approved.products)
    assert "$25" not in prompt and "EXPECTED_PROMO_VALUE_SENTINEL" not in prompt
    context = json.loads(prompt.rsplit("\n", 1)[1])
    assert set(context["positions"][0]) == {"n", "row", "column_in_row", "reference_xywh", "required_attribute_keys"}
    assert context["positions"][17]["row"] == 5 and context["positions"][21]["row"] == 6
    assert plan.requests[0].production.submitted != plan.requests[1].production.submitted
    batch = create_batch(inspections, plan, settings, provider)
    run_batch(inspections, batch["batch_id"], settings, provider)
    saved = inspections.load(batch["batch_id"])
    assert [i["status"] for i in saved["items"]] == ["mismatch", "match"]
    assert {e["position_id"] for e in saved["items"][0]["response"]["exceptions"]} == {"stable-18", "stable-22"}
    assert saved["items"][0]["mismatched_count"] == 2
    for item in saved["items"]:
        assert item["response"]["provider_correspondence"] == "established"
        assert item["response"]["backend_validation"]["saved_layout_valid"]
        assert len(item["submitted_image_fingerprint"]) == 64 and len(item["neutral_request_context_hash"]) == 64
    assert saved["control_fingerprint"] == side.comparison_control["fingerprint"]
    assert request_allowance(request, settings)["required_observation_token_floor"] < settings.output_cap
    oversized = replace(request, positions=tuple(replace(p, number=n+1, position_id=f"slot-{n}", group=1, lane=n+1) for n, p in enumerate(list(request.positions)*6)))
    with pytest.raises(InspectionUnavailable, match="output capacity"):
        request_allowance(oversized, settings)
    changed = replace(request, control_fingerprint="a"*64)
    assert inspection_key(changed, provider) != inspection_key(request, provider)


def test_multiple_sides_review_then_atomic_approval(tmp_path):
    store, b = make_draft(tmp_path, row_lengths=(2,), sides=2)
    first, second = b.sides
    rows, _ = control_rows(b, first)
    b = save_reviewed_side(store, b, first.side_id, rows, products_acknowledged=True, coverage_acknowledged=True)
    rows, _ = control_rows(b, next(s for s in b.sides if s.side_id == second.side_id))
    b = approve_reviewed_control(store, b, second.side_id, rows, products_acknowledged=True, coverage_acknowledged=True)
    assert b.status == "approved" and all(validate_control(b, s) for s in b.sides)


def test_static_terminal_dispatch_and_single_transition_rerun(monkeypatch):
    from display_compliance import inspection_page as page
    terminal = dict(status="completed", items=[dict(status="match")], worker_state="idle")
    active = dict(status="running", items=[dict(status="processing")], worker_state="active")
    assert not polling_active(terminal) and polling_active(active)
    assert not polling_active({**active, "worker_deadline": (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()})
    # Exercise the undecorated timed fragment's terminal path: exactly one full
    # rerun, after which the outer dispatcher chooses the static renderer.
    calls = []
    class Rerun(Exception): pass
    def rerun():
        calls.append("full_rerun")
        raise Rerun()
    monkeypatch.setattr(page.st, "rerun", rerun)
    store = SimpleNamespace(load=lambda bid: terminal, root=__import__('pathlib').Path("."))
    with pytest.raises(Rerun):
        page._poll_batch.__wrapped__(store, "b", None)
    assert calls == ["full_rerun"]


def test_duplicate_worker_start_and_idle_exports_do_not_repeat_work(setup, monkeypatch):
    from display_compliance import inspection_page as page
    store, b, settings = setup
    approved = approve(store, b)
    provider = SimpleNamespace(provider_id="worker-stub", execution_kind="mock")
    provider.compare = lambda request: localized_evidence(request.positions, ObservedComparison("established", tuple(PositionObservation(p.number, f"EXPECTED_PRODUCT_SENTINEL_{p.number}", {"denomination": "$25"}, "observed") for p in request.positions)))
    inspections = InspectionStorage(store)
    plan = plan_batch(inspections, approved.baseline_id, approved.sides[0].side_id, [("test.png", image_bytes("blue"))], settings, provider)
    batch = create_batch(inspections, plan, settings, provider)
    threads = []
    class DeferredThread:
        def __init__(self, target, **kwargs): self.target = target
        def start(self): threads.append(self)
    # Replace only the page's thread factory, not Python's global Thread class.
    monkeypatch.setattr(page, "threading", SimpleNamespace(Thread=DeferredThread))
    assert page._start(inspections, batch["batch_id"], settings, provider)
    assert page._start(inspections, batch["batch_id"], settings, provider) is False
    assert len(threads) == 1 and polling_active(inspections.load(batch["batch_id"]))
    threads[0].target()
    saved = inspections.load(batch["batch_id"])
    assert not polling_active(saved) and saved["status"] == "completed"
    assert [e["event"] for e in saved["lifecycle"]].count("worker_started") == 1
    assert [e["event"] for e in saved["lifecycle"]].count("worker_finished") == 1
    count = []
    original = page.export_diagnostics
    def export(batch): count.append(True); return original(batch)
    monkeypatch.setattr(page, "export_diagnostics", export)
    page._cached_exports.clear()
    serialized = json.dumps(saved, sort_keys=True)
    page._cached_exports(serialized)
    page._cached_exports(serialized)
    assert len(count) == 1
    assert inspections.load(batch["batch_id"]) == saved


def test_primary_page_approval_does_not_require_confirmation_saves(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page
    store, b, settings = setup
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    context = f"{b.baseline_id}_{b.revision}_{b.sides[0].side_id}"
    assert not app.exception and not any(p.confirmed for p in b.products)
    assert all(widget.key != f"control_order_{context}" for widget in app.checkbox)
    app.checkbox(key=f"control_products_{context}").check().run()
    app.checkbox(key=f"control_coverage_{context}").check().run()
    assert not app.button(key=f"control_approve_{context}").disabled
    app.button(key=f"control_approve_{context}").click().run()
    assert not app.exception
    saved = store.load_baseline(b.baseline_id)
    assert saved.status == "approved" and saved.revision == b.revision+1
    assert all(p.confirmed for p in saved.products)
    assert validate_control(saved, saved.sides[0])


def test_completed_ui_mounts_no_timer_and_reopening_writes_nothing(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page, inspection_page
    store, b, settings = setup
    approved = approve(store, b)
    provider = SimpleNamespace(provider_id="idle-stub", execution_kind="mock")
    calls = []
    def compare(request):
        calls.append(request)
        return localized_evidence(request.positions, ObservedComparison("established", tuple(PositionObservation(p.number, f"EXPECTED_PRODUCT_SENTINEL_{p.number}", {"denomination": "$25"}, "observed") for p in request.positions)))
    provider.compare = compare
    inspections = InspectionStorage(store)
    plan = plan_batch(inspections, approved.baseline_id, approved.sides[0].side_id, [("test.png", image_bytes("blue"))], settings, provider)
    batch = create_batch(inspections, plan, settings, provider)
    run_batch(inspections, batch["batch_id"], settings, provider)
    original = (inspections.directory(batch["batch_id"])/"batch.json").read_bytes()
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    monkeypatch.setattr(inspection_page.InspectionSettings, "from_server", lambda secrets: settings)
    forbidden = lambda *args, **kwargs: pytest.fail("Idle result view mounted a timer or started a provider worker")
    monkeypatch.setattr(inspection_page, "_poll_batch", forbidden)
    monkeypatch.setattr(inspection_page, "_start", forbidden)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(approved.baseline_id).run()
    app.selectbox(key=f"inspection_side_{approved.baseline_id}").select(approved.sides[0].side_id).run()
    assert not app.exception
    app.run()
    assert not app.exception and len(calls) == 1
    app.checkbox(key=f"inspection_regions_{batch['batch_id']}_{batch['items'][0]['upload_id']}").check().run()
    assert not app.exception and len(calls) == 1
    assert (inspections.directory(batch["batch_id"])/"batch.json").read_bytes() == original
    assert len(app.get("download_button")) >= 2


def test_successor_page_reuses_saved_map_without_generation(setup, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page
    store, b, settings = setup
    path = store.root/b.baseline_id/"baseline.json"
    old = asdict(b)
    old["status"] = "approved"
    path.write_text(json.dumps(old), encoding="utf-8")
    before = path.read_bytes()
    monkeypatch.setattr(page, "LocalBaselineStorage", lambda: store)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()", default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(b.baseline_id).run()
    app.button(key=f"control_successor_{b.baseline_id}_{b.sides[0].side_id}").click().run()
    assert not app.exception
    selected = app.selectbox(key="display_compliance_selected_baseline_id").value
    assert selected != b.baseline_id and store.load_baseline(selected).status == "draft"
    assert store.load_baseline(selected).sides[0].regions == b.sides[0].regions and path.read_bytes() == before
