"""False-pass regressions with explicit observed evidence, not real-photo accuracy tests."""
from display_control_helpers import reviewed_structure
from dataclasses import asdict, replace
from io import BytesIO
import base64
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from display_compliance.baseline import ReferenceUpload, prepare_baseline
from display_compliance.comparison import inspect_image
from display_compliance.inspection_evidence import compare_observations, evidence_comparison, layout_context, reviewed_layout
from display_compliance.inspection_models import (
    ExpectedPosition, ComparisonRequest, ComparisonResponse, PositionObservation, ObservedComparison,
    PROMPT_VERSION, SCHEMA_VERSION, CHECKER_VERSION, REFERENCE_MODE,
)
from display_compliance.inspection_provider import InspectionSettings, MODEL, PRICING_VERSION, OpenAIComparisonProvider, comparison_prompt
from display_compliance.inspection_service import (
    prepare_inspection_image, plan_batch, create_batch, run_batch, validated_cached, inspection_key, digest, export_diagnostics,
)
from display_compliance.inspection_storage import InspectionStorage
from display_compliance.storage import LocalBaselineStorage
from display_compliance.models import ProductIdentity, ProductRegion
from display_compliance.lifecycle import confirm_coverage


def image_bytes(color):
    out = BytesIO()
    Image.new("RGB", (400, 600), color).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def positions():
    slots = []
    for n in range(1, 25):
        row, col = divmod(n-1, 4)
        name, variants = f"Service {n}", {"denomination": "$25"}
        if n == 18:
            name, variants = "Fortnite", {"denomination": "$15–$150"}
        elif n == 22:
            name, variants = "Pokémon GO", {"denomination": "$25", "PokéCoins": "3,300"}
        slots.append(ExpectedPosition(f"stable-slot-{n}", n, name, variants, ((col*90+10)/400, (row*90+10)/600, 70/400, 70/600), row+1, col+1))
    return tuple(slots)


def clean_observations(positions):
    # Stub fixture explicitly supplies observed evidence; production scoring
    # never fills missing observations from expected values.
    return ObservedComparison("established", tuple(PositionObservation(p.number, p.name, dict(p.variants), "observed") for p in positions))


def swapped_observations(positions):
    evidence = clean_observations(positions)
    obs = list(evidence.observations)
    obs[17] = replace(obs[17], identity=obs[21].identity, variants=dict(obs[21].variants))
    obs[21] = replace(obs[21], identity=evidence.observations[17].identity, variants=dict(evidence.observations[17].variants))
    return replace(evidence, observations=tuple(obs))


def test_live_reported_swap_has_two_deterministic_discrepancies(positions):
    result = compare_observations(positions, swapped_observations(positions))
    assert result.outcome == "mismatch"
    assert {e.position_id for e in result.exceptions} == {"stable-slot-18", "stable-slot-22"}
    assert result.observations[17].identity == "Pokémon GO"
    assert result.observations[21].identity == "Fortnite"
    assert all(e.kind == "wrong_product" for e in result.exceptions)
    assert compare_observations(positions, clean_observations(positions)).outcome == "match"


def test_all_products_present_elsewhere_is_not_a_match(positions):
    observed = clean_observations(positions)
    shifted = tuple(replace(o, identity=positions[(i+1) % 24].name, variants=dict(positions[(i+1) % 24].variants)) for i, o in enumerate(observed.observations))
    result = compare_observations(positions, replace(observed, observations=shifted))
    assert result.outcome == "mismatch" and len(result.exceptions) == 24


def test_regular_geometry_provides_18_and_22_addresses_without_fixed_grid(positions):
    layout = layout_context(positions)
    assert layout["kind"] == "regular_grid" and layout["row_count"] == 6
    assert layout["columns_per_row"] == [4]*6
    assert layout["addresses"][18] == dict(row=5, column_in_row=2)
    assert layout["addresses"][22] == dict(row=6, column_in_row=2)
    irregular_rows = tuple(p for p in positions if p.number in (1, 2, 5, 6, 7))
    varying = layout_context(irregular_rows)
    assert varying["kind"] == "row_lanes" and varying["columns_per_row"] == [2, 3]
    assert [p.number for p in irregular_rows] == [1, 2, 5, 6, 7]


def test_reviewed_layout_rejects_empty_positions():
    layout = reviewed_layout(())
    assert layout["requires_review"]
    assert layout["rows"] == [] and layout["addresses"] == {}
    assert layout["reasons"] == ["Saved structural assignments are empty"]


@pytest.mark.parametrize(
    "positions,reason",
    [
        (
            (
                ExpectedPosition("first", 1, "A", {}, (.1, .1, .2, .2), 1, 1),
                ExpectedPosition("duplicate-number", 1, "B", {}, (.3, .1, .2, .2), 1, 2),
            ),
            "Missing/duplicate saved position number",
        ),
        (
            (
                ExpectedPosition("first", 1, "A", {}, (.1, .1, .2, .2), 1, 1),
                ExpectedPosition("duplicate-address", 2, "B", {}, (.3, .1, .2, .2), 1, 1),
            ),
            "Missing/duplicate saved structural assignment",
        ),
        (
            (
                ExpectedPosition("first", 1, "A", {}, (.1, .1, .2, .2), 1, 1),
                ExpectedPosition("skipped-group", 2, "B", {}, (.3, .1, .2, .2), 3, 1),
            ),
            "Saved groups must be contiguous starting at 1",
        ),
        (
            (
                ExpectedPosition("first", 1, "A", {}, (.1, .1, .2, .2), 1, 1),
                ExpectedPosition("skipped-lane", 2, "B", {}, (.3, .1, .2, .2), 1, 3),
            ),
            "Group 1: saved lanes must be contiguous starting at 1",
        ),
    ],
)
def test_reviewed_layout_rejects_invalid_saved_assignments(positions, reason):
    layout = reviewed_layout(positions)
    assert layout["requires_review"]
    assert layout["rows"] == [] and layout["addresses"] == {}
    assert layout["reasons"] == [reason]


def test_reviewed_layout_keeps_unequal_rows_and_preserved_position_numbers():
    positions = (
        ExpectedPosition("second-row", 7, "C", {}, (.1, .8, .2, .1), 2, 1),
        ExpectedPosition("first-row-right", 2, "B", {}, (.8, .1, .1, .2), 1, 2),
        ExpectedPosition("first-row-left", 5, "A", {}, (.1, .1, .2, .2), 1, 1),
    )

    layout = reviewed_layout(positions)

    assert layout["kind"] == "reviewed_groups"
    assert not layout["requires_review"]
    assert layout["rows"] == [[5, 2], [7]]
    assert layout["row_count"] == 2
    assert layout["columns_per_row"] == [2, 1]
    assert layout["addresses"] == {
        7: {"row": 2, "column_in_row": 1},
        2: {"row": 1, "column_in_row": 2},
        5: {"row": 1, "column_in_row": 1},
    }


def test_ambiguous_layout_or_correspondence_prevents_pass(positions):
    overlapping = (replace(positions[0], reference_box=(.1, .1, .2, .2)), replace(positions[1], reference_box=(.2, .2, .2, .2)))
    assert layout_context(overlapping)["requires_review"]
    assert compare_observations(tuple(replace(p, group=0, lane=0) for p in overlapping), clean_observations(overlapping)).outcome == "needs_review"
    for correspondence in ("uncertain", "unavailable"):
        result = compare_observations(positions, replace(clean_observations(positions), correspondence=correspondence))
        assert result.outcome == "needs_review" and len(result.unresolved) == 24


@pytest.mark.parametrize("expected,observed", [
    ("$25", "$50"), ("4", "8"), ("AA", "AAA"), ("Holiday", "Everyday"),
])
def test_material_variants_remain_discrepancies(expected, observed):
    p = ExpectedPosition("stable", 1, "Same brand", {"required_variant": expected}, (.1, .1, .2, .2), 1, 1)
    evidence = ObservedComparison("established", (PositionObservation(1, "Same brand", {"required_variant": observed}, "observed"),))
    assert compare_observations((p,), evidence).exceptions[0].kind == "wrong_product"


@pytest.mark.parametrize("expected,observed", [
    ("  Same   BRAND ", "same brand"), ("$25", " USD 25.00 "), ("$15–$150", "USD 15 to USD 150"), ("3,300 PokéCoins", "3300 pokécoins"),
])
def test_only_safe_formatting_equivalence_passes(expected, observed):
    assert evidence_comparison(expected, observed) == "equal"


def test_missing_variant_unsupported_equivalence_and_partial_conflicts(positions):
    evidence = clean_observations(positions)
    obs = list(evidence.observations)
    obs[21] = replace(obs[21], variants={"denomination": "$25"})
    result = compare_observations(positions, replace(evidence, observations=tuple(obs)))
    assert result.outcome == "needs_review" and result.unresolved == ("stable-slot-22",)
    obs[17] = replace(obs[17], variants={"denomination": "$50"})
    result = compare_observations(positions, replace(evidence, observations=tuple(obs)))
    assert result.outcome == "mismatch" and result.unresolved == ("stable-slot-22",)
    assert evidence_comparison("Brand A gift card", "Gift card Brand A") == "review"
    assert evidence_comparison("$25", "25") == "review"


@pytest.mark.parametrize("mutation", [
    lambda obs: obs[:-1],
    lambda obs: obs[:-1]+(obs[0],),
    lambda obs: obs[:-1]+(replace(obs[-1], number=99),),
    lambda obs: (replace(obs[0], number=True),)+obs[1:],
    lambda obs: (replace(obs[0], state="match"),)+obs[1:],
    lambda obs: (replace(obs[0], identity=None),)+obs[1:],
    lambda obs: (replace(obs[0], state="empty"),)+obs[1:],
    lambda obs: (replace(obs[0], variants={"denomination": 25}),)+obs[1:],
    lambda obs: (replace(obs[0], variants={"Pack_Count": "4", "pack count": "8"}),)+obs[1:],
])
def test_missing_duplicate_unknown_and_inconsistent_observations_never_pass(positions, mutation):
    evidence = clean_observations(positions)
    with pytest.raises(ValueError):
        compare_observations(positions, replace(evidence, observations=mutation(evidence.observations)))


def test_old_all_checked_shortcut_cannot_parse_or_reach_a_pass(positions):
    old = dict(outcome="match", coverage="complete", correspondence="established", checked=[p.position_id for p in positions], unresolved=[], exceptions=[])
    with pytest.raises(ValueError, match="observed evidence"):
        ObservedComparison.from_json(json.dumps(old))
    request = ComparisonRequest("b", 4, "f"*64, "front", positions, (400, 600), prepare_inspection_image(image_bytes("red"), 1536), {}, control_fingerprint="c"*64)
    provider = SimpleNamespace(compare=lambda request: ComparisonResponse("match", "complete", "established", tuple(p.position_id for p in positions), (), ()))
    with pytest.raises(ValueError, match="observed evidence"):
        inspect_image(request=request, provider=provider)


def test_pair_wire_payload_saved_evidence_cache_invalidation_and_no_generation(tmp_path, monkeypatch, positions):
    from display_compliance import automatic_mapping, lifecycle
    settings = InspectionSettings(enabled=True, api_key="stub-only", model=MODEL, pricing_version=PRICING_VERSION)
    baselines = LocalBaselineStorage(tmp_path)
    prepared = prepare_baseline(name="24-position regression", category="gift_cards", uploads=[ReferenceUpload("Front", "synthetic-software-test.png", image_bytes("white"))])
    b = prepared.baseline
    baselines.save_prepared_baseline(b, prepared.reference_images)
    sid = b.sides[0].side_id
    regions, products = [], []
    for p in positions:
        row, col = divmod(p.number-1, 4)
        pid = f"product-{p.number}"
        regions.append(ProductRegion(p.position_id, (col*90+10, row*90+10, 70, 70), expected_product_id=pid))
        products.append(ProductIdentity(pid, p.name, p.variants, "manual", True, sid, p.position_id))
    b = baselines.save_draft_update(replace(b, revision=2, products=products, sides=[replace(b.sides[0], regions=regions)]), expected_revision=1)
    b = confirm_coverage(baselines, b, sid)
    b = reviewed_structure(baselines, b)
    b = baselines.approve(b.baseline_id, expected_revision=b.revision)
    before = (tmp_path/b.baseline_id/"baseline.json").read_bytes()
    forbidden = lambda *a, **kw: pytest.fail("Inspection read reference imagery or called baseline generation")
    monkeypatch.setattr(baselines, "load_side_reference_image_bytes", forbidden)
    monkeypatch.setattr(automatic_mapping, "generate_placement_map", forbidden)
    monkeypatch.setattr(lifecycle, "recognize_products", forbidden)
    evidence = [swapped_observations(positions), clean_observations(positions)]
    calls, init = [], []
    def respond(**kwargs):
        calls.append(kwargs)
        sample = evidence[len(calls)-1]
        wire = dict(correspondence=sample.correspondence, observations=[dict(number=o.number, identity=o.identity,
            variants=[dict(key=k, value=v) for k, v in o.variants.items()], state=o.state) for o in sample.observations])
        return SimpleNamespace(status="completed", output_text=json.dumps(wire), usage=None)
    def factory(**kwargs):
        init.append(kwargs)
        return SimpleNamespace(responses=SimpleNamespace(create=respond), close=lambda: None)
    provider = OpenAIComparisonProvider(settings, client_factory=factory)
    store = InspectionStorage(baselines)
    uploads = [("IMG_5839.jpg", image_bytes("red")), ("IMG_5849.jpg", image_bytes("blue"))]
    plan = plan_batch(store, b.baseline_id, sid, uploads, settings, provider)
    batch = create_batch(store, plan, settings, provider)
    run_batch(store, batch["batch_id"], settings, provider)
    saved = store.load(batch["batch_id"])
    assert [item["status"] for item in saved["items"]] == ["mismatch", "match"]
    assert {e["position_id"] for e in saved["items"][0]["response"]["exceptions"]} == {"stable-slot-18", "stable-slot-22"}
    assert saved["items"][0]["response"]["observations"][17]["identity"] == "Pokémon GO"
    assert saved["layout"]["addresses"]["18"] == dict(row=5, column_in_row=2)
    assert len(calls) == 2 and all(kw["max_retries"] == 0 for kw in init)
    sent = []
    for call in calls:
        assert call["model"] == MODEL and call["reasoning"] == {"effort": "none"} and call["max_output_tokens"] == 4000
        content = call["input"][0]["content"]
        images = [part for part in content if part["type"] == "input_image"]
        assert len(images) == 1 and images[0]["detail"] == "high"
        sent.append(base64.b64decode(images[0]["image_url"].split(",", 1)[1]))
        context = json.loads(content[0]["text"].rsplit("\n", 1)[1])
        assert context["positions"][17]["row"] == 5 and context["positions"][21]["row"] == 6
    assert sent[0] != sent[1]
    assert sent == [request.production.submitted for request in plan.requests]
    assert (tmp_path/b.baseline_id/"baseline.json").read_bytes() == before
    exported, csv = export_diagnostics(saved)
    assert "Pokémon GO" in exported and "observations" in csv
    assert plan_batch(store, b.baseline_id, sid, uploads, settings, provider).reuse_count == 2
    # A previous false pass is invalid even if its envelope is moved under a new key.
    key = plan.uploads[0]["cache_key"]
    false_pass = store.cached(key)
    false_pass["status"] = "match"
    false_pass["response"].update(outcome="match", exceptions=[])
    store.cache(key, false_pass)
    assert validated_cached(store, key, positions) is None
    old_config = {**settings.configuration, "prompt_version": "side-structured-map-v2", "schema_version": "exceptions-v1", "configuration_version": "structured-map-inspection-v2"}
    old_key = digest([plan.requests[0].production.fingerprint, plan.baseline_fingerprint, plan.baseline_revision,
        sid, provider.provider_id, provider.execution_kind, old_config, "side-checker-v2", "oriented-rgb-jpeg90-v1", "side-structured-map-v2", "exceptions-v1", REFERENCE_MODE])
    assert key != old_key and PROMPT_VERSION != "side-structured-map-v2" and SCHEMA_VERSION != "exceptions-v1" and CHECKER_VERSION != "side-checker-v2"
