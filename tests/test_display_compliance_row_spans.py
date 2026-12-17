"""Synthetic row-span consistency and exact historical replay; no live AI."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageDraw
import pytest

from display_control_helpers import observation_wire
from display_compliance.inspection_evidence import compare_observations
from display_compliance.inspection_models import ComparisonRequest, ObservedComparison, ExpectedPosition, PositionObservation, CHECKER_VERSION, SCHEMA_VERSION, REFERENCE_MODE, PROMPT_VERSION
from display_compliance.inspection_page import _localization_preview
from display_compliance.inspection_provider import InspectionSettings, MODEL, PRICING_VERSION, comparison_prompt
from display_compliance.inspection_service import prepare_inspection_image, validated_cached
from test_display_compliance_localization import positions, evidence, changed
from test_display_compliance_position_verification import partial_sample, FIXTURE
from test_display_compliance_inspection import photo


def with_span(sample,index,**values):
    spans = deepcopy(list(sample.row_spans))
    spans[index].update(values)
    return replace(sample,row_spans=tuple(spans))


def test_prompt_uncertainty_and_row_region_instructions_preserve_neutral_context(positions):
    settings = InspectionSettings(enabled=True, api_key="stub", model=MODEL, pricing_version=PRICING_VERSION)
    first = replace(positions[0], name="EXPECTED_IDENTITY_SENTINEL", variants={"amount": "EXPECTED_VARIANT_SENTINEL"})
    request_positions = (first,) + positions[1:]
    request = ComparisonRequest(
        "offline", 1, "f"*64, "side", request_positions, (100, 100),
        prepare_inspection_image(photo(), 1536), settings.configuration,
        control_fingerprint="c"*64,
    )
    prompt = comparison_prompt(request)

    assert PROMPT_VERSION == "physical-row-spans-v8"
    assert "correspondence uncertain/unavailable when appropriate." in prompt
    assert "Mark affected locations uncertain/unlocatable." in prompt
    assert "Preserve readable identity/attribute evidence without implying verified positional correspondence." in prompt
    assert "Use observation state unable_to_verify when product evidence itself cannot be read reliably." in prompt
    assert "Bound the row’s front-facing product-slot region from leftmost to rightmost lane" in prompt
    assert "including product faces and vacant slot areas." in prompt
    assert "Exclude headers, side stacks, and neighboring-row products." in prompt
    assert "Allow perspective slope and different row heights." in prompt
    assert "Do not divide the image into equal horizontal bands." in prompt
    assert "EXPECTED_IDENTITY_SENTINEL" not in prompt
    assert "EXPECTED_VARIANT_SENTINEL" not in prompt

    context = json.loads(prompt.rsplit("\n", 1)[1])
    assert context["reference_mode"] == "structured_map_only"
    assert context["positions"][0]["n"] == first.number
    assert context["positions"][0]["row"] == first.group
    assert context["positions"][0]["column_in_row"] == first.lane
    assert "name" not in context["positions"][0]
    assert "variants" not in context["positions"][0]


def test_complete_rows_roundtrip_and_supported_swap_keep_addresses(positions):
    sample = evidence(positions)
    parsed = ObservedComparison.from_json(json.dumps(observation_wire(sample)))
    assert parsed.row_spans == sample.row_spans
    assert compare_observations(positions,parsed).outcome == "match"
    sample = changed(sample,0,identity=positions[1].name)
    sample = changed(sample,1,identity=positions[0].name)
    result = compare_observations(positions,sample)
    assert result.outcome == "mismatch"
    assert {e.position_id for e in result.exceptions} == {positions[0].position_id,positions[1].position_id}
    assert result.row_spans == sample.row_spans


@pytest.mark.parametrize("failure", ["missing","duplicate","unknown","boolean_group","null","partial_null","reversed","degenerate","outside","malformed","visibility","reasons"])
def test_missing_duplicate_or_invalid_row_evidence_never_passes(positions,failure):
    sample = evidence(positions)
    if failure=="missing": sample=replace(sample,row_spans=sample.row_spans[:-1])
    elif failure=="duplicate": sample=replace(sample,row_spans=sample.row_spans+(sample.row_spans[0],))
    elif failure=="unknown": sample=with_span(sample,0,group=99)
    elif failure=="boolean_group": sample=with_span(sample,0,group=True)
    elif failure=="null": sample=with_span(sample,0,top_left=None,top_right=None,bottom_left=None,bottom_right=None,visibility="unlocatable",reasons=["cropped"])
    elif failure=="partial_null": sample=with_span(sample,0,top_left=None)
    elif failure=="reversed": sample=with_span(sample,0,top_left=sample.row_spans[0]["top_right"],top_right=sample.row_spans[0]["top_left"])
    elif failure=="degenerate": sample=with_span(sample,0,bottom_left=sample.row_spans[0]["top_left"],bottom_right=sample.row_spans[0]["top_right"])
    elif failure=="outside": sample=with_span(sample,0,top_left=[-.1,.05])
    elif failure=="malformed": sample=with_span(sample,0,top_left=["bad",.05])
    elif failure=="visibility": sample=with_span(sample,0,visibility="match")
    else: sample=with_span(sample,0,reasons=["made_up"])
    before=deepcopy(sample)
    result=compare_observations(positions,sample)
    assert result.outcome=="needs_review" and not result.checked
    assert result.row_spans==sample.row_spans==before.row_spans


@pytest.mark.parametrize("bad", [float("nan"),float("inf")])
def test_nonfinite_span_cannot_pass(positions,bad):
    with pytest.raises(ValueError):
        compare_observations(positions,with_span(evidence(positions),0,top_left=[bad,.05]))


def test_slot_from_wrong_row_cannot_be_rescued_by_correct_identity(positions):
    sample=changed(evidence(positions),2,box=evidence(positions).observations[0].box)
    result=compare_observations(positions,sample)
    assert result.outcome=="needs_review" and not result.checked
    assert "slot_outside_claimed_row" in result.backend_validation["localization"]["reasons"]


def test_compressed_bottom_span_and_slots_still_require_review(positions):
    sample=evidence(positions)
    sample=with_span(sample,2,top_left=[.05,.949],top_right=[.95,.949],bottom_left=[.05,.95],bottom_right=[.95,.95])
    # Even internally fitting tiny slot boxes cannot establish a compressed row.
    sample=changed(sample,-1,box=(.12,.9491,.7,.0008))
    result=compare_observations(positions,sample)
    assert result.outcome=="needs_review" and not result.checked
    assert "compressed_row_span" in result.backend_validation["localization"]["reasons"]


def test_competing_row_spans_and_nested_slots_remain_unverified(positions):
    sample=evidence(positions)
    same=dict(sample.row_spans[0],group=2)
    rows=list(sample.row_spans);rows[1]=same
    result=compare_observations(positions,replace(sample,row_spans=tuple(rows)))
    assert "competing_row_spans" in result.backend_validation["localization"]["reasons"]
    assert not result.checked
    x,y,w,h=sample.observations[0].box
    result=compare_observations(positions,changed(sample,2,box=(x+.01,y+.01,w-.02,h-.02)))
    assert "competing_slot_assignments" in result.backend_validation["localization"]["reasons"]
    assert not result.checked


def test_partial_overlap_and_unequal_rows_remain_supported(positions):
    sample=evidence(positions)
    sample=with_span(sample,0,bottom_left=[.05,.37],bottom_right=[.95,.37])
    sample=with_span(sample,1,top_left=[.05,.33],top_right=[.95,.33])
    assert compare_observations(positions,sample).outcome=="match"
    assert [sum(p.group==g for p in positions) for g in (1,2,3)]==[2,3,1]


def test_safe_partial_mismatch_retains_row_span_support(positions):
    sample=changed(partial_sample(positions),0,identity="Unexpected chocolate")
    result=compare_observations(positions,sample)
    assert result.outcome=="mismatch" and result.coverage=="incomplete"
    assert result.row_spans==sample.row_spans
    for pid in result.checked:
        assert "row_span_support" in result.backend_validation["localization"]["positions"][pid]["checks"]


@pytest.mark.parametrize("index", [0,1])
def test_historical_crop_failures_have_no_invented_row_spans(index):
    data=json.loads(FIXTURE.read_text(encoding="utf-8"));item=data["items"][index]
    assert "row_spans" not in item
    p=tuple(ExpectedPosition(**dict(x,reference_box=tuple(x["reference_box"]))) for x in data["expected_positions"])
    sample=ObservedComparison(item["provider_correspondence"],tuple(PositionObservation(**o) for o in item["observations"]),localization=item["localization"])
    result=compare_observations(p,sample)
    assert not result.checked and result.outcome=="needs_review" and result.row_spans==()
    assert "missing_row_spans" in result.backend_validation["localization"]["reasons"]
    assert result.observations==sample.observations


def test_current_cache_revalidates_rows_and_old_contracts_are_rejected(positions):
    result=compare_observations(positions,evidence(positions));key="b"*64
    cache=json.loads(json.dumps(dict(cache_key=key,reference_mode=REFERENCE_MODE,schema_version=SCHEMA_VERSION,checker_version=CHECKER_VERSION,status=result.outcome,response=asdict(result))))
    store=SimpleNamespace(cached=lambda k:cache)
    assert validated_cached(store,key,positions)==cache
    original=deepcopy(cache)
    cache["response"]["row_spans"][1]={**cache["response"]["row_spans"][0],"group":2}
    assert validated_cached(store,key,positions) is None
    cache.clear();cache.update(deepcopy(original));cache["response"].pop("row_spans")
    assert validated_cached(store,key,positions) is None
    cache.clear();cache.update(deepcopy(original));cache["schema_version"]="localized-observations-v3"
    assert validated_cached(store,key,positions) is None


def test_optional_overlay_draws_raw_group_spans_without_repair(tmp_path,positions,monkeypatch):
    path=tmp_path/"production.png";Image.new("RGB",(400,800),"white").save(path)
    sample=evidence(positions);raw=asdict(sample);before=deepcopy(raw)
    actual_draw=ImageDraw.Draw;draws=[]
    def recorder(image):
        draw=Mock(wraps=actual_draw(image));draws.append(draw);return draw
    monkeypatch.setattr(ImageDraw,"Draw",recorder)
    preview=_localization_preview(path,raw)
    labels=[call.args[1] for call in draws[0].text.call_args_list]
    assert all(any(label.startswith(f"Group {g}:") for label in labels) for g in (1,2,3))
    assert len([call for call in draws[0].line.call_args_list if call.kwargs["fill"]=="green"])==3
    assert preview.size==(400,800) and raw==before


def test_live_control_capacity_and_row_overflow_fail_before_client():
    from display_compliance.inspection_models import ComparisonRequest
    from display_compliance.inspection_provider import InspectionSettings,InspectionUnavailable,OpenAIComparisonProvider,MODEL,PRICING_VERSION,request_allowance
    from display_compliance.inspection_service import prepare_inspection_image
    from test_display_compliance_inspection import photo
    recorded=json.loads(FIXTURE.read_text(encoding="utf-8"))
    p=tuple(ExpectedPosition(**dict(x,reference_box=tuple(x["reference_box"]))) for x in recorded["expected_positions"])
    settings=InspectionSettings(enabled=True,api_key="stub",model=MODEL,pricing_version=PRICING_VERSION)
    request=ComparisonRequest("offline",1,"f"*64,"side",p,(400,600),prepare_inspection_image(photo(),1536),settings.configuration,control_fingerprint="c"*64)
    allowance=request_allowance(request,settings)
    assert allowance["required_row_count"]==6 and allowance["row_span_token_estimate"]==576
    assert allowance["required_observation_token_floor"]==3888 < settings.output_cap==4000
    oversized=replace(request,positions=tuple(replace(slot,group=n+1,lane=1) for n,slot in enumerate(p)))
    clients=[]
    provider=OpenAIComparisonProvider(settings,client_factory=lambda **kwargs:clients.append(kwargs))
    with pytest.raises(InspectionUnavailable,match="output capacity"):
        provider.compare(oversized.neutral())
    assert not clients
