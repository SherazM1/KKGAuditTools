"""Crop experiment preparation with explicit crops and SDK stubs, never live AI."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image, ImageChops, ImageDraw
import pytest

from display_control_helpers import observation_wire
from display_compliance import inspection_page as ui
from display_compliance.inspection_provider import OpenAIComparisonProvider, comparison_prompt
from display_compliance.inspection_service import approved_context, prepare_inspection_image, plan_batch, create_batch, run_batch
from test_display_compliance_inspection import setup, Stub, photo


@pytest.mark.parametrize("size,bounds", [((1800,2400),(300,200,1400,2200)),
                                       ((2400,1800),(200,300,2200,1400)),
                                       ((401,199),(10,10,390,180))])
def test_manual_crop_preserves_pixels_and_aspect_through_persistence(size,bounds):
    source = Image.new("RGB",size,"white")
    ImageDraw.Draw(source).rectangle((50,50,size[0]-50,size[1]-50),fill="blue")
    crop = source.crop(bounds)  # Explicit manually chosen bounds, not runtime detection.
    upload = BytesIO()
    crop.save(upload,"PNG")
    prepared = prepare_inspection_image(upload.getvalue(),1536)
    reconstructed = prepare_inspection_image(prepared.normalized,1536)
    with Image.open(BytesIO(prepared.normalized)) as normalized:
        assert ImageChops.difference(normalized,crop).getbbox() is None
        assert normalized.size == crop.size
    assert prepared.submitted == reconstructed.submitted
    assert prepared.original_size == crop.size
    w,h = prepared.submitted_size
    # Only integer thumbnail rounding is allowed, not stretching or forced reference framing.
    assert abs(w-h*crop.width/crop.height) <= 1
    assert max(w,h) <= 1536


def test_crops_separate_from_full_photo_cache_keep_neutral_control_and_one_image(setup):
    store,baseline,settings = setup
    positions = approved_context(store.baselines,baseline.baseline_id,baseline.sides[0].side_id)[2]
    wire = observation_wire(Stub().compare(SimpleNamespace(positions=positions)))
    calls,initializations = [],[]
    def factory(**kwargs):
        initializations.append(kwargs)
        def respond(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(status="completed",output_text=json.dumps(wire),
                usage=SimpleNamespace(input_tokens=1000,output_tokens=100,input_tokens_details=SimpleNamespace(cached_tokens=0)))
        return SimpleNamespace(responses=SimpleNamespace(create=respond),close=lambda:None)
    provider = OpenAIComparisonProvider(settings,client_factory=factory)
    full = [(f"{color}.png",photo(color,(600,900))) for color in ("red","blue")]
    original = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,full,settings,provider)
    batch = create_batch(store,original,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    cropped = []
    for name,data in full:
        with Image.open(BytesIO(data)) as image:
            output = BytesIO()
            image.crop((80,90,520,810)).save(output,"PNG")
            cropped.append((name,output.getvalue()))  # Same filenames cannot defeat content identity.
    plan = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,cropped,settings,provider)
    assert plan.reuse_count == 0
    assert plan.projected_microusd == original.projected_microusd
    for previous,current in zip(original.requests,plan.requests):
        assert previous.production.fingerprint != current.production.fingerprint
        assert previous.neutral().positions == current.neutral().positions
        assert comparison_prompt(previous) == comparison_prompt(current)
        assert previous.configuration == current.configuration == settings.configuration
    assert {p["cache_key"] for p in plan.uploads}.isdisjoint(p["cache_key"] for p in original.uploads)
    batch = create_batch(store,plan,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    assert len(calls) == 4  # Two full-photo stub requests, then exactly two fresh crop requests.
    for call,request in zip(calls,list(original.requests)+list(plan.requests)):
        images = [p for p in call["input"][0]["content"] if p["type"] == "input_image"]
        assert len(images) == 1
        assert base64.b64decode(images[0]["image_url"].split(",",1)[1]) == request.production.submitted
        assert call["max_output_tokens"] == settings.output_cap and call["reasoning"] == {"effort":"none"}
    assert all(i["max_retries"] == 0 and i["timeout"] == settings.timeout for i in initializations)
    saved = store.load(batch["batch_id"])
    for item,request in zip(saved["items"],plan.requests):
        assert item["submitted_dimensions"] == list(request.production.submitted_size)
        assert item["image_fingerprint"] == request.production.fingerprint
        assert len(item["submitted_image_fingerprint"]) == 64
        assert item["request_count"] == 1 and item["usage"]["input"] == 1000
        assert item["provider_seconds"] >= 0 and item["duration_seconds"] >= 0
        assert item["estimated_cost_microusd"] is not None
    assert plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,cropped,settings,provider).reuse_count == 2
    assert store.baselines.load_baseline(baseline.baseline_id) == baseline


def test_crop_overlay_coordinates_and_invalid_visibility_preserve_raw_evidence(tmp_path,monkeypatch):
    path = tmp_path/"crop.png"
    Image.new("RGB",(400,800),"white").save(path)
    evidence = dict(observations=[dict(number=1,box=[.1,.2,.3,.4]),
                                 dict(number=2,box=[-.1,.8,.4,.4]),
                                 dict(number=3,box=[1.2,.1,.1,.1]),
                                 dict(number=4,box=[.1,.2,-.1,.2]),
                                 dict(number=5,box=["bad"]),dict(number=6,box=None)])
    before = deepcopy(evidence)
    original_draw = ImageDraw.Draw
    draws = []
    def recorder(image):
        draw = Mock(wraps=original_draw(image))
        draws.append(draw)
        return draw
    monkeypatch.setattr(ImageDraw,"Draw",recorder)
    preview = ui._localization_preview(path,evidence)
    draw = draws[0]
    assert preview.size == (400,800)
    rectangles = draw.rectangle.call_args_list
    assert rectangles[0].args[0] == pytest.approx((40,160,160,480))
    assert rectangles[0].kwargs["outline"] == "red"
    assert rectangles[1].args[0] == pytest.approx((0,640,120,800))
    assert rectangles[1].kwargs["outline"] == "orange"
    assert len(rectangles) == 2  # Entirely outside/malformed boxes have labelled legends, no fake geometry.
    assert preview.getpixel((60,480)) == (255,0,0)
    assert preview.getpixel((1,700)) == (255,165,0)
    labels = [call.args[1] for call in draw.text.call_args_list]
    assert any("2 INVALID (clipped preview)" == label for label in labels)
    for number in (2,3,4,5):
        assert any(label.startswith(f"{number}: INVALID") for label in labels)
    assert evidence == before
    assert ui._box_diagnostic(evidence["observations"][0]["box"]) == "In bounds"
    assert ui._box_diagnostic([float("nan"),0,.1,.1]).startswith("INVALID")
    assert ui._box_diagnostic(None) == "Missing localization"


def test_diagnostics_table_labels_invalid_coordinates_without_worker_or_rewrite(setup,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from display_compliance import page
    store,baseline,settings = setup
    provider = Stub()
    plan = plan_batch(store,baseline.baseline_id,baseline.sides[0].side_id,[("crop.png",photo())],settings,provider)
    batch = create_batch(store,plan,settings,provider)
    run_batch(store,batch["batch_id"],settings,provider)
    saved = store.load(batch["batch_id"])
    saved["items"][0]["response"]["observations"][0]["box"] = [.1,.985,.2,.1]
    store.write(saved)
    original = (store.directory(batch["batch_id"])/"batch.json").read_bytes()
    monkeypatch.setattr(page,"LocalBaselineStorage",lambda:store.baselines)
    monkeypatch.setattr(ui.InspectionSettings,"from_server",lambda secrets:settings)
    def forbidden(*args,**kwargs):
        pytest.fail("Diagnostic access started worker/polling")
    monkeypatch.setattr(ui,"_start",forbidden)
    monkeypatch.setattr(ui,"_poll_batch",forbidden)
    app = AppTest.from_string("from display_compliance.page import render_display_compliance_view\nrender_display_compliance_view()",default_timeout=30).run()
    app.selectbox(key="display_compliance_selected_baseline_id").select(baseline.baseline_id).run()
    app.selectbox(key=f"inspection_side_{baseline.baseline_id}").select(baseline.sides[0].side_id).run()
    app.checkbox(key=f"inspection_regions_{batch['batch_id']}_{saved['items'][0]['upload_id']}").check().run()
    assert not app.exception
    frames = [frame.value for frame in app.dataframe if "Coordinates" in frame.value.columns]
    assert len(frames) == 1 and "INVALID: out of bounds" in frames[0]["Coordinates"].values
    assert str([.1,.985,.2,.1]) in frames[0]["Box"].values
    assert (store.directory(batch["batch_id"])/"batch.json").read_bytes() == original
