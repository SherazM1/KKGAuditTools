"""Approved-side inspection UI; only explicit Check Images starts paid work."""
import threading
import json
import logging
from datetime import datetime, timezone, timedelta

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from .inspection_provider import InspectionSettings, OpenAIComparisonProvider
from .inspection_storage import InspectionStorage
from .inspection_service import plan_batch, create_batch, run_batch, stop_batch, resume_batch, batch_summary, export_diagnostics, polling_active, batch_work_active, lifecycle_event, lease_valid

logger = logging.getLogger(__name__)
_workers = set()
_worker_guard = threading.Lock()


def _box_diagnostic(box):
    """Describe returned coordinates without repairing evidence or scoring it."""
    from .inspection_localization import _numbers
    if box is None:
        return "Missing localization"
    if not _numbers(box, 4):
        return "INVALID: malformed/nonfinite xywh"
    x, y, w, h = box
    if min(w, h) <= 0:
        return "INVALID: non-positive width/height"
    if min(x, y) < 0 or x+w > 1 or y+h > 1:
        return "INVALID: out of bounds"
    return "In bounds"


def _localization_preview(path, evidence):
    """Local diagnostic overlay only; never used for scoring or sent to AI."""
    from PIL import Image, ImageDraw
    from .inspection_localization import _numbers
    with Image.open(path) as source:
        preview = source.convert("RGB")
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    localization = evidence.get("localization")
    boundary = localization.get("boundary") if isinstance(localization, dict) else None
    if isinstance(boundary, (list, tuple)) and len(boundary) == 4 and all(_numbers(p, 2) and min(p) >= 0 and max(p) <= 1 for p in boundary):
        draw.line([(x*width, y*height) for x,y in [*boundary, boundary[0]]], fill="blue", width=3)
    invalid = []
    for span in evidence.get("row_spans", []):
        if not isinstance(span, dict):
            continue
        points = [span.get(k) for k in ("top_left","top_right","bottom_right","bottom_left")]
        label = f"Group {span.get('group')}: {span.get('visibility')} {span.get('reasons', [])}"
        if all(_numbers(p,2) and min(p)>=0 and max(p)<=1 for p in points):
            draw.line([(x*width,y*height) for x,y in points+[points[0]]],fill="green",width=3)
            draw.text((points[0][0]*width,points[0][1]*height),label,fill="green",stroke_width=1,stroke_fill="white")
        else:
            invalid.append(label+" (row geometry unavailable/INVALID)")
    for observation in evidence.get("observations", []):
        if not isinstance(observation, dict):
            continue
        box = observation.get("box")
        status = _box_diagnostic(box)
        number = str(observation.get("number"))
        if status == "In bounds":
            x, y, w, h = box
            draw.rectangle((x*width,y*height,(x+w)*width,(y+h)*height), outline="red", width=2)
            draw.text((x*width,y*height), number, fill="red", stroke_width=1, stroke_fill="white")
        elif status.startswith("INVALID"):
            invalid.append(f"{number}: {status}")
            if status == "INVALID: out of bounds":
                x, y, w, h = box
                # Only the preview is clipped to the canvas. The stored values,
                # validation decisions and provider observations remain untouched.
                left, top = max(0, x), max(0, y)
                right, bottom = min(1, x+w), min(1, y+h)
                if left < right and top < bottom:
                    draw.rectangle((left*width,top*height,right*width,bottom*height), outline="orange", width=3)
                    draw.text((left*width,top*height), number+" INVALID (clipped preview)", fill="orange", stroke_width=1, stroke_fill="black")
    for index, label in enumerate(invalid):
        draw.text((4,4+index*14), label, fill="orange", stroke_width=1, stroke_fill="black")
    return preview


def _batch_active(store, batch_id, batch):
    with _worker_guard:
        local = (str(store.root.resolve()), batch_id) in _workers
    return polling_active(batch, local_worker_active=local)


def _side_has_active_batch(store, baseline_id, side_id):
    for batch in store.batches(baseline_id, side_id):
        with _worker_guard:
            local = (str(store.root.resolve()), batch["batch_id"]) in _workers
        if batch_work_active(batch, local_worker_active=local):
            return True
    return False


def _start(store, batch_id, settings, provider):
    # The worker never accesses Streamlit. A process restart leaves in-flight
    # reservations intact rather than silently retrying an uncertain request.
    key = (str(store.root.resolve()), batch_id)
    reservation = store.load(batch_id)
    token = reservation.get("ownership_token")
    with store.start_lock(reservation["baseline_id"], reservation["side_id"]):
        with _worker_guard:
            if key in _workers:
                logger.info("Display inspection duplicate_worker_start_blocked batch=%s source=local_registry", batch_id)
                return False
            if any(
                other["batch_id"] != batch_id
                and batch_work_active(
                    other,
                    local_worker_active=(
                        str(store.root.resolve()), other["batch_id"]
                    ) in _workers,
                )
                for other in store.batches(
                    reservation["baseline_id"], reservation["side_id"]
                )
            ):
                logger.info(
                    "Display inspection duplicate_batch_start_blocked "
                    "batch=%s source=active_side",
                    batch_id,
                )
                return False
            with store.lock(batch_id):
                batch = store.load(batch_id)
                if batch.get("worker_state") == "active" or any(i["status"] == "processing" for i in batch["items"]):
                    logger.info("Display inspection duplicate_worker_start_blocked batch=%s source=durable_claim", batch_id)
                    return False
                if batch["status"] != "ready" or not store.owns(batch, token) or not lease_valid(batch):
                    logger.info("Display inspection expired_start_blocked batch=%s", batch_id)
                    return False
                batch["worker_state"] = "active"
                batch["worker_deadline"] = (datetime.now(timezone.utc)+timedelta(seconds=settings.timeout+30)).isoformat()
                lifecycle_event(batch, "worker_started")
                store.write(batch)
            _workers.add(key)
    logger.info("Display inspection worker_started batch=%s", batch_id)
    def work():
        try:
            run_batch(store, batch_id, settings, provider, ownership_token=token)
        except Exception:
            logger.exception("Display inspection worker_exception batch=%s", batch_id)
            # Preserve the ledger and all completed results; no automatic retry.
            with store.lock(batch_id):
                batch = store.load(batch_id)
                if batch.get("ownership_token") == token:
                    batch["status"] = "worker_interrupted"
                    lifecycle_event(batch, "worker_interrupted")
                    store.write(batch)
        finally:
            try:
                with store.lock(batch_id):
                    batch = store.load(batch_id)
                    if batch.get("ownership_token") == token:
                        batch["worker_state"] = "idle"
                        lifecycle_event(batch, "worker_finished")
                        store.write(batch)
            finally:
                with _worker_guard:
                    _workers.discard(key)
            logger.info("Display inspection worker_finished batch=%s", batch_id)
    try:
        threading.Thread(target=work, name=f"side-inspection-{batch_id}", daemon=True).start()
    except Exception:
        with _worker_guard:
            _workers.discard(key)
        with store.lock(batch_id):
            batch = store.load(batch_id)
            batch.update(status="worker_interrupted", worker_state="idle")
            lifecycle_event(batch, "worker_start_failed")
            store.write(batch)
        raise
    return True


def render_inspection_section(baseline_storage, baseline):
    if baseline.status != "approved":
        return
    st.subheader("Inspect Display Side")
    st.caption("Each photo is checked independently against one approved side. This is not whole-display certification.")
    st.caption("The saved approved map supplies expected products and reference-layout locations. Only the production photo is sent; no baseline photo or crops. Camera/perspective correspondence must be established, otherwise the result needs review.")
    store = InspectionStorage(baseline_storage)
    sides = {s.side_id: s for s in baseline.sides}
    sid = st.selectbox("Approved side to inspect", [None, *sides], format_func=lambda x: "Select a side" if x is None else sides[x].name,
                       key=f"inspection_side_{baseline.baseline_id}")
    if sid is None:
        return
    from .comparison_control import validate_control
    try:
        validate_control(baseline, sides[sid])
        control_ready = True
    except ValueError as exc:
        st.warning(str(exc))
        control_ready = False
    settings = None
    try:
        try:
            secrets = st.secrets.to_dict()
        except (FileNotFoundError, StreamlitSecretNotFoundError):
            secrets = {}
        settings = InspectionSettings.from_server(secrets)
    except ValueError as exc:
        st.info(str(exc))
    context = f"{baseline.baseline_id}_{baseline.revision}_{sid}"
    side_active = _side_has_active_batch(store, baseline.baseline_id, sid)
    if side_active:
        st.info("A batch for this approved baseline and side is active or its worker/submission is uncertain. New checks are blocked until it safely finishes; expiry does not release in-flight work.")
    if settings is not None and control_ready:
        st.caption(f"Model: {settings.model}. Maximum {settings.max_images} photos, 20 MB/24 million pixels each; batch 80 MB/48 million pixels. Submitted longest side ≤{settings.max_side}px, {settings.detail} detail. One request per fresh photo, no automatic retries.")
        uploads = st.file_uploader("Production photos", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key=f"inspection_uploads_{context}")
        if uploads:
            provider = OpenAIComparisonProvider(settings)
            try:
                plan = plan_batch(store, baseline.baseline_id, sid, [(u.name, u.getvalue()) for u in uploads], settings, provider)
                st.write(f"{len(uploads)} uploads · approved {baseline.name} / {sides[sid].name} · revision {baseline.revision}")
                st.write(f"Projected maximum reservation: USD {plan.projected_microusd/1e6:.4f}; batch allowance USD {settings.budget_microusd/1e6:.4f}. {plan.reuse_count} uploads eligible for cached/duplicate analysis reuse.")
                st.caption("Application-side estimates, not invoice guarantees. Reservations use the documented full context ceiling; no prompt-cache discount is assumed. Unknown usage retains its reservation.")
                if plan.projected_microusd > settings.budget_microusd:
                    st.warning("Projected reservations exceed the batch allowance. Reduce the upload count or explicitly configure an adequate inspection allowance before checking.")
            except (ValueError, OSError) as exc:
                st.error(str(exc))
            else:
                if st.button("Check Images", disabled=side_active or plan.projected_microusd > settings.budget_microusd, key=f"inspection_check_{context}"):
                    try:
                        batch = create_batch(store, plan, settings, provider)
                    except (ValueError, OSError) as exc:
                        st.error(str(exc))
                    else:
                        st.session_state[f"inspection_batch_{context}"] = batch["batch_id"]
                        _start(store, batch["batch_id"], settings, provider)
                        st.rerun()
    batches = store.batches(baseline.baseline_id, sid)
    if not batches:
        return
    options = {b["batch_id"]: b for b in batches}
    batch_key = f"inspection_batch_{context}"
    if st.session_state.get(batch_key) not in options:
        st.session_state[batch_key] = batches[0]["batch_id"]
    bid = st.selectbox("Saved side-photo inspection batch", list(options), format_func=lambda b: f"{options[b]['created_at']} · {len(options[b]['items'])} uploads · {b[:8]}", key=batch_key)
    if _batch_active(store, bid, store.load(bid)):
        _poll_batch(store, bid, settings)
    else:
        _render_batch(store, bid, settings)


@st.fragment(run_every="1s")
def _poll_batch(store, batch_id, settings):
    if not _batch_active(store, batch_id, store.load(batch_id)):
        logger.info("Display inspection polling_finished batch=%s", batch_id)
        st.rerun()  # Once: the full render no longer mounts this timed fragment.
    _render_batch(store, batch_id, settings)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_exports(batch_json):
    return export_diagnostics(json.loads(batch_json))


def _finding_rows(batch, item):
    """Read stored recognition and decisions separately, including historical evidence."""
    evidence = item.get("response") or item.get("observed_evidence") or {}
    observations = {o["number"]: o for o in evidence.get("observations", []) if isinstance(o, dict) and type(o.get("number")) is int}
    exceptions = {e["position_id"]: e for e in evidence.get("exceptions", []) if isinstance(e, dict) and type(e.get("position_id")) is str}
    localization = evidence.get("backend_validation", {}).get("localization", {})
    verification = localization.get("positions", {})
    rows = []
    for p in batch["expected_positions"]:
        observed = observations.get(p["number"], {})
        position = verification.get(p["position_id"], {})
        exception = exceptions.get(p["position_id"], {})
        reasons = list(position.get("reasons", []))
        location_reasons = observed.get("location_reasons") or []
        reasons.extend(location_reasons if isinstance(location_reasons, (list, tuple)) else [str(location_reasons)])
        if not position:
            reasons.extend(localization.get("reasons", []))
        reasons = list(dict.fromkeys(str(reason) for reason in reasons))
        if position.get("state") == "verified":
            finding = ("Confirmed discrepancy" if exception.get("kind") in ("wrong_product", "empty")
                       else "Review required" if exception else "Verified match")
        elif position:
            finding = "Review required; not compared"
        else:
            finding = "Historical finding: " + str(exception.get("kind") or evidence.get("outcome") or item.get("status"))
        rows.append(dict(Filename=item["filename"], Position=p["number"], Expected=p["name"],
            RequiredVariants=str(p["variants"]), Observed=observed.get("identity") or ("No product observed (empty)" if observed.get("state") == "empty" else "Not recorded/readable"),
            ObservedVariants=str(observed.get("variants", {})), Recognition=observed.get("state", "Not recorded"),
            PositionalVerification=position.get("state", "Historical: no position verification"),
            LocalizationReasons="; ".join(reasons), AmbiguityDependencies=str(position.get("dependencies", [])),
            Finding=finding, ComparisonReason=exception.get("observed", ""), RawBox=str(observed.get("box"))))
    return rows


def _render_batch(store, batch_id, settings):
    """Polling, opening and downloading only read stored results; never execute AI."""
    batch = store.load(batch_id)
    if batch_work_active(batch) and (not lease_valid(batch) or any(i.get("submission_state") == "uncertain" for i in batch["items"])):
        st.warning("Blocked: this batch has expired or has uncertain worker/submission activity. Reservations and processing claims are retained. It will not be retried automatically; safe recovery requires investigation.")
    summary = batch_summary(batch)
    counts = summary["counts"]
    st.caption(f"Automatic pass: {counts['match']}; confirmed discrepancy: {counts['mismatch']}; exception queue: {counts['needs_review']+counts['error']}.")
    done = sum(i["status"] not in ("pending", "processing", "stopped") for i in batch["items"])
    st.progress(done/len(batch["items"]), text=f"{done} of {len(batch['items'])} results recorded · {batch['status']}")
    if batch["execution_kind"] == "mock":
        st.warning("API-STUB inspection results: software tests, not real recognition or measured charges.")
    st.write(summary["message"])
    spend = "unknown / not yet reported" if summary["reported_estimated_microusd"] is None else f"USD {summary['reported_estimated_microusd']/1e6:.6f} (known-cost subtotal)"
    st.caption(f"Reported estimated new spend: {spend}; accounted/reserved allowance: USD {summary['accounted_microusd']/1e6:.4f}; {summary['unknown_usage_count']} unknown-usage reservations retained. {summary['reused']} reused results have zero new processing charge.")
    st.caption(f"Recorded processing: {summary['processing_seconds']:.2f}s; {summary['request_count']} fresh requests. Per-image and provider timing are available in diagnostics.")
    show_passed = st.checkbox("Show automatically passed photo evidence", key=f"inspection_show_passed_{batch_id}")
    if batch["status"] in ("running", "ready"):
        if st.button("Stop Before Next Image", key=f"inspection_stop_{batch_id}"):
            stop_batch(store, batch_id)
            st.rerun()
        st.caption("Stopping preserves completed results and does not cancel an already submitted request.")
    elif batch["status"] == "stopped" and not _batch_active(store, batch_id, batch) and batch.get("worker_state") != "active" and not any(i["status"] == "processing" or i.get("submission_state") == "uncertain" for i in batch["items"]) and settings is not None and batch["configuration"] == settings.configuration and any(i["status"] == "stopped" for i in batch["items"]):
        conflicting = any(other["batch_id"] != batch_id and batch_work_active(other)
                          for other in store.batches(batch["baseline_id"], batch["side_id"]))
        if st.button("Resume Unchecked Images", disabled=conflicting, key=f"inspection_resume_{batch_id}"):
            try:
                resume_batch(store, batch_id)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                _start(store, batch_id, settings, OpenAIComparisonProvider(settings))
                st.rerun()
    if settings is not None and batch["configuration"] != settings.configuration:
        st.info("This saved batch used an older inspection mode/configuration. Its results remain historical; create a new batch for structured-map-only checking.")
    if any(i["status"] == "processing" for i in batch["items"]):
        st.caption("An in-flight or interrupted claim retains its reservation. It is never retried automatically.")
    for item in batch["items"]:
        if (not show_passed and item["status"] == "match" and not item["reused"] and not item["duplicate_of"] and not item.get("cache_warning")):
            continue
        label = f"{item['index']}. {item['filename']} · {item['status']}"
        response = item.get("response") or {}
        if (
            item["status"] == "mismatch"
            and response.get("coverage") != "complete"
        ):
            label += " . additional positions need review"
        if item["reused"]:
            label += " · reused analysis"
        if item["duplicate_of"]:
            label += " · duplicate upload"
        with st.expander(label):
            if item.get("cache_warning"):
                st.warning(item["cache_warning"])
            if item["duplicate_of"] or item["reused"]:
                st.write("Identical normalized photo; not independent evidence of a separate physical display.")
            if item["error_category"]:
                st.write(f"Processing state: {item['error_category']}. No automatic retry.")
            if item.get("response") or item.get("observed_evidence"):
                st.dataframe(_finding_rows(batch, item), hide_index=True)
            path = store.image_path(batch_id, item["upload_id"])
            if path.is_file():
                st.image(str(path), caption=f"Upload {item['index']}: {item['filename']}")
    with st.expander("Recurring Inspection Diagnostics"):
        json_text, csv_text = _cached_exports(json.dumps(batch, sort_keys=True))
        st.json(dict(batch_id=batch_id, totals=summary, pricing_version=batch["pricing_version"], configuration=batch["configuration"]))
        evidence_rows = []
        for item in batch["items"]:
            evidence = item.get("response") or item.get("observed_evidence") or {}
            if evidence.get("localization"):
                st.json(dict(upload=item["index"], provider_correspondence=evidence.get("provider_correspondence", evidence.get("correspondence")),
                             localization=evidence["localization"], row_spans=evidence.get("row_spans", "Historical: not recorded"),
                             backend_validation=evidence.get("backend_validation")))
                path = store.image_path(batch_id, item["upload_id"])
                if path.is_file() and st.checkbox(f"View assigned production regions: {item[ 'filename']}", key=f"inspection_regions_{batch_id}_{item['upload_id']}"):
                    st.image(_localization_preview(path, evidence), caption=f"{item['filename']}: blue boundary; green group spans; red in-bounds slots; orange INVALID coordinates (clipped preview only). Raw evidence remains in JSON. Geometry consistency does not prove fixture selection.")
            for observed in evidence.get("observations", []):
                if isinstance(observed, dict):
                    evidence_rows.append(dict(Upload=item["index"], Filename=item["filename"], Position=str(observed.get("number")),
                                              Observed=str(observed.get("identity") or ""), Variants=str(observed.get("variants")), State=str(observed.get("state")),
                                              Location=str(observed.get("location_state", "historical: unavailable")), Box=str(observed.get("box")),
                                              Coordinates=_box_diagnostic(observed.get("box")),
                                              Surface=str(observed.get("surface")), LocationReasons=str(observed.get("location_reasons"))))
        if evidence_rows:
            st.dataframe(evidence_rows, hide_index=True)
        st.download_button("Download the Inspection JSON file", json_text, file_name=f"inspection_{batch_id}.json", mime="application/json", key=f"inspection_json_{batch_id}")
        st.download_button("Download the Inspection CSV file", csv_text, file_name=f"inspection_{batch_id}.csv", mime="text/csv", key=f"inspection_csv_{batch_id}")
