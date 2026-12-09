"""Streamlit UI for the Display Compliance module."""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import replace
from uuid import uuid4

import streamlit as st
from .baseline import (
    MAX_DISPLAY_SIDES,
    ReferenceUpload,
    prepare_baseline,
    prepare_reference_image
)
from .models import DisplayBaseline, ProductRegion
from .proposal_backends import (
    RegionProposalBackendUnavailable,
)
from .segmentation import (
    DisplayComplianceSegmentationError,
    analyze_candidate_regions,
    render_annotated_preview,
)

from .mapping import (
    MappingValidationError,
    add_position,
    create_grid_positions,
    delete_position,
    update_position,
    validate_regions,
)
from .storage import LocalBaselineStorage, baseline_from_dict

_SELECTED_BASELINE_KEY = "display_compliance_selected_baseline_id"
_ANNOTATED_PREVIEW_BYTES_KEY = "display_compliance_annotated_preview_bytes"
_ANNOTATED_PREVIEW_BASELINE_KEY = "display_compliance_annotated_preview_baseline_id"
_DETECTION_DIAGNOSTICS_KEY = "display_compliance_detection_diagnostics"
_DETECTION_DIAGNOSTIC_IMAGES_KEY = "display_compliance_detection_diagnostic_images"
_DETECTION_DIAGNOSTIC_SAMPLE_KEY = "display_compliance_detection_diagnostic_sample"
_DETECTION_DIAGNOSTIC_BASELINE_KEY = "display_compliance_detection_diagnostic_baseline_id"
_DETECTION_METHOD_KEY = "display_compliance_detection_method"
_CLASSICAL_METHOD = "Classical CV"
_LEARNED_METHOD = "Learned Segmentation - Experimental"


def _initialize_display_compliance_state() -> None:
    st.session_state.setdefault("display_compliance_created_baseline", None)
    st.session_state.setdefault("display_compliance_status_message", None)
    st.session_state.setdefault(_SELECTED_BASELINE_KEY, None)
    st.session_state.setdefault(_ANNOTATED_PREVIEW_BYTES_KEY, None)
    st.session_state.setdefault(_ANNOTATED_PREVIEW_BASELINE_KEY, None)
    st.session_state.setdefault(_DETECTION_DIAGNOSTICS_KEY, None)
    st.session_state.setdefault(_DETECTION_DIAGNOSTIC_IMAGES_KEY, None)
    st.session_state.setdefault(_DETECTION_DIAGNOSTIC_SAMPLE_KEY, None)
    st.session_state.setdefault(_DETECTION_DIAGNOSTIC_BASELINE_KEY, None)
    st.session_state.setdefault(_DETECTION_METHOD_KEY, _CLASSICAL_METHOD)


def _created_baseline() -> DisplayBaseline | None:
    payload = st.session_state.get("display_compliance_created_baseline")
    if not payload:
        return None
    return baseline_from_dict(payload)


def _baseline_metadata_rows(baseline: DisplayBaseline) -> list[dict[str, object]]:
    return [
        {"Field": "Baseline Name", "Value": baseline.name},
        {"Field": "Source Filename", "Value": baseline.reference_filename},
        {
            "Field": "Reference Dimensions",
            "Value": f"{baseline.reference_width} x {baseline.reference_height}",
        },
        {"Field": "Baseline ID", "Value": baseline.baseline_id},
        {"Field": "Detected Region Count", "Value": str(len(baseline.regions))},
    ]


def _sanitize_selected_baseline_state(baseline_options: dict[str, DisplayBaseline]) -> None:
    selected_baseline_id = st.session_state.get(_SELECTED_BASELINE_KEY)
    if selected_baseline_id is not None and selected_baseline_id not in baseline_options:
        st.session_state.pop(_SELECTED_BASELINE_KEY, None)


def _clear_stale_preview_state(active_baseline_id: str | None) -> None:
    preview_baseline_id = st.session_state.get(_ANNOTATED_PREVIEW_BASELINE_KEY)
    if preview_baseline_id is not None and preview_baseline_id != active_baseline_id:
        st.session_state.pop(_ANNOTATED_PREVIEW_BYTES_KEY, None)
        st.session_state.pop(_ANNOTATED_PREVIEW_BASELINE_KEY, None)

    diagnostics_baseline_id = st.session_state.get(_DETECTION_DIAGNOSTIC_BASELINE_KEY)
    if diagnostics_baseline_id is not None and diagnostics_baseline_id != active_baseline_id:
        st.session_state.pop(_DETECTION_DIAGNOSTICS_KEY, None)
        st.session_state.pop(_DETECTION_DIAGNOSTIC_IMAGES_KEY, None)
        st.session_state.pop(_DETECTION_DIAGNOSTIC_SAMPLE_KEY, None)
        st.session_state.pop(_DETECTION_DIAGNOSTIC_BASELINE_KEY, None)


def _format_baseline_option(
    baseline_id: str | None,
    baseline_options: dict[str, DisplayBaseline],
) -> str:
    if baseline_id is None:
        return "Choose an option"
    baseline = baseline_options.get(baseline_id)
    return baseline.name if baseline is not None else "Unavailable baseline"


def _render_detection_diagnostics(baseline_id: str) -> None:
    if st.session_state.get(_DETECTION_DIAGNOSTIC_BASELINE_KEY) != baseline_id:
        return
    diagnostics = st.session_state.get(_DETECTION_DIAGNOSTICS_KEY)
    if not diagnostics:
        return

    st.subheader("Detection Diagnostics")
    if diagnostics.get("backend") == "sam2":
        rows = [
            {"Metric": "Original width", "Value": diagnostics["original_width"]},
            {"Metric": "Original height", "Value": diagnostics["original_height"]},
            {"Metric": "Working width", "Value": diagnostics["working_width"]},
            {"Metric": "Working height", "Value": diagnostics["working_height"]},
            {"Metric": "Backend", "Value": "SAM 2"},
            {"Metric": "Device", "Value": diagnostics["device"]},
            {"Metric": "Model load seconds", "Value": diagnostics["model_load_seconds"]},
            {"Metric": "Inference seconds", "Value": diagnostics["inference_seconds"]},
            {"Metric": "Total seconds", "Value": diagnostics["total_seconds"]},
            {"Metric": "Raw learned masks", "Value": diagnostics["raw_mask_count"]},
            {"Metric": "Rejected too small", "Value": diagnostics["rejected_too_small"]},
            {"Metric": "Rejected too large", "Value": diagnostics["rejected_too_large"]},
            {"Metric": "Rejected thin/degenerate", "Value": diagnostics["rejected_degenerate"]},
            {"Metric": "Rejected aspect ratio", "Value": diagnostics["rejected_aspect_ratio"]},
            {"Metric": "Rejected low confidence", "Value": diagnostics["rejected_low_confidence"]},
            {"Metric": "Rejected low solidity", "Value": diagnostics["rejected_low_solidity"]},
            {
                "Metric": "After basic filtering",
                "Value": diagnostics["proposals_after_basic_filtering"],
            },
            {
                "Metric": "Removed by IoU dedup",
                "Value": diagnostics["removed_by_iou_deduplication"],
            },
            {
                "Metric": "Removed as nested duplicates",
                "Value": diagnostics["removed_by_nested_deduplication"],
            },
            {
                "Metric": "After duplicate cleanup",
                "Value": diagnostics["proposals_after_duplicate_cleanup"],
            },
            {"Metric": "Repeated-size clusters", "Value": diagnostics["size_cluster_count"]},
            {
                "Metric": "Repeated-size proposals",
                "Value": diagnostics["repeated_size_member_count"],
            },
            {
                "Metric": "Alignment-supported proposals",
                "Value": diagnostics["alignment_supported_count"],
            },
            {"Metric": "Final candidate regions", "Value": diagnostics["final_region_count"]},
        ]
    else:
        rows = [
            {"Metric": "Original width", "Value": diagnostics["original_width"]},
            {"Metric": "Original height", "Value": diagnostics["original_height"]},
            {"Metric": "Working width", "Value": diagnostics["working_width"]},
            {"Metric": "Working height", "Value": diagnostics["working_height"]},
            {"Metric": "Strategy A raw proposals", "Value": diagnostics["strategy_a_raw_proposal_count"]},
            {"Metric": "Strategy A after filtering", "Value": diagnostics["strategy_a_proposals_after_geometry_filter"]},
            {"Metric": "Strategy B raw proposals", "Value": diagnostics["strategy_b_raw_proposal_count"]},
            {"Metric": "Strategy B after filtering", "Value": diagnostics["strategy_b_proposals_after_geometry_filter"]},
            {"Metric": "Strategy C raw proposals", "Value": diagnostics["strategy_c_raw_proposal_count"]},
            {"Metric": "Strategy C after filtering", "Value": diagnostics["strategy_c_proposals_after_geometry_filter"]},
            {"Metric": "Merged pool before dedup", "Value": diagnostics["merged_pool_count_before_dedup"]},
            {
                "Metric": "Removed by IoU dedup",
                "Value": diagnostics["removed_by_iou_deduplication"],
            },
            {
                "Metric": "Removed by coverage dedup",
                "Value": diagnostics["removed_by_coverage_deduplication"],
            },
            {
                "Metric": "Removed during dedup",
                "Value": diagnostics["removed_by_deduplication"],
            },
            {"Metric": "Repeated-size clusters", "Value": diagnostics["size_cluster_count"]},
            {
                "Metric": "Repeated-size proposals",
                "Value": diagnostics["repeated_size_member_count"],
            },
            {
                "Metric": "Alignment-boosted proposals",
                "Value": diagnostics["alignment_boosted_count"],
            },
            {
                "Metric": "Multi-strategy proposals",
                "Value": diagnostics["multi_strategy_supported_count"],
            },
            {"Metric": "Final candidate regions", "Value": diagnostics["final_region_count"]},
        ]
    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
    )

    diagnostic_images = st.session_state.get(_DETECTION_DIAGNOSTIC_IMAGES_KEY) or {}
    proposal_sample = st.session_state.get(_DETECTION_DIAGNOSTIC_SAMPLE_KEY) or []
    if not diagnostic_images and not proposal_sample:
        return

    with st.expander("View Detection Diagnostics"):
        for key, label in [
            ("normalized", "Normalized"),
            ("edges", "Edge Map"),
            ("threshold", "Adaptive Threshold"),
            ("morphology", "Morphology"),
            ("strategy_a_proposals", "Strategy A: Morphology Contours"),
            ("strategy_b_proposals", "Strategy B: Cleaned Edges"),
            ("strategy_c_proposals", "Strategy C: Structural Rectangles"),
            ("merged_proposals", "Merged Proposals Before Dedup"),
            ("final_proposals", "Final Proposals"),
            ("learned_raw_masks", "Learned: Raw Masks"),
            ("learned_raw_bboxes", "Learned: Raw Bounding Boxes"),
            ("learned_after_basic_filtering", "Learned: After Basic Filtering"),
            ("learned_after_duplicate_cleanup", "Learned: After Duplicate Cleanup"),
            ("learned_structurally_supported", "Learned: Structurally Supported"),
            ("learned_final_regions", "Learned: Final Regions"),
        ]:
            image_bytes = diagnostic_images.get(key)
            if image_bytes:
                st.image(image_bytes, caption=label, use_container_width=True)
        if proposal_sample:
            st.dataframe(proposal_sample, use_container_width=True, hide_index=True)


@st.cache_data(max_entries=8, ttl=3600, show_spinner=False)
def _prepared_upload_preview(image_bytes: bytes) -> bytes:
    """Return a normalized preview of an uploaded reference image."""
    prepared = prepare_reference_image(image_bytes)
    return prepared.image_bytes

def _mapping_preview(
        *,
        image_bytes: bytes,
        regions: list[ProductRegion],

) -> bytes:
    """Show readable position numbers without changing any IDs"""
    if not regions:
        return image_bytes

    numbered_regions = [
        replace(region, region_id=f"region_{index:03}")
        for index, region in enumerate(regions, start=1)
    ]
    return render_annotated_preview(
        image_bytes=image_bytes,
        regions=numbered_regions,
    )









def _render_mapping_editor(
    *,
    regions: list[ProductRegion],
    image_width: int,
    image_height: int,
    editor_key: str,
    protected_region_ids: set[str],
) -> list[ProductRegion] | None:
    """Return changed positions after an explicit editor action."""
    st.subheader("Edit Positions")
    st.caption(
        "Coordinates use the full reference image: x, y, width, height. "
        f"Image size: {image_width} × {image_height} pixels."
    )

    operation = st.radio(
        "Mapping Action",
        ["Edit position", "Add position", "Add grid"],
        horizontal=True,
        key=f"{editor_key}_operation",
    )

    selected = None
    if operation == "Edit position":
        if not regions:
            st.info("Add a position or grid to begin.")
            return None

        region_options = {
            region.region_id: region
            for region in regions
        }
        labels = {
            region.region_id: (
                f"{index}. {region.label or 'Position'}"
            )
            for index, region in enumerate(regions, start=1)
        }
        selection_key = f"{editor_key}_selected"
        if st.session_state.get(selection_key) not in region_options:
            st.session_state.pop(selection_key, None)

        selected_id = st.selectbox(
            "Position",
            options=list(region_options),
            format_func=lambda value: labels[value],
            key=selection_key,
        )
        selected = region_options[selected_id]

        if selected.bbox is None:
            st.warning(
                "This position has polygon-only geometry. "
                "The rectangle editor cannot edit it yet."
            )
            return None

    defaults = (
        selected.bbox
        if selected is not None
        else (0, 0, image_width, image_height)
    )
    form_key = (
        f"{editor_key}_{operation}_"
        f"{selected.region_id if selected else 'new'}"
    )

    with st.form(form_key):
        columns = st.columns(4)
        values = []
        for column, name, value, minimum in zip(
            columns,
            ["X", "Y", "Width", "Height"],
            defaults,
            [0, 0, 1, 1],
        ):
            values.append(
                int(
                    column.number_input(
                        name,
                        min_value=minimum,
                        value=int(value),
                        step=1,
                        key=f"{form_key}_{name.lower()}",
                    )
                )
            )
        bbox = tuple(values)

        label = ""
        rows = 1
        grid_columns = 1

        if operation == "Add grid":
            left, right = st.columns(2)
            rows = int(
                left.number_input(
                    "Rows",
                    min_value=1,
                    max_value=500,
                    value=1,
                    step=1,
                    key=f"{form_key}_rows",
                )
            )
            grid_columns = int(
                right.number_input(
                    "Columns",
                    min_value=1,
                    max_value=500,
                    value=1,
                    step=1,
                    key=f"{form_key}_columns",
                )
            )
            st.caption(
                "Adds equal rectangular cells within the specified area. "
                "Existing positions are retained."
            )
        else:
            label = st.text_input(
                "Position Label",
                value=selected.label if selected else "",
                key=f"{form_key}_label",
            )

        apply_clicked = st.form_submit_button("Apply to Unsaved Draft")

        delete_clicked = False
        if selected is not None:
            linked = (
                selected.expected_product_id is not None
                or selected.region_id in protected_region_ids
            )
            delete_clicked = st.form_submit_button(
                "Delete Position from Draft",
                disabled=linked,
            )
            if linked:
                st.caption(
                    "Deletion is disabled because this position has product links."
                )

    try:
        if delete_clicked and selected is not None:
            return delete_position(
                regions,
                region_id=selected.region_id,
                protected_region_ids=protected_region_ids,
            )

        if not apply_clicked:
            return None

        if operation == "Edit position":
            return update_position(
                regions,
                region_id=selected.region_id,
                bbox=bbox,
                image_width=image_width,
                image_height=image_height,
                label=label,
            )

        if operation == "Add position":
            return add_position(
                regions,
                bbox=bbox,
                image_width=image_width,
                image_height=image_height,
                label=label,
            )

        grid = create_grid_positions(
            bbox=bbox,
            rows=rows,
            columns=grid_columns,
            image_width=image_width,
            image_height=image_height,
        )
        updated = [*regions, *grid]
        validate_regions(
            updated,
            image_width=image_width,
            image_height=image_height,
        )
        return updated

    except MappingValidationError as exc:
        st.error(str(exc))
        return None


def _render_candidate_detection(
    *,
    storage: LocalBaselineStorage,
    baseline: DisplayBaseline,
    side_id: str | None = None,
) -> None:
    """Propose regions without immediately changing saved mapping."""
    side = None
    if side_id is not None:
        side = next(
            (item for item in baseline.sides if item.side_id == side_id),
            None,
        )
        if side is None:
            st.error("Selected side is unavailable.")
            return

    context = (
        baseline.baseline_id,
        baseline.revision,
        side_id,
        side.reference_image_sha256 if side else "",
    )
    draft_key = (
        f"display_compliance_mapping_draft_"
        f"{baseline.baseline_id}_{side_id or 'legacy'}"
    )
    saved_regions = side.regions if side else baseline.regions

    image_width = (side.reference_width if side else baseline.reference_width)
    image_height = (side.reference_height if side else baseline.reference_height)

    try:
        image_bytes = (
            storage.load_side_reference_image_bytes(baseline, side_id)
            if side_id is not None
            else storage.load_reference_image_bytes(baseline)
        )
    except (OSError, ValueError) as exc:
        st.error(f"Could not load reference: {exc}")
        return

    st.subheader("Draft Product Positions")
    st.caption(
        "Local detection suggests positions; it does not identify products. "
        "Generated candidates remain unsaved until you save the draft mapping."
    )

    if baseline.status != "draft":
        st.info(
            "This baseline is read-only. Creating an editable draft from an "
            "approved version will be added with the approval workflow."
        )
        try:
            preview = _mapping_preview(
                image_bytes=image_bytes,
                regions=saved_regions,
            )
            st.image(preview, use_container_width=True)
        except (DisplayComplianceSegmentationError, ValueError) as exc:
            st.error(f"Could not render saved mapping: {exc}")
        return

    method = st.selectbox(
        "Region Proposal Method",
        options=[_CLASSICAL_METHOD, _LEARNED_METHOD],
        key=f"display_compliance_method_{context}",
    )

    if method == _LEARNED_METHOD:
        st.caption(
            "SAM runs locally and may download model weights on first use. "
            "There is no external AI API charge."
        )

    existing_draft = st.session_state.get(draft_key)
    allow_replacement = False

    if existing_draft is not None:
        allow_replacement = st.checkbox(
            "Replace my unsaved mapping with newly detected candidates",
            value=False,
            key=f"display_compliance_confirm_regenerate_{context}",
        )

    if st.button(
        "Generate Candidate Positions",
        key=f"display_compliance_generate_{context}",
        type="primary",
        disabled=existing_draft is not None and not allow_replacement,
    ):
        try:
            with st.spinner("Analyzing reference image..."):
                if method == _LEARNED_METHOD:
                    from .proposal_backends import (
                        analyze_learned_candidate_regions,
                    )

                    result = _proposal_attempt(storage, baseline, side, "sam2-local", lambda: analyze_learned_candidate_regions(image_bytes=image_bytes))
                else:
                    result = _proposal_attempt(storage, baseline, side, "classical-cv", lambda: analyze_candidate_regions(image_bytes=image_bytes))

                candidates = [
                    replace(region, region_id=uuid4().hex)
                    for region in result.regions
                ]
                preview = _mapping_preview(
                    image_bytes=image_bytes,
                    regions=candidates,
                )

            st.session_state[draft_key] = {
                "regions": candidates,
                "preview": preview,
                "source_metadata": asdict(baseline),
            }

            diagnostic_context = str(context)
            st.session_state[_DETECTION_DIAGNOSTICS_KEY] = asdict(
                result.diagnostics
            )
            st.session_state[_DETECTION_DIAGNOSTIC_IMAGES_KEY] = (
                result.diagnostic_images
            )
            st.session_state[_DETECTION_DIAGNOSTIC_SAMPLE_KEY] = [
                asdict(row)
                for row in getattr(result, "proposal_sample", [])
            ]
            st.session_state[_DETECTION_DIAGNOSTIC_BASELINE_KEY] = (
                diagnostic_context
            )

            st.success(
                f"Generated {len(candidates)} unsaved candidate position(s)."
            )
        except Exception as exc:
            st.error(f"Candidate generation failed: {exc}")

    if draft_key not in st.session_state:
        if st.button(
            "Edit Saved Mapping / Start Manual Mapping",
            key=f"display_compliance_edit_saved_{context}",
        ):
            st.session_state[draft_key] = {
                "regions": list(saved_regions),
                "preview": image_bytes,
                "source_metadata": asdict(baseline),
            }

    

    draft = st.session_state.get(draft_key)
    displayed_regions = draft["regions"] if draft else saved_regions
    if draft is not None and draft["source_metadata"] != asdict(baseline):
        st.warning(
            "This draft was started from an earlier baseline revision. "
            "Your edits are retained, but saving is blocked by the revision "
            "check. Discard the draft to start from the current saved version."
        )

    st.metric("Saved Draft Positions", len(saved_regions))

    if draft is not None:
        protected_region_ids = {
            product.reference_region_id
            for product in baseline.products
            if product.reference_region_id is not None
            and product.reference_side_id == side_id
        }

        changed_regions = _render_mapping_editor(
            regions=displayed_regions,
            image_width=image_width,
            image_height=image_height,
            editor_key=draft_key,
            protected_region_ids=protected_region_ids,
        )
        if changed_regions is not None:
            draft["regions"] = changed_regions
            st.session_state[draft_key] = draft
            st.rerun()


        st.metric("Unsaved Draft Positions", len(displayed_regions))

        try:
            preview = _mapping_preview(
                image_bytes=image_bytes,
                regions=displayed_regions,
            )
            st.image(
                preview,
                caption="Unsaved draft mapping",
                use_container_width=True,
            )
        except (DisplayComplianceSegmentationError, ValueError) as exc:
            st.error(f"Could not render draft mapping: {exc}")
        st.caption(
            "Saving replaces this side's draft positions. Candidate boundaries "
            "still need review; this does not approve the baseline."
        )

        if not displayed_regions:
            st.warning(
                "This draft has no positions. Add a position or a grid before saving."
            )

        if st.button(
            "Save Draft Mapping",
            key=f"display_compliance_save_mapping_{context}",
            disabled=not displayed_regions,
        ):
            try:
                current = storage.load_baseline(baseline.baseline_id)
                if asdict(current) != draft["source_metadata"]:
                    raise ValueError(
                        "The baseline changed after these candidates were "
                        "generated. Discard them and generate again."
                    )
                if current.status != "draft":
                    raise ValueError("Only draft baselines can be edited.")

                if side_id is None:
                    updated = replace(
                        current,
                        regions=list(displayed_regions),
                        revision=current.revision + 1,
                    )
                else:
                    updated = replace(
                        current,
                        sides=[
                            replace(item, regions=list(displayed_regions))
                            if item.side_id == side_id
                            else item
                            for item in current.sides
                        ],
                        revision=current.revision + 1,
                    )
                validate_regions(
                    displayed_regions,
                    image_width=image_width,
                    image_height=image_height,
                )

                storage.save_draft_update(
                    updated,
                    expected_revision=draft["source_metadata"]["revision"],
                )
                st.session_state.pop(draft_key, None)
                st.session_state["display_compliance_status_message"] = (
                    "Draft mapping saved. Baseline remains unapproved."
                )
            except (OSError, ValueError) as exc:
                st.error(f"Could not save mapping: {exc}")
            else:
                st.rerun()

        if st.button(
            "Discard Unsaved Candidates",
            key=f"display_compliance_discard_{context}",
        ):
            st.session_state.pop(draft_key, None)
            st.rerun()
    else:
        try:
            preview = _mapping_preview(
                image_bytes=image_bytes,
                regions=saved_regions,
            )
            st.image(
                preview,
                caption=(
                    "Saved draft mapping"
                    if saved_regions
                    else "Reference image"
                ),
                use_container_width=True,
            )
        except (DisplayComplianceSegmentationError, ValueError) as exc:
            st.error(f"Could not render saved mapping: {exc}")

    _render_detection_diagnostics(str(context))



def render_display_compliance_view() -> None:
    """Render side-based baseline setup and draft mapping."""
    _initialize_display_compliance_state()
    storage = LocalBaselineStorage()

    st.title("Display Compliance")
    st.caption(
        "Set up correct reference photos and draft product positions. "
        "Review actual products using mock suggestions, then approve the baseline."
    )

    st.subheader("Create Display Baseline")
    baseline_name = st.text_input(
        "Display Name",
        key="display_compliance_baseline_name",
    )
    category = st.selectbox(
        "Product Category",
        options=["gift_cards", "batteries", "candy", "mixed", "other"],
        format_func=lambda value: value.replace("_", " ").title(),
        key="display_compliance_category",
    )

    side_mode = st.radio(
        "Display Sides",
        options=["One side", "Multiple sides"],
        horizontal=True,
        key="display_compliance_side_mode",
    )

    side_count = 1
    if side_mode == "Multiple sides":
        side_count = int(
            st.number_input(
                "Number of Sides",
                min_value=2,
                max_value=MAX_DISPLAY_SIDES,
                value=2,
                step=1,
                key="display_compliance_side_count",
            )
        )

    uploads: list[ReferenceUpload] = []
    all_uploaded = True
    default_names = ["Front", "Back", "Left", "Right"]

    for index in range(side_count):
        with st.expander(f"Reference Side {index + 1}", expanded=True):
            default_name = (
                default_names[index]
                if index < len(default_names)
                else f"Side {index + 1}"
            )
            side_name = st.text_input(
                "Side Name",
                value=default_name,
                key=f"display_compliance_side_name_{index}",
            )
            uploaded = st.file_uploader(
                "Correct Reference Photo",
                type=["png", "jpg", "jpeg"],
                key=f"display_compliance_side_upload_{index}",
            )

            if uploaded is None:
                all_uploaded = False
            else:
                uploaded_bytes = uploaded.getvalue()
                try:
                    preview_bytes = _prepared_upload_preview(uploaded_bytes)
                except ValueError as exc:
                    all_uploaded = False
                    st.error(f"{side_name or 'Reference side'}: {exc}")
                else:
                    st.image(
                        preview_bytes,
                        caption=side_name,
                        use_container_width=True,
                    )
                    uploads.append(
                        ReferenceUpload(
                            side_name=side_name,
                            filename=uploaded.name,
                            image_bytes=uploaded_bytes,
                        )
                    )

    if st.button(
        "Create Draft Baseline",
        type="primary",
        disabled=not all_uploaded,
        key="display_compliance_create_baseline",
    ):
        try:
            prepared = prepare_baseline(
                name=baseline_name,
                uploads=uploads,
                category=category,
            )
            storage.save_prepared_baseline(
                prepared.baseline,
                prepared.reference_images,
            )

            # This assignment precedes creation of the selector below.
            st.session_state[_SELECTED_BASELINE_KEY] = (
                prepared.baseline.baseline_id
            )
            st.session_state["display_compliance_status_message"] = (
                f"Draft baseline saved with "
                f"{len(prepared.baseline.sides)} side(s)."
            )
        except (OSError, ValueError) as exc:
            st.error(f"Could not create baseline: {exc}")

    message = st.session_state.pop(
        "display_compliance_status_message",
        None,
    )
    if message:
        st.success(message)

    saved_baselines = storage.list_baselines()
    if storage.listing_errors:
        st.warning(
            f"{len(storage.listing_errors)} baseline(s) could not be loaded."
        )
        with st.expander("Baseline loading details"):
            st.dataframe(
                storage.listing_errors,
                use_container_width=True,
                hide_index=True,
            )

    baseline_options = {
        baseline.baseline_id: baseline
        for baseline in saved_baselines
    }
    _sanitize_selected_baseline_state(baseline_options)

    if not saved_baselines:
        st.info("Create a draft baseline above to begin.")
        return

    st.subheader("Saved Baselines")
    selected_id = st.selectbox(
        "Select Display",
        options=[None, *baseline_options],
        format_func=lambda value: _format_baseline_option(
            value,
            baseline_options,
        ),
        key=_SELECTED_BASELINE_KEY,
    )
    if selected_id is None:
        return

    baseline = baseline_options[selected_id]
    st.caption(
        f"Status: {baseline.status} · Revision: {baseline.revision} · "
        f"Category: {baseline.category}"
    )
    st.write(
        "Required attributes: "
        + (
            ", ".join(baseline.matching_requirements.required_attributes)
            or "Not specified"
        )
    )
    if baseline.matching_requirements.notes:
        st.write(baseline.matching_requirements.notes)

    if baseline.sides:
        side_options = {
            side.side_id: side
            for side in baseline.sides
        }
        selected_side_id = st.selectbox(
            "Reference Side",
            options=list(side_options),
            format_func=lambda value: side_options[value].name,
            key=f"display_compliance_selected_side_{baseline.baseline_id}",
        )
        _render_automatic_mapping(storage, baseline, selected_side_id)
        with st.expander("Advanced mapping tools and local detection diagnostics"):
            _render_candidate_detection(
                storage=storage,
                baseline=baseline,
                side_id=selected_side_id,
            )
        _render_product_review(storage, baseline, selected_side_id)
        if baseline.status == "approved":
            from .inspection_page import render_inspection_section
            render_inspection_section(storage, baseline)
    else:
        st.info(
            "Legacy single-reference baseline. Existing image and regions "
            "remain available; conversion to sides has not been performed."
        )
        _render_candidate_detection(
            storage=storage,
            baseline=baseline,
        )



def render() -> None:
    """Render Display Compliance inside the KKG Auditing hub."""
    render_display_compliance_view()

def _proposal_attempt(storage, baseline, side, provider, work):
    from .lifecycle import run_attempt
    if side is None:  # Legacy references remain supported.
        return work()
    from .segmentation import RegionDetectionConfig
    config = asdict(RegionDetectionConfig()) if provider == "classical-cv" else {"configuration": "existing_local_sam2_defaults", "resolved_model": "see provider_diagnostics"}
    return run_attempt(storage, baseline, side, "local_position_proposal", provider, "1", config, work)


def _render_product_review(storage, baseline, side_id):
    import json
    import csv
    from io import BytesIO, StringIO
    from PIL import Image
    from .lifecycle import recognize_products, save_product_review
    from .bulk_review import product_review_state
    side = next(s for s in baseline.sides if s.side_id == side_id)
    context = f"{baseline.baseline_id}_{baseline.revision}_{side_id}"
    workspace = _review_workspace(context)
    st.subheader("Product Review")
    st.caption("Generated names and coordinates are suggestions. Inspect each crop and visible variants; save corrections, then confirm the saved identity.")
    readonly = baseline.status != "draft"
    if side.regions:
        if not readonly:
            with st.expander("Developer mock identity test (does not map or recognize this photo)"):
                regenerate = st.checkbox("Explicitly replace saved product review with new mock results", key=f"regen_{context}")
                if st.button("Regenerate Mock Products" if regenerate else "Run / Reuse Mock Products", key=f"recognize_{context}"):
                    try:
                        recognize_products(storage, baseline, side_id, regenerate=regenerate)
                    except (OSError, ValueError) as exc:
                        st.error(str(exc))
                    else:
                        st.rerun()
        labels = {r.region_id: f"{i}. {r.label or 'Position'} [{r.region_id}]" for i, r in enumerate(side.regions, 1)}
        selected = st.selectbox("Review Position", list(labels), format_func=lambda x: labels[x], key=f"review_{context}")
        region = next(r for r in side.regions if r.region_id == selected)
        image = Image.open(BytesIO(storage.load_side_reference_image_bytes(baseline, side_id)))
        if region.bbox:
            x, y, w, h = region.bbox
            st.image(image.crop((x, y, x+w, y+h)), caption=labels[selected])
        product = next((p for p in baseline.products if p.product_id == region.expected_product_id), None)
        st.write(product_review_state(product))
        if product and product.source == "mock":
            st.warning("MOCK placeholder  -  no real image recognition was performed.")
        pending = workspace["pending"].get(selected, {})
        name = st.text_input("Expected Product", value=pending.get("name", product.name if product else ""), disabled=readonly, key=f"name_{context}_{selected}")
        variants = st.text_area("Variant Details (JSON object)", value=pending.get("variants", json.dumps(product.attributes if product else {})), disabled=readonly, key=f"variants_{context}_{selected}")
        if not readonly:
            workspace["pending"][selected] = dict(name=name, variants=variants)
        confirm = st.checkbox("I confirm this saved actual product and its crop", value=bool(product and product.confirmed), disabled=readonly, key=f"confirm_{context}_{selected}")
        if not readonly and st.button("Save Product Review", key=f"save_review_{context}_{selected}"):
            try:
                attrs = json.loads(variants)
                if not isinstance(attrs, dict) or any(type(k) is not str or type(v) is not str for k, v in attrs.items()):
                    raise ValueError("Variants must map names to string values.")
                updated = save_product_review(storage, baseline, side_id, selected, name, attrs, confirm)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                _carry_review_edits(workspace, updated, side_id, [selected])
                st.rerun()
        if not readonly:
            _render_bulk_review(storage, baseline, side_id, context, labels, workspace)
    if not readonly:
        from .lifecycle import confirm_coverage
        st.subheader("Review Mapping Coverage")
        st.write("Inspect the entire reference, including areas with no box. Confirm every front-facing product lane is mapped, one box per lane rather than per package behind it; exclude storage compartments, background, and shelf gaps. Confirm expected products and relevant variants are correct.")
        checked = st.checkbox("I have checked all lanes, exclusions, products, and variants on this side", value=side.coverage_confirmed, key=f"coverage_{context}")
        if st.button("Save Coverage Confirmation", disabled=not checked, key=f"save_coverage_{context}"):
            try:
                confirm_coverage(storage, baseline, side_id)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.rerun()
    st.caption("Coverage confirmed by a person" if side.coverage_confirmed else "Coverage is unconfirmed; a nonempty map does not prove completeness.")
    if not readonly and st.button("Approve Baseline", key=f"approve_{context}"):
        try:
            storage.approve(baseline.baseline_id, expected_revision=baseline.revision)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.rerun()
    with st.expander("Baseline Setup Diagnostics"):
        records = storage.load_attempts(baseline.baseline_id)
        st.caption("One-time baseline setup. Paid-provider usage is recorded when reported; unavailable cost or usage stays unknown. Mock/local external API cost is zero by definition. No recurring inspection cost projection.")
        if records:
            st.dataframe([{k: r[k] for k in ("attempt_id", "operation", "side_id", "success", "duration_seconds", "reused")} for r in records], hide_index=True)
            st.download_button("Download Diagnostics JSON", json.dumps(records, indent=2), file_name="baseline_attempts.json", mime="application/json")
            output = StringIO()
            writer = csv.DictWriter(output, fieldnames=sorted({k for r in records for k in r}))
            writer.writeheader()
            writer.writerows([{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in records])
            st.download_button("Download Diagnostics CSV", output.getvalue(), file_name="baseline_attempts.csv", mime="text/csv")


def _review_workspace(context):
    """Non-widget edit buffer survives position switches, never scope/revision changes."""
    key = "display_compliance_review_workspace"
    workspace = st.session_state.get(key)
    if workspace is None or workspace["context"] != context:
        if workspace is not None:
            old = workspace["context"]
            for widget_key in list(st.session_state):
                if any(widget_key.startswith(f"{prefix}_{old}") for prefix in ("name", "variants", "confirm", "bulk_select", "bulk_ack")):
                    st.session_state.pop(widget_key, None)
        carry = workspace.get("carry", {}) if workspace else {}
        workspace = dict(context=context, pending=carry.get("pending", {}) if carry.get("context") == context else {}, signature=None)
        st.session_state[key] = workspace
    return workspace


def _carry_review_edits(workspace, updated, side_id, saved_ids):
    workspace["carry"] = dict(context=f"{updated.baseline_id}_{updated.revision}_{side_id}",
                              pending={rid: raw for rid, raw in workspace["pending"].items() if rid not in saved_ids})


def _render_bulk_review(storage, baseline, side_id, context, labels, workspace):
    import json
    from .bulk_review import ReviewEdit, selected_issues, save_selected_reviews, confirm_selected_saved_products

    st.subheader("Bulk Product Review")
    st.caption("Edit products using Review Position above; pending edits are retained as you switch positions. Saving does not confirm products. Coverage and baseline approval remain separate.")
    selection_key, ack_key = f"bulk_select_{context}", f"bulk_ack_{context}"
    if st.button("Select All Positions", key=f"bulk_all_{context}"):
        st.session_state[selection_key] = list(labels)
    if st.button("Clear Selection", key=f"bulk_clear_{context}"):
        st.session_state[selection_key] = []
        st.session_state[ack_key] = False
    selected = st.multiselect("Selected Product Positions", options=list(labels), default=[],
                             format_func=lambda rid: labels[rid], key=selection_key)
    st.caption(f"Selected positions: {len(selected)} of {len(labels)}")
    side = next(s for s in baseline.sides if s.side_id == side_id)
    products = {p.product_id: p for p in baseline.products}
    regions = {r.region_id: r for r in side.regions}
    edits, errors = {}, {}
    for rid in selected:
        product = products.get(regions[rid].expected_product_id)
        raw = workspace["pending"].get(rid)
        try:
            edits[rid] = ReviewEdit(raw["name"], json.loads(raw["variants"])) if raw is not None else ReviewEdit(product.name if product else "", dict(product.attributes) if product else {})
        except (ValueError, TypeError):
            errors[rid] = "Invalid pending variant details; correct the JSON object before saving."
    issues = selected_issues(baseline, side_id, selected, edits)
    issues.update(errors)
    if issues:
        st.dataframe([{"Position": labels[rid], "Cannot confirm": reason} for rid, reason in issues.items()], hide_index=True)
    signature = (tuple(selected), json.dumps({rid: workspace["pending"].get(rid) for rid in selected}, sort_keys=True))
    if workspace["signature"] != signature:
        st.session_state[ack_key] = False
        workspace["signature"] = signature
    acknowledged = st.checkbox("I reviewed the selected saved products, variants, and their crops", value=False,
                               disabled=not selected or bool(issues), key=ack_key)
    if st.button("Save Selected Reviews", disabled=not selected or bool(errors), key=f"bulk_save_{context}"):
        try:
            updated = save_selected_reviews(storage, baseline, side_id, selected, edits)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            _carry_review_edits(workspace, updated, side_id, selected)
            st.rerun()
    if st.button("Confirm Selected Saved Products", disabled=not selected or bool(issues) or not acknowledged,
                 key=f"bulk_confirm_{context}"):
        try:
            updated = confirm_selected_saved_products(storage, baseline, side_id, selected, acknowledged=acknowledged, pending=edits)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            _carry_review_edits(workspace, updated, side_id, selected)
            st.rerun()


def _render_automatic_mapping(storage, baseline, side_id):
    """Primary automatic-first journey; only button actions execute providers."""
    from io import BytesIO
    from PIL import Image
    from .automatic_mapping import generate_placement_map, accept_mapping_draft
    from .vision_provider import MappingSettings, OpenAIAutomaticMappingProvider, MappingProviderFailure
    from .bulk_review import product_review_state

    side = next(s for s in baseline.sides if s.side_id == side_id)
    context = f"{baseline.baseline_id}_{side_id}_{baseline.revision}"
    draft_key = f"automatic_map_{baseline.baseline_id}_{side_id}"
    st.subheader("Placement Map")
    st.caption("Automatically locate front-facing product lanes and suggest visible identities. Review the entire photo before approval.")
    if baseline.status == "draft":
        try:
            try:
                secrets = st.secrets.to_dict()
            except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
                secrets = {}
            settings = MappingSettings.from_server(secrets)
        except ValueError as exc:
            st.warning(str(exc))
            settings = MappingSettings()
        reason = settings.unavailable_reason
        if reason:
            st.info(reason+" Manual corrections and saved maps remain available. Mock results are not an automatic mapping substitute.")
        enabled = st.checkbox("Enable automatic processing for this reference", value=False, disabled=bool(reason), key=f"auto_enabled_{context}")
        pending = st.session_state.get(draft_key)
        replace_review = st.checkbox("Explicitly regenerate and replace the saved or generated map after review", key=f"auto_replace_{context}") if side.regions or pending else False
        st.caption(f"One request, one image at most {settings.max_side}px on its longest side, model {settings.model}. No automatic retries or follow-up passes. External API charges may apply when enabled.")
        if st.button("Generate Placement Map", type="primary", disabled=bool(reason) or not enabled, key=f"generate_map_{context}"):
            try:
                if pending is not None and not replace_review:
                    st.info("Unsaved generated map retained; no new provider request. Explicitly regenerate to replace it.")
                else:
                    with st.spinner("Generating a placement map for review..."):
                        result = generate_placement_map(storage, baseline, side_id, OpenAIAutomaticMappingProvider(settings), regenerate=replace_review)
                    if result.reused:
                        st.info("Saved map reused; no provider request was made.")
                    else:
                        st.session_state[draft_key] = result
            except (OSError, ValueError, MappingProviderFailure) as exc:
                st.error(str(exc))
    generated = st.session_state.get(draft_key)
    if generated is not None and generated.baseline_revision != baseline.revision:
        st.warning("Unsaved generated map is from an earlier revision. Discard it before generating again; current saved work is preserved.")
    regions = generated.regions if generated is not None else side.regions
    products = generated.products if generated is not None else [p for p in baseline.products if p.reference_side_id == side_id]
    image_bytes = storage.load_side_reference_image_bytes(baseline, side_id)
    st.image(_mapping_preview(image_bytes=image_bytes, regions=regions), caption="Unsaved generated suggestions" if generated else "Saved placement map (numbered positions)", use_container_width=True)
    warnings = generated.warnings if generated else side.mapping_warnings
    for warning in warnings:
        st.warning(warning)
    provenance = generated.provenance if generated else side.mapping_provenance
    if provenance:
        st.caption(f"Source: {provenance.get('provider')} / {provenance.get('model')} ({provenance.get('execution_kind')}). Coverage reported by provider: {provenance.get('provider_coverage')}; human coverage confirmation is still required.")
        if provenance.get("execution_kind") == "mock":
            st.warning("MOCK/API-STUB map: software test data, not recognition of this photograph.")
    if regions:
        by_id = {p.product_id: p for p in products}
        st.dataframe([dict(Position=f"{i}. {r.label}", Product=by_id[r.expected_product_id].name if r.expected_product_id in by_id else "Unresolved",
                           Variants=str(by_id[r.expected_product_id].attributes) if r.expected_product_id in by_id else "",
                           State=product_review_state(by_id.get(r.expected_product_id)))
                      for i, r in enumerate(regions, 1)], hide_index=True, use_container_width=True)
        with st.expander("Product crop thumbnails"):
            with Image.open(BytesIO(image_bytes)) as image:
                crops, captions = [], []
                for i, region in enumerate(regions, 1):
                    if region.bbox:
                        x, y, w, h = region.bbox
                        crop = image.crop((x, y, x+w, y+h))
                        crop.thumbnail((160, 160))
                        crops.append(crop)
                        captions.append(f"{i}. {region.label}")
                if crops:
                    st.image(crops, caption=captions, width=120)
    if generated is not None and baseline.status == "draft":
        st.caption("Accepting saves a draft for product and coverage review. It does not approve the map.")
        st.info("Accept this generated draft before editing its products below. Until acceptance, the product review controls refer to the saved map.")
        if st.button("Accept Generated Map as Draft", disabled=generated.baseline_revision != baseline.revision, key=f"accept_map_{context}"):
            try:
                accept_mapping_draft(storage, baseline, generated)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.session_state.pop(draft_key, None)
                st.rerun()
        if st.button("Discard Unsaved Generated Map", key=f"discard_map_{context}"):
            st.session_state.pop(draft_key, None)
            st.rerun()
    if baseline.status == "draft" and generated is None:
        if st.checkbox("Open visual correction editor", key=f"open_visual_{context}"):
            from .visual_editor import render_visual_editor
            try:
                saved = render_visual_editor(storage, baseline, side_id)
            except (OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                if saved is not None:
                    st.rerun()
