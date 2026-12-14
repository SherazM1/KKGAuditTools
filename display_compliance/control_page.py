"""Local spatial review of a saved position map; no provider or generation calls."""
import json
import streamlit as st

from .comparison_control import (
    control_rows, spatial_preview, build_control, validate_control, successor_draft,
    apply_review_edits, approve_reviewed_control, save_reviewed_side,
)


def render_control_review(storage, baseline, side_id):
    side = next(s for s in baseline.sides if s.side_id == side_id)
    st.subheader("Review Physical Layout and Comparison Control")
    if baseline.status == "approved":
        try:
            control = validate_control(baseline, side)
        except ValueError as exc:
            st.warning(str(exc))
            st.caption("The historical approved baseline stays unchanged. Reuse its saved products, IDs, numbering and geometry in an explicitly reviewed successor; no paid regeneration.")
            if st.button("Review Successor Control", key=f"control_successor_{baseline.baseline_id}_{side_id}"):
                try:
                    successor = successor_draft(storage, baseline)
                except (OSError, ValueError) as error:
                    st.error(str(error))
                else:
                    st.session_state["display_compliance_pending_selection"] = successor.baseline_id
                    st.rerun()
        else:
            st.markdown(spatial_preview(control["positions"]), unsafe_allow_html=True)
            st.caption(f"Approved control {control['version']} · {control['fingerprint'][:12]} · read-only")
        return
    rows, warnings = control_rows(baseline, side)
    if not rows:
        st.info("Generate and accept placement positions before reviewing the comparison control.")
        return
    for warning in warnings:
        st.warning(warning)
    context = f"{baseline.baseline_id}_{baseline.revision}_{side_id}"
    st.caption("Group/row order runs top-to-bottom; lanes run left-to-right within each group. Unequal row lengths and overlapping crop rectangles are allowed. Correct group/lane cells without redrawing boxes. Position numbers never change.")
    st.caption("Edit actual names and variants here, and explicitly choose required comparison keys as a JSON list. All variant data is retained; incidental promotional text is not mandatory by default. Product name is always required.")
    data = [{**row, "variants": json.dumps(row["variants"], ensure_ascii=False), "required_attributes": json.dumps(row["required_attributes"], ensure_ascii=False)} for row in rows]
    edited = st.data_editor(data, hide_index=True, disabled=["position_id", "number", "reference_box"],
                           column_config={"position_id": None, "reference_box": None,
                                          "name": st.column_config.TextColumn("Expected product"),
                                          "variants": st.column_config.TextColumn("All variant values (JSON object)"),
                                          "required_attributes": st.column_config.TextColumn("Required comparison keys (JSON list)"),
                                          "group": st.column_config.NumberColumn("Physical group / row", min_value=1, step=1),
                                          "lane": st.column_config.NumberColumn("Lane in group", min_value=1, step=1)},
                           key=f"control_editor_{context}")
    if not isinstance(edited, list):
        st.error(
            "The layout editor returned an unsupported format."
            "Approval is blocked to protect the edits."
        )
        return
    parsed, errors = [], []
    for row in edited:
        try:
            parsed.append({**row, "variants": json.loads(row["variants"]), "required_attributes": json.loads(row["required_attributes"])})
        except (ValueError, TypeError):
            errors.append(f"Position {row.get('number')}: variants must be a JSON object and required attributes a JSON list.")
    preview_baseline = baseline
    if not errors:
        try:
            preview_baseline = apply_review_edits(baseline, side_id, parsed)
            st.markdown(spatial_preview(parsed), unsafe_allow_html=True)
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    # Acknowledgements are for the exact visible revision and edited control.
    signature = json.dumps(edited, sort_keys=True, ensure_ascii=False)
    sigkey = f"control_signature_{context}"
    ackkeys = [f"control_products_{context}", f"control_coverage_{context}", f"control_order_{context}"]
    if st.session_state.get(sigkey) != signature:
        st.session_state[sigkey] = signature
        for key in ackkeys:
            st.session_state[key] = False
    products_ack = st.checkbox("I reviewed all product identities, required variants and their crops", key=ackkeys[0])
    coverage_ack = st.checkbox("I reviewed complete physical coverage and every group/lane assignment", key=ackkeys[1])
    numbering_conflict = False
    physical_order = []
    if not errors:
        try:
            candidate = build_control(
                preview_baseline,
                side,
                parsed,
                numbering_acknowledged=True,
            )
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
        else:
            numbering_conflict = candidate["numbering_conflict"]
            physical_order = [
                row["number"]
                for row in sorted(
                    candidate["positions"],
                    key=lambda row: (row["group"], row["lane"]),
                )
            ]

    order_ack = False
    if numbering_conflict:
        st.warning(
            f"Physical reading order is {physical_order}. "
            "Existing position numbers will remain unchanged."
        )
        order_ack = st.checkbox(
            "I reviewed this physical order and accept keeping "
            "the existing position numbers",
            key=ackkeys[2],
        )
    if not errors:
        try:
            control = build_control(preview_baseline, side, parsed, numbering_acknowledged=order_ack)
            if control["numbering_conflict"]:
                st.warning("Numbering/order conflict is explicitly acknowledged. Existing numbers will be preserved in the saved physical order.")
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
    workspace = st.session_state.get("display_compliance_review_workspace", {})
    if workspace.get("context") == context:
        from .bulk_review import ReviewEdit, selected_issues
        pending = {}
        for rid, raw in workspace.get("pending", {}).items():
            try:
                pending[rid] = ReviewEdit(raw["name"], json.loads(raw["variants"]))
            except (ValueError, TypeError):
                errors.append(f"Position ID {rid}: save/correct pending edits in the optional product reviewer first.")
        if pending:
            issues = selected_issues(baseline, side_id, list(pending), pending)
            for rid, reason in issues.items():
                if "Unsaved" in reason:
                    number = next((i for i, r in enumerate(side.regions, 1) if r.region_id == rid), rid)
                    errors.append(f"Position {number}: pending edits in the optional reviewer must be saved first.")
    for error in errors:
        st.warning(error)
    disabled = bool(errors) or not products_ack or not coverage_ack
    if len(baseline.sides) > 1 and st.button("Save Reviewed Side", disabled=disabled, key=f"control_save_side_{context}"):
        try:
            save_reviewed_side(storage, baseline, side_id, parsed, products_acknowledged=products_ack,
                               coverage_acknowledged=coverage_ack, numbering_acknowledged=order_ack)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.rerun()
    if st.button("Approve and Save Reviewed Control", disabled=disabled, type="primary", key=f"control_approve_{context}"):
        try:
            approve_reviewed_control(storage, baseline, side_id, parsed, products_acknowledged=products_ack,
                                     coverage_acknowledged=coverage_ack, numbering_acknowledged=order_ack)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.rerun()
