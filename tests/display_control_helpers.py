"""Explicit structural-review fixtures for tests that approve saved identities."""
from display_compliance.comparison_control import control_rows, save_control_draft
from display_compliance.lifecycle import confirm_coverage


def reviewed_structure(store, baseline):
    for side in baseline.sides:
        rows, _ = control_rows(baseline, side)
        baseline = save_control_draft(store, baseline, side.side_id, rows, numbering_acknowledged=True)
        baseline = confirm_coverage(store, baseline, side.side_id)
    return baseline
