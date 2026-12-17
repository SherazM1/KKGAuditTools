"""Explicit structural-review fixtures for tests that approve saved identities."""
from display_compliance.comparison_control import control_rows, save_control_draft
from display_compliance.lifecycle import confirm_coverage
from dataclasses import asdict, replace


def localized_evidence(positions, evidence):
    """Synthetic physical-slot geometry for stubs; never a detection accuracy claim."""
    groups = sorted({p.group for p in positions})
    lengths = {group: sum(p.group == group for p in positions) for group in groups}
    slots = {p.number: p for p in positions}
    observations = []
    for observation in evidence.observations:
        slot = slots[observation.number]
        width, height = .9/lengths[slot.group], .9/len(groups)
        box = (.05+(slot.lane-1+.08)*width, .05+(groups.index(slot.group)+.08)*height, .84*width, .84*height)
        observations.append(replace(observation, box=box, location_state="located", surface="front_slot", location_reasons=()))
    def row(group):
        return dict(state="located", numbers=[p.number for p in sorted(positions, key=lambda p: p.lane) if p.group == group])
    spans = []
    for index,group in enumerate(groups):
        top,bottom = .05+index*.9/len(groups),.05+(index+1)*.9/len(groups)
        spans.append(dict(group=group,top_left=[.05,top],top_right=[.95,top],
                          bottom_left=[.05,bottom],bottom_right=[.95,bottom],visibility="located",reasons=[]))
    return replace(evidence, observations=tuple(observations), row_spans=tuple(spans), localization=dict(
        coordinate_space="normalized_production_xywh_top_left", boundary=[[.05,.05],[.95,.05],[.95,.95],[.05,.95]],
        scope="front_facing", first_row=row(groups[0]), last_row=row(groups[-1]), reasons=[]))


def observation_wire(evidence):
    data = dict(correspondence=evidence.correspondence, localization=evidence.localization, row_spans=evidence.row_spans, observations=[])
    for observation in evidence.observations:
        row = asdict(observation)
        row["variants"] = [dict(key=k, value=v) for k, v in observation.variants.items()]
        data["observations"].append(row)
    return data


def reviewed_structure(store, baseline):
    for side in baseline.sides:
        rows, _ = control_rows(baseline, side)
        baseline = save_control_draft(store, baseline, side.side_id, rows, numbering_acknowledged=True)
        baseline = confirm_coverage(store, baseline, side.side_id)
    return baseline
