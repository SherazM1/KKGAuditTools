"""Deterministic layout context and observed-vs-approved identity comparison.

No aliases, fuzzy similarity thresholds, product-specific rules, or AI summaries.
Exact formatting equivalence can pass; missing detail and unsupported identity
equivalence require review. Known material conflicts remain discrepancies.
"""
from decimal import Decimal
import re
import unicodedata

from .inspection_models import ComparisonResponse, ObservedComparison, PositionException
from .inspection_localization import validate_localization


def layout_context(positions):
    """Infer nonoverlapping row bands and lane order; numbering is never changed."""
    rows = []
    for p in sorted(positions, key=lambda p: (p.reference_box[1], p.reference_box[0], p.number)):
        x, y, w, h = p.reference_box
        if not rows or y >= max(q.reference_box[1]+q.reference_box[3] for q in rows[-1])-1e-9:
            rows.append([p])
        else:
            rows[-1].append(p)
    addresses = {}
    for r, row in enumerate(rows, 1):
        row.sort(key=lambda p: (p.reference_box[0], p.number))
        common_top = max(p.reference_box[1] for p in row)
        common_bottom = min(p.reference_box[1]+p.reference_box[3] for p in row)
        if common_bottom <= common_top or any(a.reference_box[0]+a.reference_box[2] > b.reference_box[0]+1e-9 for a, b in zip(row, row[1:])):
            return dict(kind="ambiguous", requires_review=True, rows=[], addresses={})
        for c, p in enumerate(row, 1):
            addresses[p.number] = dict(row=r, column_in_row=c)
    lengths = {len(row) for row in rows}
    aligned = len(lengths) == 1 and all(
        max(row[c].reference_box[0] for row in rows) < min(row[c].reference_box[0]+row[c].reference_box[2] for row in rows)
        for c in range(len(rows[0]))
    )
    return dict(kind="regular_grid" if aligned else "row_lanes", requires_review=False,
                row_count=len(rows), columns_per_row=[len(row) for row in rows],
                rows=[[p.number for p in row] for row in rows], addresses=addresses)


def normalize_key(value):
    return re.sub(r"[_\s]+", " ", unicodedata.normalize("NFKC", value).casefold().strip())


def normalize_value(value):
    text = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    text = text.translate(str.maketrans({"–": "-", "—": "-", "−": "-"}))
    number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    # Explicit USD evidence only. A bare number is not assumed to be dollars.
    money = re.fullmatch(r"(?:usd\s*|\$)?\s*("+number+r")(?:\s*usd)?(?:\s*(?:-|to)\s*(?:usd\s*|\$)?\s*("+number+r")(?:\s*usd)?)?", text)
    numeric = lambda n: format(Decimal(n.replace(",", "")).normalize(), "f")
    if money and ("$" in text or "usd" in text):
        return "usd:"+numeric(money.group(1))+("-"+numeric(money.group(2)) if money.group(2) else "")
    # Outside explicit currency, remove only thousands-group separators. Do
    # not collapse version/design identifiers such as 01 vs 1 or 2.0 vs 2.
    text = re.sub(number, lambda m: m.group().replace(",", ""), text)
    return re.sub(r"\s*-\s*", "-", text)


def evidence_comparison(expected, observed, *, known_identities=()):
    """Return equal/conflict/review; never guess an unregistered semantic alias."""
    if observed is None or not observed.strip() or normalize_key(observed) in {"unknown", "unreadable", "unclear", "not visible", "n/a", "?"}:
        return "review"
    a, b = normalize_value(expected), normalize_value(observed)
    if a == b:
        return "equal"
    if b in {normalize_value(name) for name in known_identities}:
        return "conflict"
    # Missing currency/unit evidence is not equality. Explicit unequal numbers
    # or equally specific differing words are material evidence, not a fuzzy score.
    nums_a, nums_b = re.findall(r"\d+(?:\.\d+)?", a), re.findall(r"\d+(?:\.\d+)?", b)
    if nums_a and nums_b and nums_a != nums_b:
        return "conflict"
    deaccent = lambda t: "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    if deaccent(a) == deaccent(b):
        return "review"  # No unapproved semantic/diacritic alias becomes a pass.
    words_a, words_b = re.findall(r"\w+", a), re.findall(r"\w+", b)
    if len(words_a) == len(words_b) and set(words_a)-set(words_b) and set(words_b)-set(words_a):
        return "conflict"
    return "review"


def compare_observations(positions, evidence: ObservedComparison):
    evidence.validate(positions)
    layout = reviewed_layout(positions)
    localization = validate_localization(positions, evidence, layout)
    observations = {o.number: o for o in evidence.observations}
    known_names = [p.name for p in positions]
    checked, unresolved, exceptions, reasons = [], [], [], {}
    for expected in positions:
        observed = observations[expected.number]
        positional = localization["positions"][expected.position_id]
        issues, missing = [], []
        if positional["state"] != "verified":
            missing.extend(positional["reasons"] or ["Positional correspondence is unverified"])
        elif observed.state == "empty":
            checked.append(expected.position_id)
            exceptions.append(PositionException(expected.position_id, "empty", "Corresponding lane observed empty"))
            continue
        elif observed.state == "unable_to_verify":
            missing.append("Product or variants obscured/unreadable")
        else:
            identity = evidence_comparison(expected.name, observed.identity, known_identities=known_names)
            if identity == "conflict":
                issues.append("Observed identity: "+observed.identity)
            elif identity == "review":
                missing.append("Identity evidence is incomplete or unsupported")
            values = {}
            for key, value in observed.variants.items():
                normalized = normalize_key(key)
                if normalized in values:
                    raise ValueError("Ambiguous duplicate observed variant keys.")
                values[normalized] = value
            for key, value in expected.variants.items():
                result = evidence_comparison(value, values.get(normalize_key(key)))
                if result == "conflict":
                    issues.append(f"{key}: {values[normalize_key(key)]}")
                elif result == "review":
                    missing.append(f"{key} missing/unverified")
            # Only the explicitly reviewed required attributes affect conformity.
            # Incidental/promotional fields remain evidence but are not mandatory.
        if issues:
            checked.append(expected.position_id)
            exceptions.append(PositionException(expected.position_id, "wrong_product", "; ".join(issues)[:240]))
        elif missing:
            unresolved.append(expected.position_id)
            exceptions.append(PositionException(expected.position_id, "unable_to_verify", "; ".join(missing)[:240]))
        else:
            checked.append(expected.position_id)
        if issues or missing:
            reasons[str(expected.number)] = issues+missing
    outcome = "mismatch" if any(e.kind != "unable_to_verify" for e in exceptions) else "needs_review" if unresolved else "match"
    correspondence = "established" if localization["established"] else "unavailable" if evidence.correspondence == "unavailable" else "uncertain"
    result = ComparisonResponse(outcome, "incomplete" if unresolved else "complete", correspondence,
                                tuple(checked), tuple(unresolved), tuple(exceptions), evidence.usage, evidence.request_id, evidence.observations,
                                evidence.correspondence, dict(saved_layout_valid=not layout["requires_review"], layout_reasons=layout.get("reasons", []),
                                    affected_positions=[p.number for p in positions if p.position_id in unresolved or any(e.position_id == p.position_id for e in exceptions)],
                                    comparison_reasons=reasons, localization=localization,
                                    backend_correspondence=correspondence), evidence.localization, evidence.row_spans)
    result.validate({p.position_id for p in positions})
    return result


def reviewed_layout(positions):
    """Read saved addresses only; never infer rows from crop geometry."""
    def invalid(reason):
        return dict(
            kind="invalid_control",
            requires_review=True,
            rows=[],
            addresses={},
            reasons=[reason],
        )

    if not positions:
        return invalid("Saved structural assignments are empty")

    addresses, groups, numbers = {}, {}, set()
    for p in positions:
        if (
            type(p.number) is not int
            or p.number < 1
            or p.number in numbers
        ):
            return invalid("Missing/duplicate saved position number")

        if (
            type(p.group) is not int
            or type(p.lane) is not int
            or min(p.group, p.lane) < 1
            or (p.group, p.lane) in addresses
        ):
            return invalid(
                "Missing/duplicate saved structural assignment"
            )

        numbers.add(p.number)
        addresses[(p.group, p.lane)] = p.number
        groups.setdefault(p.group, []).append(p)

    group_numbers = sorted(groups)
    if group_numbers != list(range(1, len(groups) + 1)):
        return invalid("Saved groups must be contiguous starting at 1")

    rows = []
    for group in group_numbers:
        ordered = sorted(groups[group], key=lambda p: p.lane)
        if [p.lane for p in ordered] != list(
            range(1, len(ordered) + 1)
        ):
            return invalid(
                f"Group {group}: saved lanes must be contiguous "
                "starting at 1"
            )
        rows.append([p.number for p in ordered])

    return dict(
        kind="reviewed_groups",
        requires_review=False,
        rows=rows,
        row_count=len(rows),
        columns_per_row=[len(row) for row in rows],
        addresses={
            p.number: dict(row=p.group, column_in_row=p.lane)
            for p in positions
        },
        reasons=[],
    )
