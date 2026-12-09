"""Atomic selected-position review actions. No recognition or generation dependencies."""
from dataclasses import dataclass, replace

from .lifecycle import reviewed_product
from .models import DisplayBaseline, ProductIdentity
from .storage import LocalBaselineStorage, StaleBaselineRevisionError, validate_baseline


@dataclass(frozen=True)
class ReviewEdit:
    name: str
    attributes: dict[str, str]

    def __post_init__(self):
        if type(self.name) is not str or not isinstance(self.attributes, dict) or any(
            type(k) is not str or type(v) is not str for k, v in self.attributes.items()
        ):
            raise ValueError("Product name and variants must be strings (variants as a JSON object).")


def confirmation_issue(product: ProductIdentity | None, side_id: str, position_id: str) -> str | None:
    if product is None:
        return "No saved product identity; enter and save a correction first."
    if (product.reference_side_id, product.reference_region_id) != (side_id, position_id):
        return "Saved product association does not match this position."
    if not product.name.strip():
        return "Empty saved product name."
    if product.source == "mock" or product.name.upper().startswith(("MOCK", "API-STUB")):
        return "Mock-only identity; enter and save an actual product correction."
    if product.unresolved:
        return "Unresolved identity; enter and save a valid manual correction."
    if product.source not in {"manual", "ai"} or not isinstance(product.attributes, dict) or any(
        type(k) is not str or type(v) is not str for k, v in product.attributes.items()
    ):
        return "Invalid saved identity or variant details."
    return None


def product_review_state(product: ProductIdentity | None) -> str:
    """Use the same three states in the overview and individual review."""
    if product is None or not product.name.strip() or product.unresolved or product.source == "mock" or product.name.upper().startswith(("MOCK", "API-STUB")):
        return "Unresolved / needs correction"
    return "Confirmed" if product.confirmed else "Suggested / awaiting confirmation"


def selected_issues(baseline: DisplayBaseline, side_id: str, position_ids: list[str],
                    pending: dict[str, ReviewEdit] | None = None) -> dict[str, str]:
    side = next((s for s in baseline.sides if s.side_id == side_id), None)
    if side is None:
        raise ValueError("Unknown baseline side.")
    regions = {r.region_id: r for r in side.regions}
    products = {p.product_id: p for p in baseline.products}
    issues = {}
    for rid in position_ids:
        if rid not in regions:
            raise ValueError("Selected position does not belong to this side.")
        product = products.get(regions[rid].expected_product_id)
        edit = (pending or {}).get(rid)
        if edit is not None and (product is None or edit.name.strip() != product.name or edit.attributes != product.attributes):
            issues[rid] = "Unsaved changes; Save Selected Reviews first."
        else:
            reason = confirmation_issue(product, side_id, rid)
            if reason:
                issues[rid] = reason
    return issues


def _current_selection(storage, baseline, side_id, position_ids):
    if not isinstance(position_ids, list) or not position_ids or any(type(rid) is not str for rid in position_ids) or len(set(position_ids)) != len(position_ids):
        raise ValueError("Select one or more unique product positions.")
    current = storage.load_baseline(baseline.baseline_id)
    if current.revision != baseline.revision:
        raise StaleBaselineRevisionError("Review revision is stale; reload before saving or confirming.")
    if current.status != "draft":
        raise ValueError("Only draft baselines can be reviewed.")
    validate_baseline(current)
    side = next((s for s in current.sides if s.side_id == side_id), None)
    if side is None or not set(position_ids).issubset({r.region_id for r in side.regions}):
        raise ValueError("Selected positions must belong to the selected baseline side.")
    # A correction may not repurpose a shared/foreign product and mutate another lane.
    selected_products = {r.expected_product_id: r.region_id for r in side.regions if r.region_id in position_ids and r.expected_product_id}
    for s in current.sides:
        for r in s.regions:
            if r.expected_product_id in selected_products and (s.side_id, r.region_id) != (side_id, selected_products[r.expected_product_id]):
                raise ValueError("Selected product is shared with another position; correct its association first.")
    return current, side


def save_selected_reviews(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str,
                          position_ids: list[str], edits: dict[str, ReviewEdit]) -> DisplayBaseline:
    """Validate and compose all corrections, then perform exactly one guarded write."""
    current, side = _current_selection(storage, baseline, side_id, position_ids)
    if not isinstance(edits, dict) or set(edits) != set(position_ids) or any(not isinstance(e, ReviewEdit) for e in edits.values()):
        raise ValueError("Every selected position must have exactly one review edit.")
    products = {p.product_id: p for p in current.products}
    replacements, associations = {}, {}
    for region in side.regions:
        if region.region_id not in edits:
            continue
        edit = edits[region.region_id]
        old = products.get(region.expected_product_id)
        if old and (old.reference_side_id, old.reference_region_id) != (side_id, region.region_id):
            raise ValueError("Saved product association does not match this position.")
        product = reviewed_product(old, side_id, region.region_id,
                                   edit.name, edit.attributes, False)
        if old and edit.name.strip() == old.name and edit.attributes == old.attributes and (old.source == "mock" or old.unresolved):
            # Saving an untouched suggestion is not a manual identity correction.
            product = replace(product, source=old.source, unresolved=old.unresolved)
        replacements[product.product_id] = product
        associations[region.region_id] = product.product_id
    updated = replace(current, revision=current.revision+1,
                      products=[replacements.pop(p.product_id, p) for p in current.products]+list(replacements.values()),
                      sides=[replace(s, regions=[replace(r, expected_product_id=associations.get(r.region_id, r.expected_product_id))
                                                for r in s.regions]) if s.side_id == side_id else s for s in current.sides])
    return storage.save_draft_update(updated, expected_revision=baseline.revision)


def confirm_selected_saved_products(storage: LocalBaselineStorage, baseline: DisplayBaseline, side_id: str,
                                    position_ids: list[str], *, acknowledged: bool,
                                    pending: dict[str, ReviewEdit] | None = None) -> DisplayBaseline:
    """All-or-nothing confirmation of saved values, never of pending corrections."""
    current, side = _current_selection(storage, baseline, side_id, position_ids)
    if acknowledged is not True:
        raise ValueError("Acknowledge reviewing the selected saved products and their crops first.")
    if pending is not None and (not isinstance(pending, dict) or any(not isinstance(e, ReviewEdit) for e in pending.values())):
        raise ValueError("Invalid pending reviews; save valid changes first.")
    issues = selected_issues(current, side_id, position_ids, pending)
    if issues:
        raise ValueError("No products confirmed. " + "; ".join(f"{rid}: {reason}" for rid, reason in issues.items()))
    ids = {r.expected_product_id for r in side.regions if r.region_id in position_ids}
    updated = replace(current, revision=current.revision+1,
                      products=[replace(p, confirmed=True) if p.product_id in ids else p for p in current.products])
    return storage.save_draft_update(updated, expected_revision=baseline.revision)
