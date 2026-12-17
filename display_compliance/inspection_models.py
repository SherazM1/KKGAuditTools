"""Typed side-photo comparison contract; every position requires explicit accounting."""
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Protocol

PROMPT_VERSION = "physical-row-spans-v8"
SCHEMA_VERSION = "row-span-observations-v4"
CHECKER_VERSION = "row-span-position-checker-v7"
CONFIG_VERSION = "row-span-inspection-v7"
REFERENCE_MODE = "structured_map_only"
IMAGE_VERSION = "oriented-rgb-jpeg90-v1"
MAX_POSITIONS = 160
MAX_RESPONSE_BYTES = 128000  # Bounded additional geometry; no output-cap change.


@dataclass(frozen=True)
class PreparedInspectionImage:
    fingerprint: str
    normalized: bytes
    submitted: bytes
    original_size: tuple[int, int]
    submitted_size: tuple[int, int]


@dataclass(frozen=True)
class ExpectedPosition:
    position_id: str
    number: int
    name: str
    variants: dict[str, str]
    reference_box: tuple[float, float, float, float]
    group: int = 0
    lane: int = 0


@dataclass(frozen=True)
class NeutralSlot:
    number: int
    group: int
    lane: int
    reference_box: tuple[float, float, float, float]
    required_attributes: tuple[str, ...]


@dataclass(frozen=True)
class ObservationRequest:
    """Provider boundary has no expected names, values, product IDs, or side labels."""
    production: PreparedInspectionImage
    reference_dimensions: tuple[int, int]
    positions: tuple[NeutralSlot, ...]
    configuration: dict
    reference_mode: str = REFERENCE_MODE

    def validate_layout(self):
        from .inspection_evidence import reviewed_layout
        if self.reference_mode != REFERENCE_MODE or not isinstance(self.positions, tuple) or not 1 <= len(self.positions) <= MAX_POSITIONS or any(not isinstance(p, NeutralSlot) for p in self.positions) or reviewed_layout(self.positions)["requires_review"]:
            raise ValueError("Neutral observations require valid saved physical slots.")
        if not isinstance(self.reference_dimensions, tuple) or len(self.reference_dimensions) != 2 or any(type(v) is not int or v <= 0 for v in self.reference_dimensions):
            raise ValueError("Neutral layout dimensions are invalid.")
        for slot in self.positions:
            if type(slot.number) is not int or not 1 <= slot.number <= MAX_POSITIONS or not isinstance(slot.required_attributes, tuple) or len(slot.required_attributes) > 20 or any(type(k) is not str or not k.strip() or len(k) > 80 for k in slot.required_attributes):
                raise ValueError("Neutral slot numbers/attribute keys exceed schema limits.")
            box = slot.reference_box
            if not isinstance(box, tuple) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
                raise ValueError("Neutral slot geometry must be finite normalized xywh.")
            x, y, w, h = box
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > 1+1e-9 or y+h > 1+1e-9:
                raise ValueError("Neutral slot geometry is outside the reference layout.")
        if len({p.number for p in self.positions}) != len(self.positions):
            raise ValueError("Neutral slot numbers must be unique.")


@dataclass(frozen=True)
class ComparisonRequest:
    baseline_id: str
    baseline_revision: int
    baseline_fingerprint: str
    side_id: str
    positions: tuple[ExpectedPosition, ...]
    reference_dimensions: tuple[int, int]  # Saved layout coordinate dimensions, not an image.
    production: PreparedInspectionImage
    configuration: dict
    reference_mode: str = REFERENCE_MODE
    control_fingerprint: str = ""

    def __post_init__(self):
        self.validate_layout()

    def neutral(self):
        self.validate_layout()
        request = ObservationRequest(
            production=self.production,
            reference_dimensions=self.reference_dimensions,
            positions=tuple(
                NeutralSlot(
                    number=p.number,
                    group=p.group,
                    lane=p.lane,
                    reference_box=p.reference_box,
                    required_attributes=tuple(p.variants),
                )
                for p in self.positions
            ),
            configuration=self.configuration,
            reference_mode=self.reference_mode,
        )
        request.validate_layout()
        return request

    def validate_layout(self):
        """Reject missing/ambiguous map locations before any paid work or pass."""
        if self.reference_mode != REFERENCE_MODE:
            raise ValueError("Inspection requires structured-map-only reference data.")
        if type(self.control_fingerprint) is not str or len(self.control_fingerprint) != 64 or any(c not in "0123456789abcdef" for c in self.control_fingerprint):
            raise ValueError("Inspection requires a reviewed saved control fingerprint.")
        if not isinstance(self.reference_dimensions, tuple) or len(self.reference_dimensions) != 2 or any(type(v) is not int or v <= 0 for v in self.reference_dimensions):
            raise ValueError("Saved reference-layout dimensions are missing or invalid.")
        if not isinstance(self.positions, tuple) or not 1 <= len(self.positions) <= MAX_POSITIONS:
            raise ValueError("A nonempty bounded approved position map is required.")
        ids, numbers, boxes = set(), set(), []
        for p in self.positions:
            if not isinstance(p, ExpectedPosition) or type(p.position_id) is not str or not p.position_id or p.position_id in ids:
                raise ValueError("Approved map position IDs must be present and unique.")
            if (
                type(p.number) is not int
                or not 1 <= p.number <= MAX_POSITIONS
                or p.number in numbers
            ):
                raise ValueError(
                    "Approved map position numbers must be unique "
                    f"integers from 1 to {MAX_POSITIONS}."
                )
            if type(p.name) is not str or not p.name.strip() or not isinstance(p.variants, dict) or any(type(k) is not str or type(v) is not str for k, v in p.variants.items()):
                raise ValueError("Approved product identity/variant data is invalid.")
            box = p.reference_box
            if not isinstance(box, tuple) or len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
                raise ValueError("Approved map requires finite normalized layout geometry.")
            x, y, w, h = box
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > 1+1e-9 or y+h > 1+1e-9:
                raise ValueError("Approved map geometry is empty or outside reference-layout bounds.")
            if w*self.reference_dimensions[0] < 1-1e-9 or h*self.reference_dimensions[1] < 1-1e-9:
                raise ValueError("Approved map geometry is smaller than a reference-layout pixel.")
            ids.add(p.position_id)
            numbers.add(p.number)
            boxes.append(box)
        from .inspection_evidence import reviewed_layout
        if reviewed_layout(self.positions)["requires_review"]:
            raise ValueError("Inspection requires complete unique saved group/lane assignments.")


@dataclass(frozen=True)
class PositionException:
    position_id: str
    kind: str
    observed: str


@dataclass(frozen=True)
class PositionObservation:
    number: int
    identity: str | None
    variants: dict[str, str | None]
    state: str  # observed, empty, unable_to_verify
    location_state: str = "unlocatable"
    box: tuple[float, float, float, float] | None = None
    surface: str = "uncertain"
    location_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObservedComparison:
    """Provider evidence only: no provider-authored match or checked-ID shortcut."""
    correspondence: str
    observations: tuple[PositionObservation, ...]
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    localization: dict = field(default_factory=dict)
    row_spans: tuple[dict, ...] = ()  # Raw production geometry, never inferred for historical results.

    @classmethod
    def from_json(cls, text):
        if type(text) is not str or len(text.encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("Missing or oversized position observations.")
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate observation field.")
                obj[key] = value
            return obj
        try:
            data = json.loads(text, object_pairs_hook=unique_object)
            if not isinstance(data, dict) or set(data) != {"correspondence", "observations", "localization", "row_spans"}:
                raise ValueError("Per-position observed evidence is required; overall match assertions are unsupported.")
            if not isinstance(data["observations"], list) or not 1 <= len(data["observations"]) <= MAX_POSITIONS:
                raise ValueError("Explicit bounded observations are required.")
            if not isinstance(data["row_spans"], list) or not 1 <= len(data["row_spans"]) <= MAX_POSITIONS:
                raise ValueError("Explicit bounded row spans are required.")
            observations = []
            for item in data["observations"]:
                if not isinstance(item, dict) or set(item) != {"number", "identity", "variants", "state", "location_state", "box", "surface", "location_reasons"}:
                    raise ValueError("Malformed position observation.")
                if not isinstance(item["variants"], list) or len(item["variants"]) > 20:
                    raise ValueError("Malformed observed variants.")
                variants = {}
                for pair in item["variants"]:
                    if not isinstance(pair, dict) or set(pair) != {"key", "value"} or type(pair["key"]) is not str or pair["key"] in variants:
                        raise ValueError("Malformed or duplicate observed variant.")
                    variants[pair["key"]] = pair["value"]
                observations.append(PositionObservation(item["number"], item["identity"], variants, item["state"],
                    item["location_state"], item["box"], item["surface"], item["location_reasons"]))
            return cls(data["correspondence"], tuple(observations), localization=data["localization"], row_spans=tuple(data["row_spans"]))
        except (TypeError, KeyError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("Malformed per-position observations.") from exc

    def validate(self, positions):
        if self.correspondence not in ("established", "uncertain", "unavailable"):
            raise ValueError("Invalid observed correspondence.")
        if not isinstance(self.observations, tuple) or len(self.observations) != len(positions):
            raise ValueError("Every expected position needs exactly one observation.")
        expected, seen = {p.number for p in positions}, set()
        for observation in self.observations:
            if not isinstance(observation, PositionObservation) or type(observation.number) is not int or observation.number not in expected or observation.number in seen:
                raise ValueError("Unknown, missing, or duplicate position observation.")
            seen.add(observation.number)
            if observation.state not in ("observed", "empty", "unable_to_verify"):
                raise ValueError("Invalid observed state.")
            if observation.identity is not None and (type(observation.identity) is not str or len(observation.identity) > 240):
                raise ValueError("Invalid observed identity.")
            if not isinstance(observation.variants, dict) or len(observation.variants) > 20:
                raise ValueError("Invalid observed variant evidence.")
            if any(type(k) is not str or not k.strip() or len(k) > 80 or (v is not None and (type(v) is not str or len(v) > 160)) for k, v in observation.variants.items()):
                raise ValueError("Invalid observed variant values.")
            if observation.state == "observed" and (not observation.identity or not observation.identity.strip()):
                raise ValueError("Observed products require a readable identity.")
            if observation.state == "empty" and (observation.identity is not None or observation.variants):
                raise ValueError("Empty positions cannot also contain observed product evidence.")
        if len(json.dumps(asdict(self), allow_nan=False).encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("Position observations are too large.")


@dataclass(frozen=True)
class ComparisonResponse:
    outcome: str
    coverage: str
    correspondence: str
    checked: tuple[str, ...]
    unresolved: tuple[str, ...]
    exceptions: tuple[PositionException, ...]
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    observations: tuple[PositionObservation, ...] = ()  # Persisted provider evidence, never inferred from expectations.
    provider_correspondence: str | None = None
    backend_validation: dict = field(default_factory=dict)
    localization: dict = field(default_factory=dict)
    row_spans: tuple[dict, ...] = ()

    def validate(self, expected_ids):
        if self.outcome not in ("match", "mismatch", "needs_review") or self.coverage not in ("complete", "incomplete", "uncertain") or self.correspondence not in ("established", "uncertain", "unavailable"):
            raise ValueError("Invalid inspection outcome/coverage/correspondence.")
        if not isinstance(self.checked, tuple) or not isinstance(self.unresolved, tuple):
            raise ValueError("Position accounting must be explicit lists.")
        accounted = self.checked + self.unresolved
        if any(type(x) is not str for x in accounted) or len(set(accounted)) != len(accounted) or set(accounted) != set(expected_ids):
            raise ValueError("Unknown, omitted, or duplicate position accounting.")
        if not isinstance(self.exceptions, tuple) or len(self.exceptions) > len(expected_ids):
            raise ValueError("Invalid exception accounting.")
        ids, mismatches, unresolved = set(), set(), set()
        for e in self.exceptions:
            if not isinstance(e, PositionException) or type(e.position_id) is not str or e.position_id in ids or e.position_id not in expected_ids:
                raise ValueError("Unknown or duplicate exception position.")
            ids.add(e.position_id)
            if e.kind not in ("wrong_product", "empty", "unable_to_verify") or type(e.observed) is not str or len(e.observed) > 240:
                raise ValueError("Invalid exception kind or observed difference.")
            (unresolved if e.kind == "unable_to_verify" else mismatches).add(e.position_id)
        if unresolved != set(self.unresolved) or not mismatches.issubset(self.checked):
            raise ValueError("Exceptions disagree with checked/unresolved accounting.")
        from .inspection_localization import DECISION_VERSION, VERIFICATION_CHECKS
        if not isinstance(self.backend_validation, dict):
            raise ValueError("Backend validation must be an object.")
        verification = self.backend_validation.get("localization", {})
        if not isinstance(verification, dict):
            raise ValueError("Localization verification must be an object.")
        states = verification.get("positions", {})
        if not isinstance(states, dict) or any(not isinstance(state, dict) for state in states.values()):
            raise ValueError("Position verification records must be objects.")
        if verification.get("decision_version") != DECISION_VERSION or set(states) != set(expected_ids):
            raise ValueError("Explicit current position verification is required for every position.")
        position_numbers = [state.get("number") for state in states.values()]
        if any(type(number) is not int for number in position_numbers):
            raise ValueError("Position verification addresses must be integers.")
        numbers = set(position_numbers)
        if len(numbers) != len(expected_ids):
            raise ValueError("Position verification addresses must be complete and unique.")
        global_state = verification.get("global_verification", {})
        if not isinstance(global_state, dict):
            raise ValueError("Global verification must be an object.")
        row_states = verification.get("rows", {})
        if not isinstance(row_states, dict) or any(not isinstance(row, dict) for row in row_states.values()):
            raise ValueError("Row verification records must be objects.")
        if global_state.get("state") not in ("verified", "unverified") or not row_states:
            raise ValueError("Explicit global and row verification are required.")
        row_members = []
        verified_row_members = set()
        for row in row_states.values():
            if row.get("state") not in ("verified", "unverified") or not isinstance(row.get("positions"), list):
                raise ValueError("Invalid row verification.")
            positions = row["positions"]
            if any(type(number) is not int for number in positions):
                raise ValueError("Row verification positions must be integers.")
            if len(set(positions)) != len(positions):
                raise ValueError("Row verification positions must be unique within each row.")
            row_members.extend(positions)
            if row["state"] == "verified":
                verified_row_members.update(positions)
        if len(set(row_members)) != len(row_members):
            raise ValueError("Row verification positions must be unique across rows.")
        if len(row_members) != len(numbers) or set(row_members) != numbers:
            raise ValueError("Rows must account for every verification address exactly once.")
        for state in states.values():
            if (state.get("state") not in ("verified", "unverified")
                    or not isinstance(state.get("reasons"), list)
                    or not isinstance(state.get("dependencies"), list)
                    or any(type(n) is not int or n not in numbers for n in state["dependencies"])):
                raise ValueError("Invalid position verification state/reasons/dependencies.")
            if state["state"] == "verified":
                checks = state.get("checks")
                if not isinstance(checks, list) or any(type(entry) is not str for entry in checks):
                    raise ValueError("Verified positions require structural checks as a list of strings.")
                if (state["reasons"] or set(checks) != set(VERIFICATION_CHECKS)
                        or state["number"] not in verified_row_members):
                    raise ValueError("Verified positions require affirmative structural checks.")
            if state["state"] == "unverified" and not state["reasons"]:
                raise ValueError("Unverified positions require specific reasons.")
        if self.checked and (verification.get("global_verification", {}).get("state") != "verified"
                             or any(states[pid]["state"] != "verified" for pid in self.checked)):
            raise ValueError("Checked positions require independently supported correspondence.")
        all_verified = all(state["state"] == "verified" for state in states.values())
        if (self.correspondence == "established") != all_verified:
            raise ValueError("Aggregate correspondence disagrees with position verification.")
        if (self.coverage == "complete") != (not self.unresolved and self.correspondence == "established"):
            raise ValueError("Coverage disagrees with position accounting.")
        calculated = "mismatch" if mismatches else "needs_review" if self.unresolved or self.coverage != "complete" else "match"
        if self.outcome != calculated:
            raise ValueError("Provider outcome contradicts validated position evidence.")
        if len(json.dumps(asdict(self), allow_nan=False).encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("Inspection response is too large.")
        return calculated


class ComparisonProvider(Protocol):
    provider_id: str
    execution_kind: str
    def compare(self, request: ObservationRequest) -> ObservedComparison: ...
