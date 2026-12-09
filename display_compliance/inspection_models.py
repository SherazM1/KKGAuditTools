"""Typed side-photo comparison contract; every position requires explicit accounting."""
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Protocol

PROMPT_VERSION = "side-structured-map-v2"
SCHEMA_VERSION = "exceptions-v1"
CHECKER_VERSION = "side-checker-v2"
CONFIG_VERSION = "structured-map-inspection-v2"
REFERENCE_MODE = "structured_map_only"
IMAGE_VERSION = "oriented-rgb-jpeg90-v1"
MAX_POSITIONS = 160
MAX_RESPONSE_BYTES = 64000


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

    def __post_init__(self):
        self.validate_layout()

    def validate_layout(self):
        """Reject missing/ambiguous map locations before any paid work or pass."""
        if self.reference_mode != REFERENCE_MODE:
            raise ValueError("Inspection requires structured-map-only reference data.")
        if not isinstance(self.reference_dimensions, tuple) or len(self.reference_dimensions) != 2 or any(type(v) is not int or v <= 0 for v in self.reference_dimensions):
            raise ValueError("Saved reference-layout dimensions are missing or invalid.")
        if not isinstance(self.positions, tuple) or not 1 <= len(self.positions) <= MAX_POSITIONS:
            raise ValueError("A nonempty bounded approved position map is required.")
        ids, numbers, boxes = set(), set(), []
        for p in self.positions:
            if not isinstance(p, ExpectedPosition) or type(p.position_id) is not str or not p.position_id or p.position_id in ids:
                raise ValueError("Approved map position IDs must be present and unique.")
            if type(p.number) is not int or p.number <= 0 or p.number in numbers:
                raise ValueError("Approved map position numbers must be present and unique.")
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
            for bx, by, bw, bh in boxes:
                overlap = max(0, min(x+w, bx+bw)-max(x, bx))*max(0, min(y+h, by+bh)-max(y, by))
                if overlap/(w*h+bw*bh-overlap) >= .9:
                    raise ValueError("Approved map locations are indistinguishable; correspondence needs review.")
            ids.add(p.position_id)
            numbers.add(p.number)
            boxes.append(box)


@dataclass(frozen=True)
class PositionException:
    position_id: str
    kind: str
    observed: str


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

    @classmethod
    def from_json(cls, text):
        if type(text) is not str or len(text.encode()) > MAX_RESPONSE_BYTES:
            raise ValueError("Missing or oversized inspection response.")
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("Duplicate response field.")
                obj[key] = value
            return obj
        try:
            d = json.loads(text, object_pairs_hook=unique_object)
            if not isinstance(d, dict) or set(d) != {"outcome", "coverage", "correspondence", "checked", "unresolved", "exceptions"}:
                raise ValueError("Incomplete inspection envelope.")
            if not isinstance(d["exceptions"], list) or len(d["exceptions"]) > MAX_POSITIONS:
                raise ValueError("Invalid exception list.")
            exceptions = []
            for e in d["exceptions"]:
                if not isinstance(e, dict) or set(e) != {"position_id", "kind", "observed"}:
                    raise ValueError("Malformed inspection exception.")
                exceptions.append(PositionException(**e))
            for key in ("checked", "unresolved"):
                if not isinstance(d[key], list) or len(d[key]) > MAX_POSITIONS:
                    raise ValueError("Explicit position accounting is required.")
                d[key] = tuple(d[key])
            d["exceptions"] = tuple(exceptions)
            return cls(**d)
        except (TypeError, KeyError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("Malformed inspection response.") from exc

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
        if self.correspondence != "established" and (self.checked or mismatches):
            raise ValueError("Positions cannot be verified without established correspondence.")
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
    def compare(self, request: ComparisonRequest) -> ComparisonResponse: ...
