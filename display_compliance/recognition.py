"""Side-aware recognition contract. The mock performs no image recognition."""
from dataclasses import dataclass
from typing import Protocol
from hashlib import sha256
from .models import ProductRegion

@dataclass(frozen=True)
class RecognitionRequest:
    side_id: str
    reference: bytes
    fingerprint: str
    positions: tuple[ProductRegion, ...]

    def __post_init__(self):
        if type(self.side_id) is not str or not self.side_id.strip():
            raise ValueError("Recognition requires a side ID.")
        if type(self.reference) is not bytes or not self.reference:
            raise ValueError("Recognition requires saved reference bytes.")
        if self.fingerprint != sha256(self.reference).hexdigest():
            raise ValueError("Reference fingerprint does not match.")
        if not isinstance(self.positions, tuple) or not self.positions or any(not isinstance(p, ProductRegion) for p in self.positions):
            raise ValueError("Recognition requires explicit positions.")
        ids = [p.region_id for p in self.positions]
        if any(type(pid) is not str or not pid.strip() for pid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Position IDs must be nonempty and unique.")
        for p in self.positions:
            if not isinstance(p.bbox, tuple) or len(p.bbox) != 4 or any(type(v) is not int for v in p.bbox):
                raise ValueError("Recognition requires valid mapped boxes.")
            x, y, w, h = p.bbox
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                raise ValueError("Recognition boxes must have positive area.")

@dataclass(frozen=True)
class RecognitionOutcome:
    side_id: str
    position_id: str
    name: str | None = None
    variants: tuple[tuple[str, str], ...] = ()
    unresolved: bool = True

@dataclass(frozen=True)
class RecognitionResponse:
    outcomes: tuple[RecognitionOutcome, ...]

    def validate(self, request: RecognitionRequest):
        if not isinstance(self.outcomes, tuple):
            raise ValueError("Malformed outcomes.")
        seen = set()
        for item in self.outcomes:
            if not isinstance(item, RecognitionOutcome) or item.side_id != request.side_id:
                raise ValueError("Malformed or wrong-side outcome.")
            if type(item.position_id) is not str or item.position_id in seen:
                raise ValueError("Duplicate or malformed position outcome.")
            seen.add(item.position_id)
            if type(item.unresolved) is not bool or (item.name is not None and type(item.name) is not str):
                raise ValueError("Malformed product identity.")
            if not item.unresolved and (not item.name or not item.name.strip()):
                raise ValueError("Resolved identity needs a name.")
            if not isinstance(item.variants, tuple) or any(not isinstance(v, tuple) or len(v) != 2 or any(type(x) is not str for x in v) for v in item.variants):
                raise ValueError("Malformed variants.")
        if seen != {p.region_id for p in request.positions}:
            raise ValueError("Missing or unknown position outcomes.")

class RecognitionProvider(Protocol):
    provider_id: str
    version: str
    configuration: dict[str, str]
    def recognize(self, request: RecognitionRequest) -> RecognitionResponse: ...

class MockRecognitionProvider:
    provider_id = "mock-no-recognition"
    version = "1"
    configuration: dict[str, str] = {}
    def recognize(self, request: RecognitionRequest) -> RecognitionResponse:
        return RecognitionResponse(tuple(RecognitionOutcome(request.side_id, p.region_id, "MOCK  -  enter actual product", unresolved=True) for p in request.positions))
