"""Side-photo comparison: reference boxes are never applied to production pixels."""

from __future__ import annotations
from dataclasses import asdict
import json

from .inspection_models import ComparisonRequest, ComparisonProvider, ComparisonResponse, ObservedComparison, MAX_RESPONSE_BYTES
from .inspection_evidence import compare_observations


def inspect_image(*, request: ComparisonRequest, provider: ComparisonProvider) -> ComparisonResponse:
    request.validate_layout()
    result = provider.compare(request.neutral())
    if not isinstance(result, ObservedComparison):
        raise ValueError("Per-position observed evidence is required; unsupported overall match assertion.")
    try:
        return compare_observations(request.positions, result)
    except ValueError as exc:
        exc.usage = result.usage
        exc.request_id = result.request_id
        try:
            evidence = asdict(result)
            evidence["backend_validation"] = dict(
                backend_correspondence="unavailable", validation_reason=str(exc)[:240],
                affected_positions=[p.number for p in request.positions],
                localization=dict(established=False, reasons=["invalid_observation_contract"]),
            )
            if len(json.dumps(evidence, allow_nan=False).encode()) <= MAX_RESPONSE_BYTES:
                exc.observed_evidence = evidence
        except (TypeError, ValueError, RecursionError):
            pass
        raise

