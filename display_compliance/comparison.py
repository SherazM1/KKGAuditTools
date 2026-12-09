"""Side-photo comparison: reference boxes are never applied to production pixels."""

from __future__ import annotations

from .inspection_models import ComparisonRequest, ComparisonProvider, ComparisonResponse


def inspect_image(*, request: ComparisonRequest, provider: ComparisonProvider) -> ComparisonResponse:
    request.validate_layout()
    result = provider.compare(request)
    if not isinstance(result, ComparisonResponse):
        raise ValueError("Invalid comparison provider response.")
    try:
        result.validate({p.position_id for p in request.positions})
    except ValueError as exc:
        exc.usage = result.usage
        exc.request_id = result.request_id
        raise
    return result

