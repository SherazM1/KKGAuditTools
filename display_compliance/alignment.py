"""Optional future local geometric-warp boundary.

Current side-photo inspection establishes correspondence between a saved
structured reference layout and one production photo, without sending a baseline image.
It never pretends production pixels are aligned or
calls this unimplemented warp. Unreliable correspondence must be unresolved.
"""

from __future__ import annotations

from .models import DisplayBaseline


def align_to_baseline(*, baseline: DisplayBaseline, image_bytes: bytes) -> bytes:
    """Align an inspection image to the baseline coordinate space."""
    raise NotImplementedError("Display Compliance image alignment is not implemented yet.")

