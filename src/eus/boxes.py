"""Box prompts for arm C, made from the clinicians' polygons to simulate a person drawing one box per lesion."""

from __future__ import annotations

import numpy as np

MARGIN = 0.10  # each side moves outwards by U(0, MARGIN) x the box extent


def box_for_polygon(poly, size, rng: np.random.Generator, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) in pixels, clipped to the image; size is (width, height)."""
    pts = np.asarray(poly, float)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    w, h = x1 - x0, y1 - y0
    m = rng.uniform(0, margin, size=4)
    x0, x1 = x0 - m[0] * w, x1 + m[1] * w
    y0, y1 = y0 - m[2] * h, y1 + m[3] * h
    W, H = size
    return (
        int(max(0, np.floor(x0))),
        int(max(0, np.floor(y0))),
        int(min(W - 1, np.ceil(x1))),
        int(min(H - 1, np.ceil(y1))),
    )


def boxes_for_image(polys, size, image_id: str, seed: int = 2026) -> list[tuple[int, int, int, int]]:
    """One box per lesion polygon. The generator is seeded from the image id, so boxes do not depend on run order."""
    rng = np.random.default_rng([seed, *image_id.encode()])
    return [box_for_polygon(p, size, rng) for p in polys]
