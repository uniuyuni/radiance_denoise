#!/usr/bin/env python
"""Dark-region helpers: locate the darkest patch and shadow-lift for display.

Pure utilities imported by the verify/comparison scripts.
"""

from __future__ import annotations

import numpy as np

from make_comparison import to_u8  # noqa: F401  (re-exported convenience)


def darkest_patch(lum, ps, step=40):
    H, W = lum.shape
    best = None
    for y in range(0, H - ps + 1, step):
        for x in range(0, W - ps + 1, step):
            m = float(lum[y : y + ps, x : x + ps].mean())
            if best is None or m < best[0]:
                best = (m, y, x)
    return best[1], best[2]


def lift(rgb, scale):
    return to_u8((np.clip(rgb / scale, 0, 1)) ** (1 / 2.2))
