"""Politis & Romano (1994) stationary bootstrap.

Used by both the Model Confidence Set procedure and (optionally) anything
else in this package that needs a dependence-robust resampling scheme for
time series -- block lengths are drawn from a geometric distribution so the
resample stays a valid stationary series, unlike an i.i.d. bootstrap.
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(
    n: int, n_boot: int, mean_block_length: float, rng: np.random.Generator
) -> np.ndarray:
    """Return an ``(n_boot, n)`` array of resampled indices into a length-``n`` series.

    Each row is one bootstrap replicate built by concatenating blocks of
    (geometrically distributed, wrap-around) consecutive indices, à la
    Politis & Romano (1994).
    """
    if n <= 1:
        raise ValueError("n must be > 1")
    p = 1.0 / max(mean_block_length, 1.0)

    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        pos = 0
        cur = rng.integers(0, n)
        while pos < n:
            idx[pos] = cur
            pos += 1
            if pos >= n:
                break
            # continue the current block with probability (1-p); otherwise
            # jump to a fresh, uniformly-drawn starting point.
            if rng.random() < p:
                cur = rng.integers(0, n)
            else:
                cur = (cur + 1) % n
        out[b] = idx
    return out
