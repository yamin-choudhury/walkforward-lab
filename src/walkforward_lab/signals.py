"""A deliberately naive z-score mean-reversion signal."""

from __future__ import annotations

import numpy as np

from walkforward_lab.data import FloatArray
from walkforward_lab.features import rolling_zscore


def zscore_reversion(prices: FloatArray, window: int, entry: float) -> FloatArray:
    """Short when the price is ``entry`` standard deviations above its trailing mean, long when
    it is ``entry`` below, flat otherwise (and flat during the warm-up window)."""
    if entry < 0.0:
        raise ValueError("entry must be non-negative")
    z = np.nan_to_num(rolling_zscore(prices, window), nan=0.0)
    return np.where(z > entry, -1.0, np.where(z < -entry, 1.0, 0.0))
