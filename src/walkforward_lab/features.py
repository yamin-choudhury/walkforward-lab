"""Rolling features and overlapping forward-return labels.

Causal features at row ``t`` use only ``x[: t + 1]``. The ``centred_*`` functions are the
deliberately leaky counterparts: their window is centred on ``t`` and so reads up to
``window // 2`` future values. They exist only to demonstrate leakage and to prove that
:func:`walkforward_lab.causality.assert_causal` catches it.

All rolling statistics are computed window by window (``sliding_window_view``) rather than from
running sums, so the value at ``t`` is bit-identical whether it is computed on a prefix or on the
full series.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from walkforward_lab.data import FloatArray


def _check(x: FloatArray, window: int) -> None:
    if x.ndim != 1:
        raise ValueError("expected a 1-D array")
    if window < 1:
        raise ValueError("window must be at least 1")


def _window_stats(x: FloatArray, window: int) -> tuple[FloatArray, FloatArray]:
    views = np.lib.stride_tricks.sliding_window_view(x, window)
    return views.mean(axis=1), views.std(axis=1)


def _place(values: FloatArray, n: int, start: int) -> FloatArray:
    out = np.full(n, np.nan)
    out[start : start + values.shape[0]] = values
    return out


def _zscore(x: FloatArray, mean: FloatArray, sd: FloatArray) -> FloatArray:
    out = np.zeros_like(x)
    np.divide(x - mean, sd, out=out, where=sd > 0.0)
    out[np.isnan(x) | np.isnan(mean) | np.isnan(sd)] = np.nan
    return out


def rolling_mean(x: FloatArray, window: int) -> FloatArray:
    """Trailing mean over ``x[t - window + 1 .. t]``; NaN for the first ``window - 1`` rows."""
    _check(x, window)
    if x.shape[0] < window:
        return np.full(x.shape[0], np.nan)
    mean, _ = _window_stats(x, window)
    return _place(mean, x.shape[0], window - 1)


def rolling_std(x: FloatArray, window: int) -> FloatArray:
    """Trailing population standard deviation; NaN for the first ``window - 1`` rows."""
    _check(x, window)
    if x.shape[0] < window:
        return np.full(x.shape[0], np.nan)
    _, sd = _window_stats(x, window)
    return _place(sd, x.shape[0], window - 1)


def rolling_zscore(x: FloatArray, window: int) -> FloatArray:
    """``(x[t] - trailing mean) / trailing std``; 0 where the window is constant."""
    return _zscore(x, rolling_mean(x, window), rolling_std(x, window))


def centred_rolling_mean(x: FloatArray, window: int) -> FloatArray:
    """LEAKY: mean over ``x[t - window // 2 .. t + (window - 1 - window // 2)]``."""
    _check(x, window)
    if x.shape[0] < window:
        return np.full(x.shape[0], np.nan)
    mean, _ = _window_stats(x, window)
    return _place(mean, x.shape[0], window // 2)


def centred_rolling_std(x: FloatArray, window: int) -> FloatArray:
    """LEAKY: standard deviation over the centred window."""
    _check(x, window)
    if x.shape[0] < window:
        return np.full(x.shape[0], np.nan)
    _, sd = _window_stats(x, window)
    return _place(sd, x.shape[0], window // 2)


def centred_rolling_zscore(x: FloatArray, window: int) -> FloatArray:
    """LEAKY: z-score of ``x[t]`` against the centred window."""
    return _zscore(x, centred_rolling_mean(x, window), centred_rolling_std(x, window))


def feature_matrix(
    returns: FloatArray, windows: Sequence[int], *, leaky: bool = False
) -> FloatArray:
    """Build the model's feature matrix from a return series.

    For each window ``w`` two columns: the z-score of the log price against its rolling mean
    (a mean-reversion feature) and the rolling mean of returns divided by their rolling standard
    deviation (a moving-average momentum feature). ``leaky=True`` swaps every trailing window for
    a centred one and changes nothing else.
    """
    if not windows:
        raise ValueError("at least one window is required")
    log_price = np.cumsum(returns)
    zscore = centred_rolling_zscore if leaky else rolling_zscore
    mean = centred_rolling_mean if leaky else rolling_mean
    std = centred_rolling_std if leaky else rolling_std
    columns: list[FloatArray] = []
    for w in windows:
        columns.append(zscore(log_price, w))
        columns.append(_zscore(mean(returns, w), np.zeros_like(returns), std(returns, w)))
    return np.column_stack(columns)


def forward_returns(returns: FloatArray, horizon: int) -> FloatArray:
    """Label ``y[t] = returns[t + 1] + ... + returns[t + horizon]``; NaN for the last rows.

    Consecutive labels share ``horizon - 1`` returns, which is what makes naive cross-validation
    leak when ``horizon > 1``.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    n = returns.shape[0]
    out = np.full(n, np.nan)
    if n > horizon:
        csum = np.concatenate(([0.0], np.cumsum(returns)))
        idx = np.arange(n - horizon)
        out[: n - horizon] = csum[idx + horizon + 1] - csum[idx + 1]
    return out
