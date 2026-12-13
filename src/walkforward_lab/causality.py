"""Future-independence harness.

A transform ``fn`` that maps a series to a per-row output is causal if truncating the input never
changes the rows that remain: ``fn(series[:k]) == fn(series)[:k]`` for every cut ``k``. If row
``t`` reads anything after ``t``, some cut exposes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from walkforward_lab.backtest import CostModel, FillModel, backtest_ohlc, backtest_returns
from walkforward_lab.data import FloatArray, OHLCBars, make_power_prices, make_returns
from walkforward_lab.features import feature_matrix, forward_returns
from walkforward_lab.signals import zscore_reversion


class CausalityError(AssertionError):
    """Raised when a transform's output on a prefix differs from the prefix of its output."""


def assert_causal(
    fn: Callable[[FloatArray], FloatArray],
    series: FloatArray,
    cuts: Iterable[int],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """Check ``fn(series[:k])`` equals ``fn(series)[:k]`` (NaN-aware) for each cut ``k``.

    ``series`` may be multi-dimensional; time is axis 0. Raises :class:`CausalityError` naming the
    first offending cut and row.
    """
    full = np.asarray(fn(series))
    for k in cuts:
        if not 1 <= k <= series.shape[0]:
            raise ValueError(f"cut {k} outside [1, {series.shape[0]}]")
        prefix = np.asarray(fn(series[:k]))
        expected = full[:k]
        if prefix.shape != expected.shape:
            raise CausalityError(f"cut {k}: shape {prefix.shape} != {expected.shape}")
        close = np.isclose(prefix, expected, rtol=rtol, atol=atol, equal_nan=True)
        if not np.all(close):
            bad = np.argwhere(~close)[0]
            raise CausalityError(f"cut {k}: row {int(bad[0])} depends on data after the cut")


def random_cuts(n: int, count: int, seed: int, *, min_len: int = 1) -> list[int]:
    """``count`` distinct random cut points in ``[min_len, n - 1]`` plus ``n`` itself, sorted."""
    if not 1 <= min_len <= n:
        raise ValueError("min_len must lie in [1, n]")
    rng = np.random.default_rng(seed)
    pool = np.arange(min_len, n)
    if pool.shape[0] == 0:
        return [n]
    picks = rng.choice(pool, size=min(count, pool.shape[0]), replace=False)
    return sorted({int(k) for k in picks} | {n})


@dataclass(frozen=True)
class CheckResult:
    """Outcome of running the harness on one named component."""

    name: str
    expect_causal: bool
    passed: bool
    detail: str

    @property
    def as_expected(self) -> bool:
        return self.passed == self.expect_causal


def check(
    name: str,
    fn: Callable[[FloatArray], FloatArray],
    series: FloatArray,
    cuts: Iterable[int],
    *,
    expect_causal: bool,
) -> CheckResult:
    """Run :func:`assert_causal` and record the outcome instead of raising."""
    try:
        assert_causal(fn, series, cuts)
    except CausalityError as err:
        return CheckResult(name, expect_causal, False, str(err))
    return CheckResult(name, expect_causal, True, "prefix-stable at every cut")


def builtin_checks(n: int = 2000, n_cuts: int = 25, seed: int = 0) -> list[CheckResult]:
    """Run the harness over the repo's own pipeline, plus two components that must fail."""
    series = make_returns(n, 0.12, seed)
    bars = make_power_prices(n, seed)
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-1.0, 1.0, n)
    windows = (5, 20, 60)
    costs = CostModel(spread_bps=10.0, commission_bps=2.0, slippage_bps=3.0)
    cuts = random_cuts(n, n_cuts, seed, min_len=2)
    ohlc = np.column_stack((positions, bars.open, bars.high, bars.low, bars.close))

    def ohlc_pnl(x: FloatArray) -> FloatArray:
        frame = OHLCBars(open=x[:, 1], high=x[:, 2], low=x[:, 3], close=x[:, 4])
        return backtest_ohlc(x[:, 0], frame, costs, FillModel(0.5)).pnl

    return [
        check(
            "causal feature matrix",
            lambda r: feature_matrix(r, windows),
            series.returns,
            cuts,
            expect_causal=True,
        ),
        check(
            "z-score reversion signal",
            lambda p: zscore_reversion(p, 48, 1.5),
            bars.close,
            cuts,
            expect_causal=True,
        ),
        check(
            "return backtest P&L",
            lambda x: backtest_returns(x[:, 0], x[:, 1], costs).pnl,
            np.column_stack((positions, series.returns)),
            cuts,
            expect_causal=True,
        ),
        check("OHLC backtest P&L, pessimistic fills", ohlc_pnl, ohlc, cuts, expect_causal=True),
        check(
            "leaky feature matrix (centred windows)",
            lambda r: feature_matrix(r, windows, leaky=True),
            series.returns,
            cuts,
            expect_causal=False,
        ),
        check(
            "forward-return labels (h=5)",
            lambda r: forward_returns(r, 5),
            series.returns,
            cuts,
            expect_causal=False,
        ),
    ]
