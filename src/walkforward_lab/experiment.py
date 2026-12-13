"""End-to-end experiments behind the demo report.

Each function takes synthetic data and a :class:`LabConfig` and returns plain frozen dataclasses;
:mod:`walkforward_lab.report` only formats them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from walkforward_lab.backtest import (
    BacktestResult,
    CostModel,
    CostSensitivity,
    FillModel,
    backtest_ohlc,
    backtest_returns,
    cost_sensitivity,
)
from walkforward_lab.data import FloatArray, OHLCBars, ReturnSeries
from walkforward_lab.features import feature_matrix, forward_returns
from walkforward_lab.signals import zscore_reversion
from walkforward_lab.stats import (
    BootstrapCI,
    DeflatedSharpe,
    PBOResult,
    SizingResult,
    deflated_sharpe,
    mc_position_fraction,
    pbo_cscv,
    sharpe_ci,
    sharpe_ratio,
)
from walkforward_lab.validation import KFold, PurgedWalkForward, Splitter, oos_positions


class Validation(StrEnum):
    KFOLD = "shuffled k-fold"
    WALK_FORWARD = "purged walk-forward"


@dataclass(frozen=True)
class Variant:
    """One model configuration in the search grid."""

    windows: tuple[int, ...]
    horizon: int
    l2: float

    @property
    def label(self) -> str:
        return f"windows={','.join(map(str, self.windows))} h={self.horizon} l2={self.l2:g}"


def default_variants() -> tuple[Variant, ...]:
    """The grid every significance test is corrected for: 4 window sets x 3 horizons x 2 l2."""
    window_sets = ((5,), (20,), (60,), (5, 20, 60))
    return tuple(
        Variant(windows, horizon, l2)
        for windows in window_sets
        for horizon in (1, 5, 10)
        for l2 in (1.0, 1000.0)
    )


@dataclass(frozen=True)
class LabConfig:
    """Sizes, seeds and thresholds for the demo. Defaults are what the README shows."""

    seed: int = 0
    n: int = 5000
    beta: float = 0.12
    periods_per_year: float = 252.0
    n_splits: int = 8
    embargo: int = 10
    kfold_splits: int = 5
    calib_frac: float = 0.25
    base_variant: Variant = Variant((5, 20, 60), 5, 1.0)
    variants: tuple[Variant, ...] = field(default_factory=default_variants)
    costs: CostModel = field(
        default_factory=lambda: CostModel(spread_bps=10.0, commission_bps=2.0, slippage_bps=3.0)
    )
    cost_multipliers: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 8.0)
    dsr_threshold: float = 0.95
    n_boot: int = 1000
    mean_block: float = 20.0
    pbo_blocks: int = 16
    max_drawdown: float = 0.2
    drawdown_alpha: float = 0.05
    size_fractions: tuple[float, ...] = tuple(f / 4.0 for f in range(1, 13))
    power_bars: int = 48 * 180
    power_splits: int = 6
    power_windows: tuple[int, ...] = (24, 48, 96, 192)
    power_entries: tuple[float, ...] = (1.0, 1.5, 2.0)
    power_costs: CostModel = field(default_factory=lambda: CostModel(commission_bps=2.0))
    power_fills: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)
    power_periods_per_year: float = 48.0 * 365.0


def evaluation_start(n: int, n_splits: int) -> int:
    """First row of the first walk-forward test block; all methods are scored from here on."""
    return int(PurgedWalkForward(n_splits, horizon=1).blocks(n)[1][0])


def model_positions(
    series: ReturnSeries,
    variant: Variant,
    validation: Validation,
    *,
    leaky: bool,
    cfg: LabConfig,
) -> FloatArray:
    """Out-of-sample positions for one variant under one validation scheme."""
    features = feature_matrix(series.returns, variant.windows, leaky=leaky)
    labels = forward_returns(series.returns, variant.horizon)
    splitter: Splitter
    if validation is Validation.KFOLD:
        splitter = KFold(cfg.kfold_splits, seed=cfg.seed)
    else:
        splitter = PurgedWalkForward(cfg.n_splits, variant.horizon, cfg.embargo)
    return oos_positions(features, labels, splitter, l2=variant.l2, calib_frac=cfg.calib_frac)


def _simple_returns(series: ReturnSeries) -> FloatArray:
    return np.expm1(series.returns)


@dataclass(frozen=True)
class LeakageRow:
    validation: Validation
    leaky: bool
    sharpe_planted: float
    sharpe_null: float


def leakage_table(planted: ReturnSeries, null: ReturnSeries, cfg: LabConfig) -> list[LeakageRow]:
    """Gross out-of-sample Sharpe for each validation scheme and feature variant."""
    start = evaluation_start(len(planted), cfg.n_splits)
    rows: list[LeakageRow] = []
    for validation, leaky in (
        (Validation.KFOLD, True),
        (Validation.KFOLD, False),
        (Validation.WALK_FORWARD, True),
        (Validation.WALK_FORWARD, False),
    ):
        sharpes = []
        for series in (planted, null):
            pos = model_positions(series, cfg.base_variant, validation, leaky=leaky, cfg=cfg)
            result = backtest_returns(
                pos[start:],
                _simple_returns(series)[start:],
                CostModel(),
                periods_per_year=cfg.periods_per_year,
            )
            sharpes.append(result.sharpe)
        rows.append(LeakageRow(validation, leaky, sharpes[0], sharpes[1]))
    return rows


@dataclass(frozen=True)
class Significance:
    """The selected variant's statistics after correcting for the whole search."""

    best: Variant
    sharpe_ci: BootstrapCI
    deflated: DeflatedSharpe
    pbo: PBOResult
    n_variants: int
    turnover: float
    max_drawdown: float
    costs: CostSensitivity
    sizing: SizingResult
    edge: bool


def significance(series: ReturnSeries, cfg: LabConfig) -> Significance:
    """Run every variant through purged walk-forward, pick the best net Sharpe, then deflate it."""
    start = evaluation_start(len(series), cfg.n_splits)
    simple = _simple_returns(series)[start:]
    positions: list[FloatArray] = []
    results: list[BacktestResult] = []
    for variant in cfg.variants:
        pos = model_positions(series, variant, Validation.WALK_FORWARD, leaky=False, cfg=cfg)
        positions.append(pos[start:])
        results.append(
            backtest_returns(pos[start:], simple, cfg.costs, periods_per_year=cfg.periods_per_year)
        )
    pnls = [r.pnl for r in results]
    trial_sharpes = [sharpe_ratio(p) for p in pnls]
    best = int(np.argmax(trial_sharpes))
    best_pnl, best_result = pnls[best], results[best]
    ci = sharpe_ci(
        best_pnl,
        periods_per_year=cfg.periods_per_year,
        n_boot=cfg.n_boot,
        mean_block=cfg.mean_block,
        seed=cfg.seed,
    )
    deflated = deflated_sharpe(best_pnl, trial_sharpes)
    pbo = pbo_cscv(np.column_stack(pnls), cfg.pbo_blocks)
    sens = cost_sensitivity(
        positions[best],
        simple,
        cfg.costs,
        cfg.cost_multipliers,
        periods_per_year=cfg.periods_per_year,
    )
    sizing = mc_position_fraction(
        best_pnl,
        max_dd=cfg.max_drawdown,
        alpha=cfg.drawdown_alpha,
        fractions=cfg.size_fractions,
        n_paths=cfg.n_boot,
        mean_block=cfg.mean_block,
        seed=cfg.seed,
    )
    return Significance(
        best=cfg.variants[best],
        sharpe_ci=ci,
        deflated=deflated,
        pbo=pbo,
        n_variants=len(cfg.variants),
        turnover=best_result.turnover,
        max_drawdown=best_result.max_drawdown,
        costs=sens,
        sizing=sizing,
        edge=deflated.dsr >= cfg.dsr_threshold and pbo.pbo < 0.5,
    )


@dataclass(frozen=True)
class PowerRun:
    """Out-of-sample result under one fill rule."""

    pessimism: float
    sharpe: float
    total_pnl: float


@dataclass(frozen=True)
class PowerResult:
    """Walk-forward z-score mean reversion on the synthetic power price."""

    chosen: tuple[tuple[int, float], ...]
    runs: tuple[PowerRun, ...]
    trades: int
    mean_range: float


def power_walkforward(bars: OHLCBars, cfg: LabConfig) -> PowerResult:
    """Pick (window, entry) on each fold's training rows by mid-fill Sharpe, trade the next block.

    The signal is causal, so it is computed once on the full series; walk-forward only governs
    which parameters may be chosen with which data. Selection deliberately uses mid fills, as a
    naive researcher would; the out-of-sample positions are then re-priced under each fill rule.
    """
    n = len(bars)
    splitter = PurgedWalkForward(cfg.power_splits, horizon=1)
    grid = [(w, e) for w in cfg.power_windows for e in cfg.power_entries]
    signals = {params: zscore_reversion(bars.close, *params) for params in grid}
    mid_pnl = {
        params: backtest_ohlc(
            pos, bars, cfg.power_costs, FillModel(0.0), periods_per_year=cfg.power_periods_per_year
        ).pnl
        for params, pos in signals.items()
    }
    positions = np.zeros(n)
    chosen: list[tuple[int, float]] = []
    for split in splitter.split(n):
        # pnl[t] is earned by the position decided at t - 1, so score rows train + 1.
        rows = split.train + 1
        scores = [sharpe_ratio(mid_pnl[params][rows]) for params in grid]
        params = grid[int(np.argmax(scores))]
        chosen.append(params)
        positions[split.test] = signals[params][split.test]
    start = int(splitter.blocks(n)[1][0])
    window = OHLCBars(bars.open[start:], bars.high[start:], bars.low[start:], bars.close[start:])
    oos = positions[start:]
    runs = []
    for pessimism in cfg.power_fills:
        result = backtest_ohlc(
            oos,
            window,
            cfg.power_costs,
            FillModel(pessimism),
            periods_per_year=cfg.power_periods_per_year,
        )
        runs.append(PowerRun(pessimism, result.sharpe, float(result.pnl.sum())))
    return PowerResult(
        chosen=tuple(chosen),
        runs=tuple(runs),
        trades=int(np.count_nonzero(oos[1:] != oos[:-1]) + (oos[0] != 0.0)),
        mean_range=float(np.mean(window.high - window.low)),
    )
