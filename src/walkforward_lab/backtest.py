"""Vectorised backtests with explicit timing, costs and pessimistic OHLC fills.

Timing rule, used everywhere: ``positions[t]`` is decided at the close of bar ``t`` and earns the
move over bar ``t + 1``. ``pnl[t]`` is therefore a function of ``positions[: t]`` and prices up to
``t`` only, and ``pnl[0] == 0``. NaN positions mean "flat".

Costs are quoted in basis points per unit of position traded:
``spread / 2 + commission + slippage`` (crossing half the quoted spread on every trade).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from walkforward_lab.data import FloatArray, OHLCBars
from walkforward_lab.stats import max_drawdown, sharpe_ratio


@dataclass(frozen=True)
class CostModel:
    """Trading costs in basis points."""

    spread_bps: float = 0.0
    commission_bps: float = 0.0
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        if min(self.spread_bps, self.commission_bps, self.slippage_bps) < 0.0:
            raise ValueError("costs must be non-negative")

    @property
    def per_unit_bps(self) -> float:
        return self.spread_bps / 2.0 + self.commission_bps + self.slippage_bps

    def scaled(self, multiplier: float) -> CostModel:
        if multiplier < 0.0:
            raise ValueError("multiplier must be non-negative")
        return CostModel(
            self.spread_bps * multiplier,
            self.commission_bps * multiplier,
            self.slippage_bps * multiplier,
        )


@dataclass(frozen=True)
class FillModel:
    """Pessimistic fill rule against an OHLC bar.

    An order decided at the close of bar ``t`` executes during bar ``t + 1``. A buy fills at
    ``open + pessimism * (high - open)`` and a sell at ``open - pessimism * (open - low)``.
    ``pessimism = 0`` fills at the open (the previous close, i.e. mid); ``pessimism = 1`` buys
    the high and sells the low of the bar.
    """

    pessimism: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.pessimism <= 1.0:
            raise ValueError("pessimism must lie in [0, 1]")


@dataclass(frozen=True)
class BacktestResult:
    """Per-bar P&L series plus summary statistics."""

    pnl: FloatArray
    gross: FloatArray
    costs: FloatArray
    trades: FloatArray
    periods_per_year: float

    @property
    def sharpe(self) -> float:
        return sharpe_ratio(self.pnl, self.periods_per_year)

    @property
    def turnover(self) -> float:
        """Mean absolute position change per bar."""
        return float(self.trades.mean())

    @property
    def max_drawdown(self) -> float:
        """Largest peak-to-trough fall of cumulative P&L (in P&L units)."""
        return max_drawdown(self.pnl)


def _flat(positions: FloatArray) -> FloatArray:
    return np.nan_to_num(np.asarray(positions, dtype=np.float64), nan=0.0)


def _trades(pos: FloatArray) -> FloatArray:
    """``trades[t] = pos[t-1] - pos[t-2]``: the order executed during bar ``t``."""
    trades = np.zeros_like(pos)
    if pos.shape[0] > 1:
        trades[1:] = np.diff(np.concatenate(([0.0], pos[:-1])))
    return trades


def backtest_returns(
    positions: FloatArray,
    returns: FloatArray,
    costs: CostModel,
    *,
    periods_per_year: float = 252.0,
) -> BacktestResult:
    """Backtest positions against simple per-bar returns (P&L as a fraction of capital)."""
    if positions.shape != returns.shape:
        raise ValueError("positions and returns must have the same shape")
    pos = _flat(positions)
    gross = np.zeros_like(pos)
    gross[1:] = pos[:-1] * returns[1:]
    trades = _trades(pos)
    cost = np.abs(trades) * costs.per_unit_bps / 1e4
    return BacktestResult(
        pnl=gross - cost,
        gross=gross,
        costs=cost,
        trades=np.abs(trades),
        periods_per_year=periods_per_year,
    )


def backtest_ohlc(
    positions: FloatArray,
    bars: OHLCBars,
    costs: CostModel,
    fill: FillModel,
    *,
    periods_per_year: float = 17520.0,
) -> BacktestResult:
    """Backtest positions (units held) against OHLC bars with pessimistic fills.

    With ``q`` the holding before the trade and ``dq`` the trade executed in bar ``t`` at price
    ``F``: ``pnl[t] = q * (close[t] - close[t-1]) + dq * (close[t] - F) - |dq| * |F| * bps``.
    P&L is in price units per unit held.
    """
    if positions.shape[0] != len(bars):
        raise ValueError("positions and bars must have the same length")
    pos = _flat(positions)
    n = pos.shape[0]
    held = np.zeros(n)
    if n > 2:
        held[2:] = pos[:-2]
    trades = _trades(pos)
    up = bars.open + fill.pessimism * (bars.high - bars.open)
    down = bars.open - fill.pessimism * (bars.open - bars.low)
    price = np.where(trades > 0.0, up, np.where(trades < 0.0, down, bars.open))
    gross = np.zeros(n)
    gross[1:] = held[1:] * np.diff(bars.close) + trades[1:] * (bars.close[1:] - price[1:])
    cost = np.abs(trades) * np.abs(price) * costs.per_unit_bps / 1e4
    return BacktestResult(
        pnl=gross - cost,
        gross=gross,
        costs=cost,
        trades=np.abs(trades),
        periods_per_year=periods_per_year,
    )


@dataclass(frozen=True)
class CostSensitivity:
    """Net Sharpe ratio on a grid of cost multipliers, plus the exact break-even multiplier."""

    multipliers: tuple[float, ...]
    sharpes: tuple[float, ...]
    break_even: float


def cost_sensitivity(
    positions: FloatArray,
    returns: FloatArray,
    costs: CostModel,
    multipliers: Sequence[float],
    *,
    periods_per_year: float = 252.0,
) -> CostSensitivity:
    """Sharpe ratio versus cost multiplier.

    Costs enter linearly, so mean net P&L is ``gross_mean - m * cost_mean`` and the Sharpe ratio
    changes sign exactly at ``m* = gross_mean / cost_mean``. ``break_even`` is ``m*``; it is
    ``inf`` when nothing trades and ``nan`` when the strategy loses money before costs.
    """
    base = backtest_returns(positions, returns, costs, periods_per_year=periods_per_year)
    sharpes = tuple(
        backtest_returns(
            positions, returns, costs.scaled(m), periods_per_year=periods_per_year
        ).sharpe
        for m in multipliers
    )
    gross_mean = float(base.gross.mean())
    cost_mean = float(base.costs.mean())
    if gross_mean <= 0.0:
        break_even = math.nan
    elif cost_mean == 0.0:
        break_even = math.inf
    else:
        break_even = gross_mean / cost_mean
    return CostSensitivity(tuple(float(m) for m in multipliers), sharpes, break_even)
