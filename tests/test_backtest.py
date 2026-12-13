import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from walkforward_lab.backtest import (
    CostModel,
    FillModel,
    backtest_ohlc,
    backtest_returns,
    cost_sensitivity,
)
from walkforward_lab.data import OHLCBars

FREE = CostModel()


def test_position_at_t_earns_the_return_over_t_to_t_plus_one() -> None:
    r = np.array([0.0, 0.01, -0.02, 0.03, 0.04, -0.05])
    pos = np.zeros(6)
    pos[2] = 1.0
    result = backtest_returns(pos, r, FREE)
    expected = np.zeros(6)
    expected[3] = 0.03
    np.testing.assert_allclose(result.pnl, expected)


def test_perfect_foresight_needs_the_shift() -> None:
    r = np.random.default_rng(0).standard_normal(500) * 0.01
    foresight = np.sign(np.concatenate((r[1:], [0.0])))
    same_bar = np.sign(r)
    assert backtest_returns(foresight, r, FREE).pnl.sum() == pytest.approx(np.abs(r[1:]).sum())
    assert abs(backtest_returns(same_bar, r, FREE).sharpe) < 3.0


def test_costs_are_charged_per_unit_traded() -> None:
    costs = CostModel(spread_bps=10.0, commission_bps=2.0, slippage_bps=3.0)
    assert costs.per_unit_bps == pytest.approx(10.0)
    r = np.zeros(5)
    hold = backtest_returns(np.ones(5), r, costs)
    np.testing.assert_allclose(hold.costs, [0.0, 1e-3, 0.0, 0.0, 0.0])
    flip = backtest_returns(np.array([1.0, -1.0, 1.0, -1.0, 1.0]), r, costs)
    np.testing.assert_allclose(flip.costs, [0.0, 1e-3, 2e-3, 2e-3, 2e-3])
    assert flip.turnover == pytest.approx(7.0 / 5.0)


def test_nan_positions_are_flat() -> None:
    r = np.array([0.0, 0.1, 0.1])
    result = backtest_returns(np.array([np.nan, 1.0, np.nan]), r, FREE)
    np.testing.assert_allclose(result.pnl, [0.0, 0.0, 0.1])


def test_cost_model_validation_and_scaling() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        CostModel(spread_bps=-1.0)
    with pytest.raises(ValueError, match="multiplier"):
        CostModel(1.0).scaled(-1.0)
    assert CostModel(2.0, 1.0, 1.0).scaled(3.0).per_unit_bps == pytest.approx(9.0)
    with pytest.raises(ValueError, match="shape"):
        backtest_returns(np.ones(3), np.ones(4), FREE)


def bars_from(close: np.ndarray, up: np.ndarray, down: np.ndarray) -> OHLCBars:
    opens = np.concatenate(([close[0]], close[:-1]))
    return OHLCBars(
        open=opens,
        high=np.maximum(opens, close) + up,
        low=np.minimum(opens, close) - down,
        close=close,
    )


def test_mid_fills_reduce_to_position_times_price_change() -> None:
    rng = np.random.default_rng(1)
    close = 50.0 + np.cumsum(rng.standard_normal(200))
    bars = bars_from(close, rng.random(200), rng.random(200))
    pos = np.asarray(rng.choice([-1.0, 0.0, 1.0], 200), dtype=np.float64)
    result = backtest_ohlc(pos, bars, FREE, FillModel(0.0))
    expected = np.zeros(200)
    expected[1:] = pos[:-1] * np.diff(close)
    np.testing.assert_allclose(result.pnl, expected, atol=1e-12)


def test_worst_fill_buys_the_high_and_sells_the_low() -> None:
    bars = OHLCBars(
        open=np.array([10.0, 10.0, 11.0, 12.0]),
        high=np.array([10.0, 11.0, 13.0, 12.5]),
        low=np.array([10.0, 9.5, 10.5, 11.0]),
        close=np.array([10.0, 11.0, 12.0, 11.5]),
    )
    pos = np.array([1.0, -1.0, 0.0, 0.0])
    result = backtest_ohlc(pos, bars, FREE, FillModel(1.0))
    # Bar 1: buy 1 at the high 11, close 11 -> 0. Bar 2: hold +1 (11 -> 12) and sell 2 at the
    # low 10.5, marked at 12 -> 1 + 2 * (10.5 - 12) = -2. Bar 3: hold -1 (12 -> 11.5), buy 1 at
    # the high 12.5 -> 0.5 + (11.5 - 12.5) = -0.5.
    np.testing.assert_allclose(result.pnl, [0.0, 0.0, -2.0, -0.5])


@settings(max_examples=50, deadline=None)
@given(st.data())
def test_more_pessimism_never_helps(data: st.DataObject) -> None:
    n = data.draw(st.integers(3, 80))
    pos = data.draw(arrays(np.float64, n, elements=st.floats(-1.0, 1.0)))
    close = 50.0 + np.cumsum(data.draw(arrays(np.float64, n, elements=st.floats(-1.0, 1.0))))
    up = data.draw(arrays(np.float64, n, elements=st.floats(0.0, 1.0)))
    down = data.draw(arrays(np.float64, n, elements=st.floats(0.0, 1.0)))
    bars = bars_from(close, up, down)
    lo, hi = sorted(data.draw(st.lists(st.floats(0.0, 1.0), min_size=2, max_size=2)))
    costs = CostModel(commission_bps=1.0)
    better = backtest_ohlc(pos, bars, costs, FillModel(lo)).pnl
    worse = backtest_ohlc(pos, bars, costs, FillModel(hi)).pnl
    assert np.all(worse <= better + 1e-9)


def test_ohlc_validation() -> None:
    with pytest.raises(ValueError, match="pessimism"):
        FillModel(1.5)
    bars = bars_from(np.ones(3), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="same length"):
        backtest_ohlc(np.ones(4), bars, FREE, FillModel())


def test_drawdown_and_sharpe_on_result() -> None:
    r = np.array([0.0, 0.1, -0.2, 0.05, -0.1, 0.3])
    result = backtest_returns(np.ones(6), r, FREE)
    assert result.max_drawdown == pytest.approx(0.25)
    assert result.sharpe == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))


def test_cost_sensitivity_break_even_zeroes_the_sharpe() -> None:
    rng = np.random.default_rng(4)
    r = rng.standard_normal(2000) * 0.01
    pos = np.concatenate((np.sign(r[1:]) * (rng.random(1999) < 0.55), [0.0]))
    costs = CostModel(spread_bps=10.0)
    sens = cost_sensitivity(pos, r, costs, [0.0, 1.0, 2.0, 4.0])
    assert all(a > b for a, b in itertools.pairwise(sens.sharpes))
    at_break_even = backtest_returns(pos, r, costs.scaled(sens.break_even))
    assert at_break_even.sharpe == pytest.approx(0.0, abs=1e-9)


def test_cost_sensitivity_edge_cases() -> None:
    r = np.random.default_rng(5).standard_normal(100) * 0.01
    losing = cost_sensitivity(-np.sign(np.roll(r, -1)), r, CostModel(1.0), [1.0])
    assert math.isnan(losing.break_even)
    still = np.zeros(100)
    still[50:] = 1.0
    r_up = np.full(100, 0.01)
    free = cost_sensitivity(still, r_up, CostModel(), [1.0])
    assert math.isinf(free.break_even)
