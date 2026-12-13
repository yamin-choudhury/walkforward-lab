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
)
from walkforward_lab.causality import (
    CausalityError,
    assert_causal,
    builtin_checks,
    check,
    random_cuts,
)
from walkforward_lab.data import OHLCBars, make_returns
from walkforward_lab.features import feature_matrix, forward_returns
from walkforward_lab.signals import zscore_reversion

COSTS = CostModel(spread_bps=10.0, commission_bps=2.0, slippage_bps=3.0)
small = st.floats(-0.05, 0.05, allow_nan=False, allow_infinity=False)


def cuts_for(n: int) -> st.SearchStrategy[list[int]]:
    return st.lists(st.integers(1, n), min_size=1, max_size=8)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_causal_feature_pipeline_is_prefix_stable(data: st.DataObject) -> None:
    r = data.draw(arrays(np.float64, st.integers(2, 150), elements=small))
    cuts = data.draw(cuts_for(r.shape[0]))
    assert_causal(lambda x: feature_matrix(x, (3, 10, 30)), r, cuts)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_zscore_signal_is_prefix_stable(data: st.DataObject) -> None:
    p = data.draw(arrays(np.float64, st.integers(2, 150), elements=st.floats(1.0, 100.0)))
    window = data.draw(st.integers(2, 30))
    entry = data.draw(st.floats(0.0, 3.0))
    cuts = data.draw(cuts_for(p.shape[0]))
    assert_causal(lambda x: zscore_reversion(x, window, entry), p, cuts)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_return_backtester_is_prefix_stable(data: st.DataObject) -> None:
    n = data.draw(st.integers(2, 150))
    pos = data.draw(arrays(np.float64, n, elements=st.floats(-1.0, 1.0)))
    r = data.draw(arrays(np.float64, n, elements=small))
    cuts = data.draw(cuts_for(n))
    frame = np.column_stack((pos, r))
    assert_causal(lambda x: backtest_returns(x[:, 0], x[:, 1], COSTS).pnl, frame, cuts)


@settings(max_examples=40, deadline=None)
@given(st.data())
def test_ohlc_backtester_is_prefix_stable(data: st.DataObject) -> None:
    n = data.draw(st.integers(2, 120))
    pos = data.draw(arrays(np.float64, n, elements=st.sampled_from([-1.0, 0.0, 1.0])))
    moves = data.draw(arrays(np.float64, n, elements=st.floats(-2.0, 2.0)))
    spread = data.draw(arrays(np.float64, (n, 2), elements=st.floats(0.0, 1.0)))
    close = 50.0 + np.cumsum(moves)
    opens = np.concatenate(([50.0], close[:-1]))
    high = np.maximum(opens, close) + spread[:, 0]
    low = np.minimum(opens, close) - spread[:, 1]
    frame = np.column_stack((pos, opens, high, low, close))
    pessimism = data.draw(st.floats(0.0, 1.0))
    cuts = data.draw(cuts_for(n))

    def pnl(x: np.ndarray) -> np.ndarray:
        bars = OHLCBars(x[:, 1], x[:, 2], x[:, 3], x[:, 4])
        return backtest_ohlc(x[:, 0], bars, COSTS, FillModel(pessimism)).pnl

    assert_causal(pnl, frame, cuts)


def test_leaky_features_fail_the_harness() -> None:
    r = make_returns(400, 0.0, seed=0).returns
    with pytest.raises(CausalityError, match="depends on data after the cut"):
        assert_causal(lambda x: feature_matrix(x, (5, 20), leaky=True), r, [100, 250])


def test_forward_labels_fail_the_harness() -> None:
    r = make_returns(200, 0.0, seed=0).returns
    with pytest.raises(CausalityError):
        assert_causal(lambda x: forward_returns(x, 3), r, [150])


def test_a_single_future_read_is_caught() -> None:
    def peeks(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        out[:-1] += 1e-6 * x[1:]
        return out

    with pytest.raises(CausalityError, match="row 49"):
        assert_causal(peeks, np.arange(1.0, 101.0), [50])


def test_shape_change_is_reported() -> None:
    with pytest.raises(CausalityError, match="shape"):
        assert_causal(lambda x: x[:-1], np.arange(10.0), [5])


def test_cut_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        assert_causal(lambda x: x, np.arange(10.0), [11])


@given(st.integers(1, 500), st.integers(0, 50), st.integers(0, 2**16))
def test_random_cuts_are_sorted_distinct_and_in_range(n: int, count: int, seed: int) -> None:
    cuts = random_cuts(n, count, seed)
    assert cuts == sorted(set(cuts))
    assert cuts[-1] == n
    assert all(1 <= k <= n for k in cuts)
    assert len(cuts) <= count + 1


def test_random_cuts_validation() -> None:
    with pytest.raises(ValueError, match="min_len"):
        random_cuts(5, 3, 0, min_len=6)


def test_check_records_instead_of_raising() -> None:
    good = check("identity", lambda x: x, np.arange(5.0), [2], expect_causal=True)
    bad = check("labels", lambda x: forward_returns(x, 1), np.arange(5.0), [2], expect_causal=True)
    assert good.passed
    assert good.as_expected
    assert not bad.passed
    assert not bad.as_expected


def test_builtin_checks_all_behave_as_expected() -> None:
    results = builtin_checks(n=600, n_cuts=10, seed=1)
    assert [r.expect_causal for r in results] == [True, True, True, True, False, False]
    assert all(r.as_expected for r in results)
