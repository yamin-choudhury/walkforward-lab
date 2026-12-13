import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from walkforward_lab.features import (
    centred_rolling_mean,
    centred_rolling_std,
    centred_rolling_zscore,
    feature_matrix,
    forward_returns,
    rolling_mean,
    rolling_std,
    rolling_zscore,
)

finite = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)


@given(arrays(np.float64, st.integers(1, 60), elements=finite), st.integers(1, 12))
def test_rolling_stats_match_naive_loops(x: np.ndarray, window: int) -> None:
    mean, sd = rolling_mean(x, window), rolling_std(x, window)
    for t in range(x.shape[0]):
        if t < window - 1:
            assert np.isnan(mean[t])
            assert np.isnan(sd[t])
        else:
            chunk = x[t - window + 1 : t + 1]
            assert mean[t] == pytest.approx(chunk.mean(), rel=1e-9, abs=1e-9)
            assert sd[t] == pytest.approx(chunk.std(), rel=1e-9, abs=1e-6)


@given(arrays(np.float64, st.integers(1, 60), elements=finite), st.integers(1, 12))
def test_centred_mean_reads_both_sides(x: np.ndarray, window: int) -> None:
    mean = centred_rolling_mean(x, window)
    half = window // 2
    for t in range(x.shape[0]):
        lo, hi = t - half, t + (window - 1 - half)
        if lo < 0 or hi >= x.shape[0]:
            assert np.isnan(mean[t])
        else:
            assert mean[t] == pytest.approx(x[lo : hi + 1].mean(), rel=1e-9, abs=1e-9)


def test_centred_std_and_zscore_line_up_with_centred_mean() -> None:
    x = np.random.default_rng(0).standard_normal(50)
    z = centred_rolling_zscore(x, 5)
    expected = (x - centred_rolling_mean(x, 5)) / centred_rolling_std(x, 5)
    np.testing.assert_allclose(z, expected, equal_nan=True)


def test_zscore_of_constant_window_is_zero_and_warmup_is_nan() -> None:
    z = rolling_zscore(np.ones(10), 3)
    assert np.all(np.isnan(z[:2]))
    assert np.all(z[2:] == 0.0)


def test_short_series_gives_all_nan() -> None:
    for fn in (rolling_mean, rolling_std, centred_rolling_mean, centred_rolling_std):
        assert np.all(np.isnan(fn(np.arange(3.0), 5)))


def test_window_and_shape_validation() -> None:
    with pytest.raises(ValueError, match="window"):
        rolling_mean(np.arange(5.0), 0)
    with pytest.raises(ValueError, match="1-D"):
        rolling_mean(np.ones((3, 3)), 2)
    with pytest.raises(ValueError, match="window"):
        feature_matrix(np.ones(10), [])
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(np.ones(10), 0)


@given(arrays(np.float64, st.integers(2, 50), elements=finite), st.integers(1, 8))
def test_forward_returns_sum_the_next_h_returns(r: np.ndarray, h: int) -> None:
    y = forward_returns(r, h)
    for t in range(r.shape[0]):
        if t + h >= r.shape[0]:
            assert np.isnan(y[t])
        else:
            assert y[t] == pytest.approx(r[t + 1 : t + h + 1].sum(), rel=1e-9, abs=1e-6)


def test_consecutive_labels_overlap_by_h_minus_one_returns() -> None:
    r = np.random.default_rng(1).standard_normal(100)
    h = 5
    y = forward_returns(r, h)
    np.testing.assert_allclose(y[: -h - 1] - y[1:-h], r[1:-h] - r[1 + h :])


def test_feature_matrix_shape_and_warmup() -> None:
    r = np.random.default_rng(2).standard_normal(300) * 0.01
    causal = feature_matrix(r, (5, 20))
    leaky = feature_matrix(r, (5, 20), leaky=True)
    assert causal.shape == leaky.shape == (300, 4)
    assert np.all(np.isnan(causal[:19]).any(axis=1))
    assert np.all(np.isfinite(causal[19:]))
    # The centred variant is missing values at both ends instead.
    assert np.isnan(leaky[-1]).any()
    assert np.all(np.isfinite(leaky[10:-10]))
