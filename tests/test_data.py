import numpy as np
import pytest

from walkforward_lab.data import make_power_prices, make_returns
from walkforward_lab.features import rolling_zscore


def test_returns_are_deterministic_per_seed() -> None:
    a = make_returns(500, 0.1, seed=3)
    b = make_returns(500, 0.1, seed=3)
    c = make_returns(500, 0.1, seed=4)
    np.testing.assert_array_equal(a.returns, b.returns)
    assert not np.array_equal(a.returns, c.returns)
    assert len(a) == 500


def test_planted_and_null_share_every_random_draw() -> None:
    planted = make_returns(2000, 0.12, seed=1)
    null = make_returns(2000, 0.0, seed=1)
    np.testing.assert_array_equal(planted.regime, null.regime)
    noise = np.random.default_rng(1).standard_normal(2000)
    np.testing.assert_allclose(null.returns[1:] / null.vol[1:], noise[1:])
    implied = planted.returns[1:] / planted.vol[1:] - 0.12 * planted.signal[:-1]
    np.testing.assert_allclose(implied, noise[1:], atol=1e-12)


def test_signal_is_negative_trailing_zscore_of_log_price() -> None:
    series = make_returns(1500, 0.12, seed=2, signal_window=20)
    expected = -rolling_zscore(series.log_price, 20)
    np.testing.assert_allclose(series.signal[20:], expected[20:], atol=1e-6)
    assert np.all(series.signal[:20] == 0.0)


def test_planted_slope_is_recovered_and_null_slope_is_zero() -> None:
    for beta in (0.0, 0.12):
        s = make_returns(20000, beta, seed=5)
        x = s.signal[20:-1]
        y = s.returns[21:] / s.vol[21:]
        slope = float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))
        assert slope == pytest.approx(beta, abs=0.03)


def test_regimes_switch_at_roughly_the_requested_rate() -> None:
    s = make_returns(20000, 0.0, seed=0, switch_prob=0.01, vol_levels=(0.01, 0.03))
    switches = np.count_nonzero(np.diff(s.regime))
    assert 150 < switches < 250
    assert set(np.unique(s.vol)) == {0.01, 0.03}


def test_make_returns_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="n must"):
        make_returns(10, 0.1, seed=0)
    with pytest.raises(ValueError, match="signal_window"):
        make_returns(100, 0.1, seed=0, signal_window=1)
    with pytest.raises(ValueError, match="switch_prob"):
        make_returns(100, 0.1, seed=0, switch_prob=1.5)


def test_power_bars_are_consistent_ohlc() -> None:
    bars = make_power_prices(2000, seed=0)
    assert len(bars) == 2000
    assert np.all(bars.low <= np.minimum(bars.open, bars.close))
    assert np.all(bars.high >= np.maximum(bars.open, bars.close))
    np.testing.assert_array_equal(bars.open[1:], bars.close[:-1])
    assert np.all(bars.high > bars.low)


def test_power_price_has_spikes_and_reverts() -> None:
    calm = make_power_prices(5000, seed=1, spike_rate=0.0)
    spiky = make_power_prices(5000, seed=1)
    jumps = np.diff(spiky.close) - np.diff(calm.close)
    assert np.max(jumps) > 10.0
    dev = calm.close - np.mean(calm.close)
    # Mean reversion: changes are negatively related to the level of the deviation.
    assert np.corrcoef(dev[:-1], np.diff(calm.close))[0, 1] < 0.0


def test_power_prices_reject_bad_arguments() -> None:
    with pytest.raises(ValueError, match="n_bars"):
        make_power_prices(1, seed=0)
    with pytest.raises(ValueError, match="substeps"):
        make_power_prices(10, seed=0, substeps=0)
