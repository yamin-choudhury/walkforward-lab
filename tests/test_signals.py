import numpy as np
import pytest

from walkforward_lab.features import rolling_zscore
from walkforward_lab.signals import zscore_reversion


def test_signal_fades_stretched_prices_and_is_flat_in_warmup() -> None:
    prices = 50.0 + np.cumsum(np.random.default_rng(0).standard_normal(300))
    pos = zscore_reversion(prices, 20, 1.0)
    z = rolling_zscore(prices, 20)
    assert np.all(pos[:19] == 0.0)
    np.testing.assert_array_equal(pos[19:][z[19:] > 1.0], -1.0)
    np.testing.assert_array_equal(pos[19:][z[19:] < -1.0], 1.0)
    np.testing.assert_array_equal(pos[19:][np.abs(z[19:]) <= 1.0], 0.0)


def test_signal_rejects_negative_entry() -> None:
    with pytest.raises(ValueError, match="entry"):
        zscore_reversion(np.ones(10), 3, -0.5)
