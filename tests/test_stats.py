import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from walkforward_lab.stats import (
    deflated_sharpe,
    expected_max_sharpe,
    max_drawdown,
    mc_position_fraction,
    moments,
    norm_cdf,
    norm_ppf,
    pbo_cscv,
    probabilistic_sharpe,
    sharpe_ci,
    sharpe_ratio,
    stationary_bootstrap_indices,
)


@given(st.floats(1e-12, 1.0 - 1e-12))
def test_norm_ppf_inverts_norm_cdf(p: float) -> None:
    assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-9, abs=1e-15)


def test_norm_ppf_known_values() -> None:
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-12)
    assert norm_ppf(0.001) == pytest.approx(-3.090232306167813, abs=1e-12)
    with pytest.raises(ValueError, match="between"):
        norm_ppf(1.0)


def test_sharpe_ratio_definition_and_degenerate_cases() -> None:
    x = np.array([0.01, -0.02, 0.03, 0.0])
    assert sharpe_ratio(x, 4.0) == pytest.approx(x.mean() / x.std(ddof=1) * 2.0)
    assert sharpe_ratio(np.zeros(5)) == 0.0
    assert sharpe_ratio(np.full(5, 0.01)) == math.inf
    assert sharpe_ratio(np.full(5, -0.01)) == -math.inf
    with pytest.raises(ValueError, match="two"):
        sharpe_ratio(np.ones(1))


def test_max_drawdown_known_path() -> None:
    assert max_drawdown(np.array([1.0, -2.0, 0.5, -1.0, 3.0])) == pytest.approx(2.5)
    assert max_drawdown(np.array([1.0, 1.0])) == 0.0
    assert max_drawdown(np.array([-1.0])) == pytest.approx(1.0)


def test_moments_of_normal_and_constant() -> None:
    skew, kurt = moments(np.random.default_rng(0).standard_normal(200000))
    assert skew == pytest.approx(0.0, abs=0.02)
    assert kurt == pytest.approx(3.0, abs=0.05)
    assert moments(np.ones(10)) == (0.0, 3.0)


def test_stationary_bootstrap_indices_shape_range_and_block_length() -> None:
    idx = stationary_bootstrap_indices(5000, 40, 10.0, np.random.default_rng(1))
    assert idx.shape == (40, 5000)
    assert idx.min() >= 0
    assert idx.max() < 5000
    continues = (idx[:, 1:] == (idx[:, :-1] + 1) % 5000).mean()
    assert 1.0 / (1.0 - continues) == pytest.approx(10.0, rel=0.05)
    with pytest.raises(ValueError, match="mean_block"):
        stationary_bootstrap_indices(10, 1, 0.5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="positive"):
        stationary_bootstrap_indices(0, 1, 2.0, np.random.default_rng(0))


def test_bootstrap_ci_covers_the_true_sharpe_about_95_percent() -> None:
    rng = np.random.default_rng(2)
    true_sr = 0.05
    hits = 0
    sims = 200
    for i in range(sims):
        x = true_sr + rng.standard_normal(500)
        ci = sharpe_ci(x, n_boot=300, mean_block=1.0, seed=i)
        assert ci.low <= ci.estimate <= ci.high
        hits += ci.low <= true_sr <= ci.high
    assert 0.88 <= hits / sims <= 0.99


def test_bootstrap_ci_validation_and_annualisation() -> None:
    x = np.random.default_rng(3).standard_normal(300) + 0.1
    daily = sharpe_ci(x, n_boot=200, seed=0)
    yearly = sharpe_ci(x, periods_per_year=252.0, n_boot=200, seed=0)
    assert yearly.low == pytest.approx(daily.low * math.sqrt(252.0))
    with pytest.raises(ValueError, match="level"):
        sharpe_ci(x, level=1.0)


def test_psr_is_one_half_at_the_benchmark_and_increases_with_sharpe() -> None:
    assert probabilistic_sharpe(0.1, 0.1, 500, 0.0, 3.0) == pytest.approx(0.5)
    values = [probabilistic_sharpe(s, 0.0, 500, 0.0, 3.0) for s in (-0.05, 0.0, 0.05, 0.1)]
    assert values == sorted(values)
    # Negative skew and fat tails widen the standard error, lowering confidence.
    assert probabilistic_sharpe(0.1, 0.0, 500, -1.0, 8.0) < values[-1]
    with pytest.raises(ValueError, match="two"):
        probabilistic_sharpe(0.1, 0.0, 1, 0.0, 3.0)
    with pytest.raises(ValueError, match="non-positive"):
        probabilistic_sharpe(2.0, 0.0, 100, 2.0, 1.0)


def test_expected_max_sharpe_matches_order_statistics() -> None:
    assert expected_max_sharpe(1, 1.0) == 0.0
    # E[max of N standard normals]: 1.5388 (N = 10), 2.5076 (N = 100).
    assert expected_max_sharpe(10, 1.0) == pytest.approx(1.5388, rel=0.03)
    assert expected_max_sharpe(100, 1.0) == pytest.approx(2.5076, rel=0.03)
    assert expected_max_sharpe(100, 4.0) == pytest.approx(2.0 * expected_max_sharpe(100, 1.0))
    with pytest.raises(ValueError, match="n_trials"):
        expected_max_sharpe(0, 1.0)
    with pytest.raises(ValueError, match="variance"):
        expected_max_sharpe(5, -1.0)


def test_psr_of_a_single_null_trial_is_roughly_uniform() -> None:
    rng = np.random.default_rng(4)
    values = np.array([deflated_sharpe(rng.standard_normal(500), [0.0]).dsr for _ in range(400)])
    assert values.mean() == pytest.approx(0.5, abs=0.05)
    assert 0.02 <= float(np.mean(values > 0.95)) <= 0.09


def test_deflation_removes_the_selection_bias_of_the_best_null_trial() -> None:
    rng = np.random.default_rng(5)
    naive, deflated = [], []
    for _ in range(200):
        trials = rng.standard_normal((500, 20))
        srs = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
        best = trials[:, int(np.argmax(srs))]
        naive.append(deflated_sharpe(best, [0.0]).dsr > 0.95)
        deflated.append(deflated_sharpe(best, srs.tolist()).dsr > 0.95)
    assert np.mean(naive) > 0.4
    assert np.mean(deflated) < 0.1


def test_a_strong_edge_survives_deflation() -> None:
    rng = np.random.default_rng(6)
    trials = rng.standard_normal((1000, 20))
    trials[:, 0] += 0.3
    srs = trials.mean(axis=0) / trials.std(axis=0, ddof=1)
    result = deflated_sharpe(trials[:, 0], srs.tolist())
    assert result.dsr > 0.999
    assert result.n_trials == 20
    with pytest.raises(ValueError, match="trial"):
        deflated_sharpe(trials[:, 0], [])


def test_pbo_is_about_one_half_for_equally_skilless_variants() -> None:
    values = [
        pbo_cscv(np.random.default_rng(seed).standard_normal((800, 10)), 10).pbo
        for seed in range(12)
    ]
    assert np.mean(values) == pytest.approx(0.5, abs=0.1)


def test_pbo_is_near_zero_with_one_dominant_variant() -> None:
    m = np.random.default_rng(7).standard_normal((1000, 10))
    m[:, 3] += 0.3
    result = pbo_cscv(m, 16)
    assert result.pbo < 0.05
    assert result.n_combinations == math.comb(16, 8)
    assert result.logits.shape == (result.n_combinations,)


def test_pbo_handles_identical_variants_as_ties() -> None:
    col = np.random.default_rng(8).standard_normal((200, 1))
    result = pbo_cscv(np.repeat(col, 5, axis=1), 4)
    # All variants tie, so the chosen one sits exactly at the median: logit 0, counted as overfit.
    np.testing.assert_allclose(result.logits, 0.0, atol=1e-12)


def test_pbo_validation() -> None:
    with pytest.raises(ValueError, match="N >= 2"):
        pbo_cscv(np.ones((100, 1)))
    with pytest.raises(ValueError, match="even"):
        pbo_cscv(np.ones((100, 3)), 5)
    with pytest.raises(ValueError, match="rows per block"):
        pbo_cscv(np.ones((10, 3)), 16)


def test_sizing_respects_the_drawdown_limit() -> None:
    r = 0.0005 + 0.01 * np.random.default_rng(9).standard_normal(1000)
    grid = [0.25 * k for k in range(1, 13)]
    tight = mc_position_fraction(r, max_dd=0.1, alpha=0.05, fractions=grid, n_paths=300)
    loose = mc_position_fraction(r, max_dd=0.3, alpha=0.05, fractions=grid, n_paths=300)
    assert 0.0 < tight.fraction < loose.fraction
    assert tight.breach_probability <= 0.05
    assert tight.probabilities[-1] > 0.05


def test_sizing_edge_cases() -> None:
    always_up = np.full(200, 0.001)
    up = mc_position_fraction(always_up, max_dd=0.1, alpha=0.0, fractions=[1.0, 5.0], n_paths=50)
    assert up.fraction == 5.0
    crash = np.array([0.01] * 50 + [-0.6] * 5)
    ruin = mc_position_fraction(crash, max_dd=0.2, alpha=0.05, fractions=[1.0, 2.0], n_paths=100)
    assert ruin.fraction == 0.0
    assert len(ruin.probabilities) == 1
    assert ruin.probabilities[0] > 0.05
    wiped = mc_position_fraction(np.full(20, -0.5), max_dd=0.9, alpha=0.5, fractions=[2.0])
    assert wiped.probabilities == (1.0,)
    with pytest.raises(ValueError, match="fractions"):
        mc_position_fraction(always_up, max_dd=0.1, alpha=0.05, fractions=[])
    with pytest.raises(ValueError, match="max_dd"):
        mc_position_fraction(always_up, max_dd=1.5, alpha=0.05, fractions=[1.0])
