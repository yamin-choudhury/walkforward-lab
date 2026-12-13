import numpy as np
import pytest

from walkforward_lab.models import (
    PlattCalibrator,
    Standardiser,
    fit_logistic,
    sigmoid,
)


def simulate(n: int, coef: np.ndarray, intercept: float, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, coef.shape[0]))
    p = sigmoid(x @ coef + intercept)
    y = (rng.random(n) < p).astype(np.float64)
    return x, y


def test_sigmoid_is_stable_at_extremes() -> None:
    out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(out, [0.0, 0.5, 1.0])
    assert np.all(np.isfinite(out))


def test_logistic_recovers_true_coefficients() -> None:
    coef = np.array([1.0, -2.0, 0.0])
    x, y = simulate(40000, coef, 0.5, seed=0)
    model = fit_logistic(x, y, l2=1e-6)
    np.testing.assert_allclose(model.coef, coef, atol=0.1)
    assert model.intercept == pytest.approx(0.5, abs=0.1)
    assert np.all((model.predict_proba(x) > 0.0) & (model.predict_proba(x) < 1.0))


def test_l2_shrinks_coefficients() -> None:
    x, y = simulate(2000, np.array([1.0, -1.0]), 0.0, seed=1)
    norms = [np.linalg.norm(fit_logistic(x, y, l2=l2).coef) for l2 in (0.0, 100.0, 10000.0)]
    assert norms[0] > norms[1] > norms[2]


def test_separable_and_constant_targets_stay_finite() -> None:
    x = np.linspace(-1.0, 1.0, 50)[:, None]
    separable = fit_logistic(x, (x[:, 0] > 0).astype(np.float64), l2=1e-3)
    assert np.all(np.isfinite(separable.coef))
    constant = fit_logistic(x, np.ones(50), l2=1.0)
    assert constant.predict_proba(x).min() > 0.9


@pytest.mark.parametrize(
    ("x", "y", "l2", "message"),
    [
        (np.ones(3), np.ones(3), 1.0, "must be"),
        (np.ones((0, 1)), np.ones(0), 1.0, "zero rows"),
        (np.ones((3, 1)), np.array([0.0, 2.0, 1.0]), 1.0, "0 and 1"),
        (np.ones((3, 1)), np.ones(3), -1.0, "non-negative"),
    ],
)
def test_logistic_input_validation(x: np.ndarray, y: np.ndarray, l2: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_logistic(x, y, l2=l2)


def test_standardiser_handles_constant_columns() -> None:
    x = np.column_stack((np.arange(5.0), np.full(5, 3.0)))
    z = Standardiser.fit(x).transform(x)
    assert z[:, 0].mean() == pytest.approx(0.0)
    assert z[:, 0].std() == pytest.approx(1.0)
    assert np.all(z[:, 1] == 0.0)


def test_platt_undoes_overconfident_scores() -> None:
    rng = np.random.default_rng(2)
    true_logit = rng.standard_normal(20000)
    y = (rng.random(20000) < sigmoid(true_logit)).astype(np.float64)
    platt = PlattCalibrator.fit(3.0 * true_logit, y)
    assert platt.a == pytest.approx(1.0 / 3.0, abs=0.03)
    assert platt.b == pytest.approx(0.0, abs=0.05)
    np.testing.assert_allclose(platt.transform(np.array([0.0])), [0.5], atol=0.02)
