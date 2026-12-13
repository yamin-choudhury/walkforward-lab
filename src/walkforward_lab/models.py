"""Small NumPy-only models: standardiser, L2 logistic regression and Platt calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from walkforward_lab.data import FloatArray


def sigmoid(z: FloatArray) -> FloatArray:
    """Numerically stable logistic function."""
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * z)), dtype=np.float64)


@dataclass(frozen=True)
class Standardiser:
    """Column-wise centring and scaling fitted on training rows only."""

    mean: FloatArray
    scale: FloatArray

    @classmethod
    def fit(cls, x: FloatArray) -> Standardiser:
        sd = x.std(axis=0)
        return cls(mean=x.mean(axis=0), scale=np.where(sd > 0.0, sd, 1.0))

    def transform(self, x: FloatArray) -> FloatArray:
        return (x - self.mean) / self.scale


@dataclass(frozen=True)
class LogisticModel:
    """``P(y = 1 | x) = sigmoid(intercept + x @ coef)``."""

    coef: FloatArray
    intercept: float

    def decision_function(self, x: FloatArray) -> FloatArray:
        return np.asarray(x @ self.coef + self.intercept, dtype=np.float64)

    def predict_proba(self, x: FloatArray) -> FloatArray:
        return sigmoid(self.decision_function(x))


def _penalised_loss(design: FloatArray, y: FloatArray, w: FloatArray, penalty: FloatArray) -> float:
    z = design @ w
    # log(1 + exp(z)) - y z, written to avoid overflow.
    nll = np.logaddexp(0.0, z) - y * z
    return float(nll.sum() + 0.5 * np.sum(penalty * w * w))


def fit_logistic(
    x: FloatArray, y: FloatArray, *, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-10
) -> LogisticModel:
    """Fit L2-penalised logistic regression by damped Newton (IRLS).

    ``l2`` penalises the coefficients, not the intercept. ``y`` must be 0/1.
    """
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("x must be (n, p) and y must be (n,)")
    if x.shape[0] == 0:
        raise ValueError("cannot fit on zero rows")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y must contain only 0 and 1")
    if l2 < 0.0:
        raise ValueError("l2 must be non-negative")
    n, p = x.shape
    design = np.column_stack((np.ones(n), x))
    # A tiny ridge on the intercept keeps the Hessian invertible when y is constant.
    penalty = np.concatenate(([1e-8], np.full(p, l2)))
    w = np.zeros(p + 1)
    loss = _penalised_loss(design, y, w, penalty)
    for _ in range(max_iter):
        prob = sigmoid(design @ w)
        grad = design.T @ (prob - y) + penalty * w
        hess = (design * (prob * (1.0 - prob))[:, None]).T @ design + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while True:
            candidate = w - scale * step
            new_loss = _penalised_loss(design, y, candidate, penalty)
            if new_loss <= loss or scale < 1e-6:
                break
            scale *= 0.5
        converged = abs(loss - new_loss) <= tol * max(1.0, abs(loss))
        w, loss = candidate, new_loss
        if converged:
            break
    return LogisticModel(coef=w[1:].copy(), intercept=float(w[0]))


@dataclass(frozen=True)
class PlattCalibrator:
    """Platt scaling: ``P(y = 1 | s) = sigmoid(a * s + b)`` on a model's decision score ``s``."""

    a: float
    b: float

    @classmethod
    def fit(cls, scores: FloatArray, y: FloatArray, *, l2: float = 1e-3) -> PlattCalibrator:
        model = fit_logistic(scores[:, None], y, l2=l2)
        return cls(a=float(model.coef[0]), b=model.intercept)

    def transform(self, scores: FloatArray) -> FloatArray:
        return sigmoid(self.a * scores + self.b)
