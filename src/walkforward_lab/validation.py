"""Cross-validation splitters and out-of-sample prediction.

Index conventions (shared with :mod:`walkforward_lab.features` and :mod:`walkforward_lab.backtest`):

* row ``t``'s label is the forward return over ``returns[t + 1 .. t + horizon]``;
* a position decided on row ``t`` earns ``returns[t + 1]``.

So a test block ``[s, e)`` touches returns ``[s + 1, e - 1 + horizon]`` through its labels, and a
training row ``i < s`` is safe only if its label window ends by ``s``: ``i + horizon <= s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from walkforward_lab.data import FloatArray, IntArray
from walkforward_lab.models import PlattCalibrator, Standardiser, fit_logistic


@dataclass(frozen=True)
class Split:
    """Row indices for one fold. Both arrays are sorted."""

    train: IntArray
    test: IntArray


class Splitter(Protocol):
    """Yields folds and decides which training rows may be used to fit the calibrator."""

    def split(self, n: int) -> list[Split]: ...

    def calibration_split(
        self, train: IntArray, calib_frac: float
    ) -> tuple[IntArray, IntArray]: ...


@dataclass(frozen=True)
class PurgedWalkForward:
    """Forward-only splits with purging and an embargo.

    The ``n`` rows are cut into ``n_splits + 1`` contiguous blocks. Block 0 is warm-up training;
    block ``k + 1`` is the test block of fold ``k``. Fold ``k`` trains on earlier rows only, and:

    * purge: drops any row ``i`` with ``i + horizon > s`` (its label would read returns inside
      the test block that starts at ``s``);
    * embargo: drops the ``embargo`` rows that immediately follow every earlier test block.
      In a forward-only split this is conservative: those rows are in the past relative to the
      fold being tested, but their rolling features straddle a block that was already scored, so
      excluding them keeps every training row clear of every evaluated block's boundary.

    Calibration rows are the most recent ``calib_frac`` of the training rows, and the rows used
    to fit the model are purged against them in the same way.
    """

    n_splits: int
    horizon: int
    embargo: int = 0

    def __post_init__(self) -> None:
        if self.n_splits < 1:
            raise ValueError("n_splits must be at least 1")
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if self.embargo < 0:
            raise ValueError("embargo must be non-negative")

    def blocks(self, n: int) -> list[IntArray]:
        if n < self.n_splits + 1:
            raise ValueError("need at least n_splits + 1 rows")
        return [b.astype(np.int64) for b in np.array_split(np.arange(n), self.n_splits + 1)]

    def split(self, n: int) -> list[Split]:
        blocks = self.blocks(n)
        allowed = np.ones(n, dtype=bool)
        folds: list[Split] = []
        for test in blocks[1:]:
            start = int(test[0])
            candidates = np.arange(start, dtype=np.int64)
            keep = allowed[:start] & (candidates + self.horizon <= start)
            folds.append(Split(train=candidates[keep], test=test))
            end = int(test[-1]) + 1
            allowed[end : end + self.embargo] = False
        return folds

    def calibration_split(self, train: IntArray, calib_frac: float) -> tuple[IntArray, IntArray]:
        _check_frac(calib_frac, train)
        n_cal = max(1, math.ceil(calib_frac * train.shape[0]))
        calib = train[-n_cal:]
        fit = train[: train.shape[0] - n_cal]
        fit = fit[fit + self.horizon <= calib[0]]
        return fit, calib


@dataclass(frozen=True)
class KFold:
    """Naive shuffled k-fold: rows are assigned to folds at random, ignoring time.

    Included only as the contrast case. Calibration rows are a random subset of training rows.
    """

    n_splits: int
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")

    def split(self, n: int) -> list[Split]:
        if n < self.n_splits:
            raise ValueError("need at least n_splits rows")
        order = np.random.default_rng(self.seed).permutation(n)
        folds: list[Split] = []
        for chunk in np.array_split(order, self.n_splits):
            test = np.sort(chunk).astype(np.int64)
            mask = np.ones(n, dtype=bool)
            mask[test] = False
            folds.append(Split(train=np.flatnonzero(mask).astype(np.int64), test=test))
        return folds

    def calibration_split(self, train: IntArray, calib_frac: float) -> tuple[IntArray, IntArray]:
        _check_frac(calib_frac, train)
        n_cal = max(1, math.ceil(calib_frac * train.shape[0]))
        rng = np.random.default_rng(self.seed + train.shape[0])
        chosen = np.zeros(train.shape[0], dtype=bool)
        chosen[rng.choice(train.shape[0], size=n_cal, replace=False)] = True
        return train[~chosen], train[chosen]


def _check_frac(calib_frac: float, train: IntArray) -> None:
    if not 0.0 < calib_frac < 1.0:
        raise ValueError("calib_frac must lie in (0, 1)")
    if train.shape[0] < 2:
        raise ValueError("need at least two training rows")


def oos_positions(
    features: FloatArray,
    labels: FloatArray,
    splitter: Splitter,
    *,
    l2: float = 1.0,
    calib_frac: float = 0.25,
    min_fit_rows: int = 50,
) -> FloatArray:
    """Out-of-sample positions in ``[-1, 1]`` from a calibrated logistic model.

    For each fold: standardise and fit logistic regression for ``P(label > 0)`` on the fit rows,
    fit Platt scaling on the calibration rows, then set ``position = 2 p - 1`` on the test rows.
    Rows never tested, or with missing features, are NaN.
    """
    n = features.shape[0]
    if labels.shape[0] != n:
        raise ValueError("features and labels must have the same length")
    feature_ok = np.all(np.isfinite(features), axis=1)
    usable = feature_ok & np.isfinite(labels)
    target = (np.nan_to_num(labels) > 0.0).astype(np.float64)
    positions = np.full(n, np.nan)
    for split in splitter.split(n):
        train = split.train[usable[split.train]]
        fit_rows, calib_rows = splitter.calibration_split(train, calib_frac)
        if fit_rows.shape[0] < min_fit_rows:
            raise ValueError(f"only {fit_rows.shape[0]} fit rows; need {min_fit_rows}")
        scaler = Standardiser.fit(features[fit_rows])
        model = fit_logistic(scaler.transform(features[fit_rows]), target[fit_rows], l2=l2)
        calib_scores = model.decision_function(scaler.transform(features[calib_rows]))
        platt = PlattCalibrator.fit(calib_scores, target[calib_rows])
        test = split.test[feature_ok[split.test]]
        scores = model.decision_function(scaler.transform(features[test]))
        positions[test] = 2.0 * platt.transform(scores) - 1.0
    return positions
