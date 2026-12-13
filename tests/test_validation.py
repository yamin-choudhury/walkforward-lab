import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import composite

from walkforward_lab.data import make_returns
from walkforward_lab.features import feature_matrix, forward_returns
from walkforward_lab.validation import KFold, PurgedWalkForward, oos_positions


@composite
def walk_forward_cases(draw: st.DrawFn) -> tuple[PurgedWalkForward, int]:
    n_splits = draw(st.integers(1, 8))
    horizon = draw(st.integers(1, 15))
    embargo = draw(st.integers(0, 15))
    n = draw(st.integers(n_splits + 1, 600))
    return PurgedWalkForward(n_splits, horizon, embargo), n


@given(walk_forward_cases())
def test_test_blocks_are_ordered_disjoint_and_contiguous(
    case: tuple[PurgedWalkForward, int],
) -> None:
    splitter, n = case
    folds = splitter.split(n)
    assert len(folds) == splitter.n_splits
    tests = [f.test for f in folds]
    for block in tests:
        np.testing.assert_array_equal(block, np.arange(block[0], block[-1] + 1))
    for earlier, later in itertools.pairwise(tests):
        assert earlier[-1] + 1 == later[0]
    assert tests[-1][-1] == n - 1


@given(walk_forward_cases())
def test_no_training_label_overlaps_the_test_labels(case: tuple[PurgedWalkForward, int]) -> None:
    splitter, n = case
    h = splitter.horizon
    for fold in splitter.split(n):
        s, e = int(fold.test[0]), int(fold.test[-1]) + 1
        train = fold.train
        assert np.all(np.diff(train) > 0)
        assert np.all(train < s)
        # Training label windows [i + 1, i + h] vs test label windows [s + 1, e - 1 + h].
        assert np.all(train + h < s + 1)
        assert not np.intersect1d(train, fold.test).size
        assert e <= n


@given(walk_forward_cases())
def test_embargo_follows_every_earlier_test_block(case: tuple[PurgedWalkForward, int]) -> None:
    splitter, n = case
    folds = splitter.split(n)
    for k, fold in enumerate(folds):
        for earlier in folds[:k]:
            end = int(earlier.test[-1]) + 1
            embargoed = np.arange(end, min(end + splitter.embargo, n))
            assert not np.intersect1d(fold.train, embargoed).size


@given(walk_forward_cases(), st.floats(0.05, 0.9))
def test_calibration_rows_precede_the_test_block_and_are_purged(
    case: tuple[PurgedWalkForward, int], frac: float
) -> None:
    splitter, n = case
    for fold in splitter.split(n):
        if fold.train.shape[0] < 2:
            continue
        fit, calib = splitter.calibration_split(fold.train, frac)
        assert calib.shape[0] >= 1
        assert np.all(calib < fold.test[0])
        assert np.all(fit + splitter.horizon <= calib[0])
        assert not np.intersect1d(fit, calib).size


def test_purge_removes_exactly_horizon_rows_before_the_test_block() -> None:
    folds = PurgedWalkForward(n_splits=3, horizon=5, embargo=0).split(400)
    assert folds[0].train[-1] == folds[0].test[0] - 5
    assert folds[1].train.shape[0] == folds[1].test[0] - 4


def test_walk_forward_validation() -> None:
    with pytest.raises(ValueError, match="n_splits"):
        PurgedWalkForward(0, 1)
    with pytest.raises(ValueError, match="horizon"):
        PurgedWalkForward(2, 0)
    with pytest.raises(ValueError, match="embargo"):
        PurgedWalkForward(2, 1, -1)
    with pytest.raises(ValueError, match="rows"):
        PurgedWalkForward(5, 1).split(3)
    with pytest.raises(ValueError, match="calib_frac"):
        PurgedWalkForward(2, 1).calibration_split(np.arange(10), 1.0)
    with pytest.raises(ValueError, match="two training rows"):
        PurgedWalkForward(2, 1).calibration_split(np.arange(1), 0.5)


@given(st.integers(2, 10), st.integers(20, 300), st.integers(0, 1000))
def test_kfold_partitions_every_row(k: int, n: int, seed: int) -> None:
    folds = KFold(k, seed).split(n)
    all_test = np.sort(np.concatenate([f.test for f in folds]))
    np.testing.assert_array_equal(all_test, np.arange(n))
    for fold in folds:
        assert not np.intersect1d(fold.train, fold.test).size
        assert fold.train.shape[0] + fold.test.shape[0] == n
        fit, calib = KFold(k, seed).calibration_split(fold.train, 0.25)
        np.testing.assert_array_equal(np.sort(np.concatenate((fit, calib))), fold.train)


def test_kfold_validation() -> None:
    with pytest.raises(ValueError, match="n_splits"):
        KFold(1)
    with pytest.raises(ValueError, match="rows"):
        KFold(5).split(3)


def _inputs(beta: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = make_returns(3000, beta, seed)
    return feature_matrix(s.returns, (20,)), forward_returns(s.returns, 1), s.returns


def test_walk_forward_positions_are_bounded_and_start_after_warmup() -> None:
    x, y, _ = _inputs(0.12)
    splitter = PurgedWalkForward(5, horizon=1, embargo=5)
    pos = oos_positions(x, y, splitter)
    first_test = splitter.blocks(3000)[1][0]
    assert np.all(np.isnan(pos[:first_test]))
    tested = pos[first_test:]
    assert np.all(np.isfinite(tested))
    assert np.all(np.abs(tested) <= 1.0)


def test_planted_edge_is_found_out_of_sample() -> None:
    x, y, r = _inputs(0.2, seed=3)
    pos = oos_positions(x, y, PurgedWalkForward(5, horizon=1))
    ok = np.isfinite(pos[:-1])
    assert np.corrcoef(pos[:-1][ok], r[1:][ok])[0, 1] > 0.05


def test_kfold_tests_every_row_with_features() -> None:
    x, y, _ = _inputs(0.0)
    pos = oos_positions(x, y, KFold(5, seed=0))
    has_features = np.all(np.isfinite(x), axis=1)
    np.testing.assert_array_equal(np.isfinite(pos), has_features)


def test_oos_positions_validation() -> None:
    x, y, _ = _inputs(0.0)
    with pytest.raises(ValueError, match="same length"):
        oos_positions(x, y[:-1], KFold(3))
    with pytest.raises(ValueError, match="fit rows"):
        oos_positions(x[:600], y[:600], PurgedWalkForward(5, horizon=1), min_fit_rows=100)
