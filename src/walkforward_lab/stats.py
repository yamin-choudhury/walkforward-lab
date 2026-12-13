"""Statistics that separate an edge from a lucky backtest.

* :func:`sharpe_ci` - stationary bootstrap (Politis and Romano, 1994) confidence interval;
* :func:`deflated_sharpe` - deflated Sharpe ratio (Bailey and Lopez de Prado, 2014), which
  raises the bar by the Sharpe ratio expected from the best of ``N`` worthless trials and
  corrects for skew and kurtosis;
* :func:`pbo_cscv` - probability of backtest overfitting via combinatorially symmetric
  cross-validation (Bailey, Borwein, Lopez de Prado and Zhu, 2017);
* :func:`mc_position_fraction` - the largest position fraction whose bootstrapped probability of
  breaching a drawdown limit stays within a tolerance.

Sharpe ratios passed between functions here are per period (not annualised) unless a function
takes ``periods_per_year``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from walkforward_lab.data import FloatArray, IntArray

EULER_GAMMA = 0.5772156649015329

_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _tail(q: float) -> float:
    num = ((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]
    den = (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0
    return num / den


def norm_ppf(p: float) -> float:
    """Standard normal quantile (Acklam's rational approximation plus one Halley step)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    p_low = 0.02425
    if p < p_low:
        x = _tail(math.sqrt(-2.0 * math.log(p)))
    elif p > 1.0 - p_low:
        x = -_tail(math.sqrt(-2.0 * math.log1p(-p)))
    else:
        q = p - 0.5
        r = q * q
        num = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q
        den = ((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0
        x = num / den
    err = norm_cdf(x) - p
    u = err * math.sqrt(2.0 * math.pi) * math.exp(0.5 * x * x)
    return x - u / (1.0 + 0.5 * x * u)


def sharpe_ratio(returns: FloatArray, periods_per_year: float = 1.0) -> float:
    """Mean over sample standard deviation, scaled by ``sqrt(periods_per_year)``.

    A series with zero variance has Sharpe 0 if its mean is 0 and +/-inf otherwise.
    """
    x = np.asarray(returns, dtype=np.float64)
    if x.shape[0] < 2:
        raise ValueError("need at least two observations")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    if sd == 0.0:
        return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    return mean / sd * math.sqrt(periods_per_year)


def max_drawdown(pnl: FloatArray) -> float:
    """Largest peak-to-trough fall of the cumulative sum of ``pnl`` (starting from 0)."""
    cum = np.concatenate(([0.0], np.cumsum(pnl)))
    return float(np.max(np.maximum.accumulate(cum) - cum))


def moments(returns: FloatArray) -> tuple[float, float]:
    """Sample skewness and (non-excess) kurtosis; a normal sample gives about (0, 3)."""
    x = np.asarray(returns, dtype=np.float64)
    centred = x - x.mean()
    m2 = float(np.mean(centred**2))
    if m2 == 0.0:
        return 0.0, 3.0
    return float(np.mean(centred**3)) / m2**1.5, float(np.mean(centred**4)) / m2**2


# --- Stationary bootstrap -------------------------------------------------------------------


def stationary_bootstrap_indices(
    n: int, n_boot: int, mean_block: float, rng: np.random.Generator
) -> IntArray:
    """Index paths of shape ``(n_boot, n)`` for the Politis-Romano stationary bootstrap.

    Each path is a concatenation of blocks with geometric lengths (mean ``mean_block``) that
    start at uniform positions and wrap around the end of the series.
    """
    if n < 1 or n_boot < 1:
        raise ValueError("n and n_boot must be positive")
    if mean_block < 1.0:
        raise ValueError("mean_block must be at least 1")
    restart = rng.random((n_boot, n)) < 1.0 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(restart, t, 0), axis=1)
    origin = np.take_along_axis(starts, last, axis=1)
    return ((origin + (t - last)) % n).astype(np.int64)


def _bootstrap_chunks(
    n: int, n_boot: int, mean_block: float, seed: int, chunk: int = 200
) -> Iterator[IntArray]:
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        size = min(chunk, n_boot - done)
        yield stationary_bootstrap_indices(n, size, mean_block, rng)
        done += size


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float
    low: float
    high: float
    level: float


def sharpe_ci(
    returns: FloatArray,
    *,
    periods_per_year: float = 1.0,
    level: float = 0.95,
    n_boot: int = 1000,
    mean_block: float = 20.0,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile confidence interval for the Sharpe ratio under the stationary bootstrap."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    x = np.asarray(returns, dtype=np.float64)
    draws: list[FloatArray] = []
    for idx in _bootstrap_chunks(x.shape[0], n_boot, mean_block, seed):
        paths = x[idx]
        sd = paths.std(axis=1, ddof=1)
        safe = np.where(sd > 0.0, sd, 1.0)
        draws.append(np.where(sd > 0.0, paths.mean(axis=1) / safe, 0.0))
    sharpes = np.concatenate(draws) * math.sqrt(periods_per_year)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(sharpes, [tail, 1.0 - tail])
    return BootstrapCI(sharpe_ratio(x, periods_per_year), float(low), float(high), level)


# --- Deflated Sharpe ratio ------------------------------------------------------------------


def probabilistic_sharpe(
    sharpe: float, benchmark: float, n_obs: int, skew: float, kurt: float
) -> float:
    """P(true Sharpe > benchmark) given an observed per-period Sharpe (Bailey-Lopez de Prado)."""
    if n_obs < 2:
        raise ValueError("need at least two observations")
    var = 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe * sharpe
    if var <= 0.0:
        raise ValueError("moments imply a non-positive Sharpe variance")
    return norm_cdf((sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(var))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` skill-less trials."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    if sharpe_variance < 0.0:
        raise ValueError("sharpe_variance must be non-negative")
    if n_trials == 1:
        return 0.0
    z1 = norm_ppf(1.0 - 1.0 / n_trials)
    z2 = norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sharpe_variance) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


@dataclass(frozen=True)
class DeflatedSharpe:
    sharpe: float
    benchmark: float
    dsr: float
    n_trials: int
    skew: float
    kurt: float


def deflated_sharpe(returns: FloatArray, trial_sharpes: Sequence[float]) -> DeflatedSharpe:
    """Deflated Sharpe ratio of ``returns``, the selected trial among ``trial_sharpes``.

    ``trial_sharpes`` are the per-period Sharpe ratios of every variant tried, including the
    selected one; their dispersion sets the benchmark the selected Sharpe must beat.
    """
    trials = np.asarray(trial_sharpes, dtype=np.float64)
    if trials.shape[0] < 1:
        raise ValueError("need at least one trial")
    variance = float(trials.var(ddof=1)) if trials.shape[0] > 1 else 0.0
    benchmark = expected_max_sharpe(int(trials.shape[0]), variance)
    sr = sharpe_ratio(returns)
    skew, kurt = moments(returns)
    dsr = probabilistic_sharpe(sr, benchmark, int(returns.shape[0]), skew, kurt)
    return DeflatedSharpe(sr, benchmark, dsr, int(trials.shape[0]), skew, kurt)


# --- Probability of backtest overfitting ----------------------------------------------------


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: FloatArray
    n_combinations: int


def pbo_cscv(matrix: FloatArray, n_blocks: int = 16) -> PBOResult:
    """Probability of backtest overfitting via CSCV.

    ``matrix`` is ``(T, N)``: per-period returns of ``N`` variants over the same ``T`` periods.
    Rows are cut into ``n_blocks`` contiguous blocks; for every way of choosing half of them as
    in-sample, the in-sample best variant (by Sharpe) is ranked out-of-sample. PBO is the share of
    splits in which that variant lands at or below the out-of-sample median (logit <= 0).
    """
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("matrix must be (T, N) with N >= 2")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks must be an even number >= 2")
    t, n = matrix.shape
    if t < 2 * n_blocks:
        raise ValueError("need at least two rows per block")
    blocks = np.array_split(np.arange(t), n_blocks)
    counts = np.array([b.shape[0] for b in blocks], dtype=np.float64)
    sums = np.stack([matrix[b].sum(axis=0) for b in blocks])
    squares = np.stack([(matrix[b] ** 2).sum(axis=0) for b in blocks])
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    in_mask = np.zeros((len(combos), n_blocks))
    for row, combo in enumerate(combos):
        in_mask[row, list(combo)] = 1.0

    def sharpes(mask: FloatArray) -> FloatArray:
        k = (mask @ counts)[:, None]
        mean = (mask @ sums) / k
        var = ((mask @ squares) - k * mean**2) / (k - 1.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        return np.where(sd > 0.0, mean / np.where(sd > 0.0, sd, 1.0), 0.0)

    is_sr = sharpes(in_mask)
    oos_sr = sharpes(1.0 - in_mask)
    best = np.argmax(is_sr, axis=1)
    chosen = oos_sr[np.arange(len(combos)), best][:, None]
    below = (oos_sr < chosen).sum(axis=1)
    ties = (oos_sr == chosen).sum(axis=1)
    rank = below + (ties + 1) / 2.0
    omega = rank / (n + 1.0)
    logits = np.log(omega / (1.0 - omega))
    return PBOResult(float(np.mean(logits <= 0.0)), logits, len(combos))


# --- Monte-Carlo position sizing -------------------------------------------------------------


@dataclass(frozen=True)
class SizingResult:
    fraction: float
    breach_probability: float
    fractions: tuple[float, ...]
    probabilities: tuple[float, ...]


def _breach_probability(paths: FloatArray, fraction: float, max_dd: float) -> FloatArray:
    scaled = fraction * paths
    ruined = np.any(scaled <= -1.0, axis=1)
    log_eq = np.cumsum(np.log1p(np.maximum(scaled, -1.0 + 1e-12)), axis=1)
    log_eq = np.concatenate((np.zeros((paths.shape[0], 1)), log_eq), axis=1)
    worst = np.max(np.maximum.accumulate(log_eq, axis=1) - log_eq, axis=1)
    drawdown = 1.0 - np.exp(-worst)
    return np.asarray(ruined | (drawdown > max_dd), dtype=np.float64)


def mc_position_fraction(
    returns: FloatArray,
    *,
    max_dd: float,
    alpha: float,
    fractions: Sequence[float],
    n_paths: int = 1000,
    mean_block: float = 20.0,
    seed: int = 0,
) -> SizingResult:
    """Largest fraction ``f`` with ``P(max drawdown of f * returns > max_dd) <= alpha``.

    Paths are stationary-bootstrap resamples of ``returns`` (same length), compounded; a path on
    which ``f * r <= -1`` counts as a breach. Fractions are scanned in increasing order and the
    scan stops at the first breach of ``alpha``, so the answer is conservative if the breach
    probability is not monotone on the grid. Returns fraction 0 if the smallest fraction breaches.
    ``probabilities`` covers only the fractions actually evaluated.
    """
    grid = sorted(float(f) for f in fractions)
    if not grid or grid[0] < 0.0:
        raise ValueError("fractions must be non-empty and non-negative")
    if not 0.0 < max_dd < 1.0 or not 0.0 <= alpha < 1.0:
        raise ValueError("max_dd must lie in (0, 1) and alpha in [0, 1)")
    x = np.asarray(returns, dtype=np.float64)
    chunks = [x[idx] for idx in _bootstrap_chunks(x.shape[0], n_paths, mean_block, seed)]
    chosen, chosen_prob = 0.0, 0.0
    probs: list[float] = []
    for f in grid:
        prob = sum(float(_breach_probability(c, f, max_dd).sum()) for c in chunks) / n_paths
        probs.append(prob)
        if prob > alpha:
            break
        chosen, chosen_prob = f, prob
    return SizingResult(chosen, chosen_prob, tuple(grid[: len(probs)]), tuple(probs))
