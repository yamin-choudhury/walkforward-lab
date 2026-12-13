"""Seeded synthetic data generators.

Everything in this repo runs on data produced here. Nothing models a real instrument.

Two generators:

* :func:`make_returns` - a bar return series whose next return is partly predicted by an
  observable z-score of the log price (``beta > 0``: "planted") or not at all (``beta = 0``:
  "null"). Volatility switches between two regimes via a Markov chain. With the same seed,
  the planted and null series share every random draw, so they differ only through ``beta``.
* :func:`make_power_prices` - a half-hourly power-style price: a slowly drifting level plus an
  Ornstein-Uhlenbeck deviation plus rare, fast-decaying jump spikes. It is simulated on an
  intrabar grid so each bar has a genuine open, high, low and close for pessimistic fills.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ReturnSeries:
    """A synthetic bar return series.

    ``returns[t]`` is the log return over bar ``t-1 -> t`` (``returns[0] == 0``).
    ``signal[t]`` is observable at the close of bar ``t`` and drives ``returns[t+1]``:
    ``returns[t+1] = vol[t+1] * (beta * signal[t] + noise)``.
    """

    returns: FloatArray
    signal: FloatArray
    vol: FloatArray
    regime: IntArray
    beta: float

    def __len__(self) -> int:
        return int(self.returns.shape[0])

    @property
    def log_price(self) -> FloatArray:
        return np.cumsum(self.returns)


def make_returns(
    n: int,
    beta: float,
    seed: int,
    *,
    signal_window: int = 20,
    vol_levels: tuple[float, float] = (0.01, 0.025),
    switch_prob: float = 0.01,
) -> ReturnSeries:
    """Generate a return series with a planted (``beta > 0``) or absent (``beta = 0``) edge.

    The observable driver is ``signal[t] = -zscore(log_price, signal_window)[t]``, i.e. a weak
    pull back towards the trailing mean. Noise and regime draws depend only on ``seed``.
    """
    if n <= signal_window + 1:
        raise ValueError("n must exceed signal_window + 1")
    if signal_window < 2:
        raise ValueError("signal_window must be at least 2")
    if not 0.0 <= switch_prob <= 1.0:
        raise ValueError("switch_prob must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    switches = rng.random(n) < switch_prob
    regime = (np.cumsum(switches) % 2).astype(np.int64)
    vol = np.asarray(vol_levels, dtype=np.float64)[regime]

    returns = np.zeros(n)
    signal = np.zeros(n)
    log_price = np.zeros(n)
    # Running sums over the trailing window log_price[t - signal_window + 1 .. t];
    # log_price[0] == 0 so it is implicitly in the initial sums.
    window_sum = 0.0
    window_sq = 0.0
    for t in range(1, n):
        returns[t] = vol[t] * (beta * signal[t - 1] + noise[t])
        log_price[t] = log_price[t - 1] + returns[t]
        window_sum += log_price[t]
        window_sq += log_price[t] * log_price[t]
        if t >= signal_window:
            dropped = log_price[t - signal_window]
            window_sum -= dropped
            window_sq -= dropped * dropped
            mean = window_sum / signal_window
            var = max(window_sq / signal_window - mean * mean, 0.0)
            sd = math.sqrt(var)
            signal[t] = -(log_price[t] - mean) / sd if sd > 0.0 else 0.0
    return ReturnSeries(returns=returns, signal=signal, vol=vol, regime=regime, beta=beta)


@dataclass(frozen=True)
class OHLCBars:
    """OHLC bars built from an intrabar path. ``open[t] == close[t-1]`` (no gaps)."""

    open: FloatArray
    high: FloatArray
    low: FloatArray
    close: FloatArray

    def __len__(self) -> int:
        return int(self.close.shape[0])


def make_power_prices(
    n_bars: int,
    seed: int,
    *,
    substeps: int = 6,
    level: float = 60.0,
    level_vol: float = 0.5,
    kappa: float = 0.02,
    ou_vol: float = 1.2,
    spike_rate: float = 0.004,
    spike_scale: float = 25.0,
    spike_kappa: float = 0.5,
) -> OHLCBars:
    """Simulate a half-hourly power-style price and return its OHLC bars.

    Per bar (time unit = one bar, simulated on ``substeps`` intrabar steps):

    * level ``L``: random walk with volatility ``level_vol`` per bar;
    * deviation ``X``: Ornstein-Uhlenbeck, ``dX = -kappa X dt + ou_vol dW``;
    * spike ``S``: jumps with intensity ``spike_rate`` per bar, exponential size with mean
      ``spike_scale`` (80% upward), decaying at rate ``spike_kappa``.

    Price = ``L + X + S``. Units are arbitrary "price units"; nothing is calibrated to a market.
    """
    if n_bars < 2:
        raise ValueError("n_bars must be at least 2")
    if substeps < 1:
        raise ValueError("substeps must be at least 1")
    rng = np.random.default_rng(seed)
    steps = n_bars * substeps
    dt = 1.0 / substeps
    sq = math.sqrt(dt)
    level_shocks = (rng.standard_normal(steps) * level_vol * sq).tolist()
    ou_shocks = (rng.standard_normal(steps) * ou_vol * sq).tolist()
    jumps = (rng.random(steps) < spike_rate * dt).tolist()
    sizes = rng.exponential(spike_scale, steps)
    signs = np.where(rng.random(steps) < 0.8, 1.0, -1.0)
    jump_sizes = (sizes * signs).tolist()

    path = np.empty(steps + 1)
    lvl, dev, spike = level, 0.0, 0.0
    path[0] = lvl
    ou_decay = 1.0 - kappa * dt
    spike_decay = 1.0 - spike_kappa * dt
    for i in range(steps):
        lvl += level_shocks[i]
        dev = dev * ou_decay + ou_shocks[i]
        spike = spike * spike_decay + (jump_sizes[i] if jumps[i] else 0.0)
        path[i + 1] = lvl + dev + spike

    opens = path[0:-1:substeps].copy()
    closes = path[substeps::substeps].copy()
    windows = np.lib.stride_tricks.sliding_window_view(path, substeps + 1)[::substeps]
    return OHLCBars(
        open=opens,
        high=windows.max(axis=1),
        low=windows.min(axis=1),
        close=closes,
    )
