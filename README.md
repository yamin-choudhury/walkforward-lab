# walkforward-lab

Most ML-on-time-series results are leakage: a feature that peeks at the future, or a validation scheme that lets overlapping labels carry test outcomes into training, makes a worthless model look excellent. This repo makes that failure visible on synthetic data and applies the tests that separate a real edge from a lucky backtest (purged walk-forward validation, a future-independence harness, bootstrap confidence intervals, the deflated Sharpe ratio and the probability of backtest overfitting), using NumPy only.

The same traps apply to anyone forecasting prices, demand or load.

Not investment advice; synthetic data only.

## Architecture

```mermaid
flowchart LR
    data["data.py<br/>planted and null return series<br/>OU power price with OHLC bars"]
    features["features.py<br/>causal and leaky rolling features<br/>overlapping forward-return labels"]
    models["models.py<br/>logistic regression, Platt scaling"]
    validation["validation.py<br/>PurgedWalkForward, shuffled KFold<br/>out-of-sample positions"]
    signals["signals.py<br/>z-score mean reversion"]
    backtest["backtest.py<br/>timing, bps costs, pessimistic fills"]
    stats["stats.py<br/>bootstrap CI, DSR, PBO, sizing"]
    causality["causality.py<br/>assert_causal harness"]
    experiment["experiment.py<br/>leakage table, significance, power study"]
    cli["report.py and cli.py"]

    data --> features --> validation
    models --> validation
    validation --> backtest
    data --> signals --> backtest
    backtest --> stats
    stats --> experiment --> cli
    causality -. checks .-> features
    causality -. checks .-> signals
    causality -. checks .-> backtest
```

## What the demo shows

<!-- demo-output:start -->
```text
walkforward-lab demo (synthetic data only, seed 0)
Return series: 5000 bars with regime-switching volatility
  planted: beta = 0.12; null: beta = 0 with the same random draws
All strategies scored on bars 556-4999; Sharpe annualised at 252 bars/year

(i) Leakage: gross out-of-sample Sharpe; same model, validation x features
    model: L2 logistic + Platt calibration, windows=5,20,60 h=5 l2=1
    validation                        features    planted     null
    shuffled 5-fold                   leaky          6.80     7.15
    shuffled 5-fold                   causal         2.00     0.37
    purged walk-forward (8 folds)     leaky          6.72     7.04
    purged walk-forward (8 folds)     causal         1.46     0.06

(ii) Significance: best of 24 variants under purged walk-forward, net of 10.0 bps per unit traded
    verdict 'edge' requires DSR >= 0.95 and PBO < 0.50
    data     selected variant            Sharpe [95% CI]           DSR    PBO  verdict
    planted  windows=20 h=10 l2=1        1.20 [0.84, 1.60]       1.000   0.30  edge
    null     windows=5,20,60 h=10 l2=1   0.01 [-0.45, 0.51]      0.081   0.17  no edge

(iii) Cost sensitivity: net Sharpe of the selected variant vs cost multiplier
    multiplier      0x      1x      2x      4x      8x   break-even
    planted       1.52    1.20    0.88    0.24   -1.03        4.75x
    null          0.09    0.01   -0.08   -0.25   -0.58        1.06x
    break-even = gross mean P&L / mean cost; it only matters where there is an edge
    data        turnover/bar   max DD at 1x   largest size with P(DD > 20%) <= 5%
    planted            0.090           6.7%   1.50x
    null               0.015          30.1%   0.50x

(iv) Power-price mean reversion (simulated half-hourly OU + spikes, 8640 bars, 6-fold walk-forward)
    window/entry chosen per fold on training rows by mid-fill Sharpe:
      192/1.0 192/1.0 96/1.0 192/1.0 192/1.5 192/1.5
    676 out-of-sample trades; mean bar high-low range 1.68 price units
    fill rule                             Sharpe   total P&L   vs mid
    mid (fill at bar open)                  8.60       624.9     100%
    pessimistic, 0.25 of the range          6.62       458.0      73%
    pessimistic, 0.50 of the range          4.33       291.0      47%
    worst (buy the high, sell the low)     -0.63       -42.9      -7%
```
<!-- demo-output:end -->

- **Leaky features look superb on pure noise, under either validation scheme.** Centred windows give an out-of-sample Sharpe of about 7 on the null series even under purged walk-forward. Validation cannot rescue a feature that reads the future; that is the job of the causality harness, which rejects these features (`walkforward-lab check-causal`).
- **Shuffled k-fold flatters causal features too, but modestly.** On the null series it reports 0.37 against 0.06 for purged walk-forward; on the planted series 2.00 against 1.46. The gap comes from overlapping 5-bar labels and from training on the future. It is small because the model is a six-parameter logistic regression; higher-capacity models exploit overlap far more, and that is not shown here.
- **The significance tests reach the right verdicts.** The planted series' best variant is the 20-bar window, which is the window the generator uses, with a net Sharpe of 1.20 (95% CI 0.84 to 1.60) and a DSR of 1.000 after correcting for 24 variants. On the null series the best of 24 variants scores 0.01, with a DSR of 0.081.
- **PBO alone would not have rejected the null.** It is 0.17 there and 0.30 on the planted series. PBO measures how stable the ranking of variants is out of sample; when the variants are highly correlated it can be low with no edge at all. The DSR is what rejects the null.
- **Costs bite quickly.** The planted edge breaks even at 4.75 times the base 10 bps per unit traded, and at 4x the Sharpe is down to 0.24. The null break-even (1.06x) and sizing rows are printed for completeness and mean nothing without an edge.
- **The power-price result shows how fragile fills are, not that the strategy works.** The OU price reverts by construction, so a mid-fill Sharpe of 8.60 is expected and is not evidence of anything. Pricing the same trades at half the bar's adverse range keeps 47% of the mid-fill P&L, and buying the high and selling the low turns it negative. Parameters were chosen on mid fills, as a naive study would.

## Quickstart

```bash
uv sync
uv run pytest
uv run walkforward-lab demo
```

## How it works

**Synthetic data** (`src/walkforward_lab/data.py`). The return generator draws `r[t+1] = vol[t+1] * (beta * x[t] + noise)`, where `x[t]` is minus the 20-bar z-score of the log price (a weak pull back to the trailing mean) and volatility switches between two regimes through a Markov chain. The null series reuses the seed with `beta = 0`, so planted and null differ only in the planted term. The power-price generator simulates a drifting level, an Ornstein-Uhlenbeck deviation and rare, fast-decaying spikes on six intrabar steps per half-hour bar, so every bar has a genuine open, high, low and close.

**Features and labels** (`src/walkforward_lab/features.py`). For each window the model sees the z-score of the log price and a moving-average momentum ratio. The leaky variant changes one thing: the windows are centred instead of trailing, so each row reads up to half a window of future returns. Labels are forward returns over `h` bars. Consecutive labels share `h - 1` returns, so a test row's outcome is largely present in its neighbours' labels: shuffle rows into folds and the training set contains the answer.

**Future-independence harness** (`src/walkforward_lab/causality.py`). `assert_causal(fn, series, cuts)` checks that `fn(series[:k])` equals `fn(series)[:k]` at each cut. Hypothesis drives it over random series and cuts for the causal feature matrix, the z-score signal and both backtesters (`tests/test_causality.py`). The same harness rejects the centred features and the forward labels, which shows it can fail. Rolling statistics are computed window by window rather than from running sums, so prefix and full-series values are bit-identical rather than merely close.

**Validation** (`src/walkforward_lab/validation.py`). `PurgedWalkForward(n_splits, horizon, embargo)` cuts the series into contiguous blocks and trains each fold only on earlier rows. Purging drops any training row whose label window `[i+1, i+h]` reaches into the test block. The embargo drops the rows that immediately follow every earlier test block. In a forward-only split that is a conservative extra: those rows are in the past, but their rolling features straddle a block that has already been scored. Platt calibration is fitted on the most recent training rows, purged against the rows used to fit the model, so nothing from the test block reaches the calibrator. Property tests check that test blocks are ordered, contiguous and disjoint, that no training label overlaps a test label, that embargoed rows never appear, and that calibration rows precede the test block. The naive `KFold` shuffles rows and calibrates on a random subset, as a careless pipeline would.

**Backtester** (`src/walkforward_lab/backtest.py`). A position decided at the close of bar `t` earns the move over bar `t+1`. Costs are `spread / 2 + commission + slippage` basis points per unit of position traded. Against OHLC bars the order executes during the next bar: buys fill at `open + p * (high - open)` and sells at `open - p * (open - low)`, where `p = 0` is the mid case and `p = 1` buys the high and sells the low. A property test checks that more pessimism never improves any bar's P&L. Costs enter linearly, so the break-even multiplier is computed exactly, as gross mean P&L over mean cost, rather than read off the grid.

**Statistics** (`src/walkforward_lab/stats.py`).
- Stationary bootstrap (Politis and Romano): resampling blocks of geometric length keeps the serial dependence that an iid bootstrap destroys. In `tests/test_stats.py` the 95% interval covers the true Sharpe in 94.5% of 200 simulated series.
- Deflated Sharpe ratio (Bailey and Lopez de Prado): try 24 variants of a worthless model and the best one will show a positive Sharpe by chance. The DSR asks whether the selected Sharpe beats the expected maximum of that many skill-less trials, given their dispersion, and widens the standard error for skew and fat tails. In the tests, the best of 20 null strategies passes a naive 95% test in 62% of 200 simulations and the deflated test in none.
- Probability of backtest overfitting via CSCV: cut the variant return matrix into 16 blocks, use every half as in-sample, and count how often the in-sample winner lands at or below the out-of-sample median. Equally skill-less variants give about 0.5 and one dominant variant gives about 0.
- Monte-Carlo sizing: the largest multiple of the strategy's positions for which bootstrapped paths breach a 20% drawdown at most 5% of the time.

**Experiments and CLI** (`src/walkforward_lab/experiment.py`, `report.py`, `cli.py`). The variant grid is 4 window sets x 3 horizons x 2 regularisation strengths. The power study chooses a z-score window and entry threshold on each fold's training rows using mid fills, then prices the same out-of-sample trades under each fill rule. `walkforward-lab check-causal` runs the harness over the built-in pipeline and exits non-zero if any component behaves unexpectedly. `tests/test_stability.py` reruns the full demo configuration on four other seeds and asserts the qualitative conclusions (leaky beats purged on null data, null verdict "no edge", planted verdict "edge"), so the README seed is not a cherry-pick. `tests/test_readme_demo.py` asserts that the block above is byte-for-byte the live output.

## Design trade-offs and limitations

- **Synthetic data understates fat tails and regime shifts.** Noise is Gaussian within two fixed volatility regimes and the planted relationship never decays. Real series have heavier tails, structural breaks and edges that fade once traded, so the planted edge here is easier to recover than anything real.
- **The fill model is a heuristic, not order-book simulation.** A fixed fraction of the bar's range stands in for queue position, market impact and partial fills. It brackets the outcome between mid and worst case rather than predicting it.
- **CSCV assumes the variant grid is the full search actually performed.** If more variants, features or seeds were tried off the books, both PBO and the DSR are too generous. The DSR also counts the 24 variants as 24 trials; they are strongly correlated, and estimating the effective number of independent trials (for example by clustering their returns) would be the next refinement.
- **The model is deliberately low-capacity.** A six-parameter logistic regression cannot memorise neighbouring rows, so shuffled k-fold with causal features inflates the Sharpe only modestly here.
- **Scale.** Everything is in memory and single-threaded; the bootstrap and CSCV are vectorised and the demo runs in a few seconds. With thousands of variants the CSCV combinations would need to be sampled rather than enumerated.
- **What I would add next:** purged cross-validation for meta-labelling (a secondary model that sizes or filters the primary signal, which needs its own purge against the primary model's label windows), and transaction-cost models fitted from real fills (spread and impact as functions of size, volatility and time of day) in place of fixed basis points.

## Licence

MIT. See `LICENSE`.
