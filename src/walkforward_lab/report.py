"""Plain-text reports for the CLI. Deterministic: no timings, dates or machine details."""

from __future__ import annotations

import math

from walkforward_lab.causality import CheckResult
from walkforward_lab.data import make_power_prices, make_returns
from walkforward_lab.experiment import (
    LabConfig,
    LeakageRow,
    PowerResult,
    Significance,
    Validation,
    evaluation_start,
    leakage_table,
    power_walkforward,
    significance,
)


def fmt(x: float, digits: int = 2) -> str:
    """Fixed-point formatting that never prints a negative zero."""
    if math.isnan(x):
        return "n/a"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    text = f"{x:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text


def _validation_label(row: LeakageRow, cfg: LabConfig) -> str:
    if row.validation is Validation.KFOLD:
        return f"shuffled {cfg.kfold_splits}-fold"
    return f"purged walk-forward ({cfg.n_splits} folds)"


def _leakage_section(rows: list[LeakageRow], cfg: LabConfig) -> list[str]:
    v = cfg.base_variant
    lines = [
        "(i) Leakage: gross out-of-sample Sharpe; same model, validation x features",
        f"    model: L2 logistic + Platt calibration, {v.label}",
        f"    {'validation':<34}{'features':<10}{'planted':>9}{'null':>9}",
    ]
    for row in rows:
        features = "leaky" if row.leaky else "causal"
        lines.append(
            f"    {_validation_label(row, cfg):<34}{features:<10}"
            f"{fmt(row.sharpe_planted):>9}{fmt(row.sharpe_null):>9}"
        )
    return lines


def _significance_section(results: dict[str, Significance], cfg: LabConfig) -> list[str]:
    lines = [
        f"(ii) Significance: best of {len(cfg.variants)} variants under "
        f"purged walk-forward, net of {fmt(cfg.costs.per_unit_bps, 1)} bps per unit traded",
        f"    verdict 'edge' requires DSR >= {fmt(cfg.dsr_threshold)} and PBO < 0.50",
        f"    {'data':<9}{'selected variant':<28}{'Sharpe [95% CI]':<22}"
        f"{'DSR':>7}{'PBO':>7}  verdict",
    ]
    for name, sig in results.items():
        ci = sig.sharpe_ci
        interval = f"{fmt(ci.estimate)} [{fmt(ci.low)}, {fmt(ci.high)}]"
        verdict = "edge" if sig.edge else "no edge"
        lines.append(
            f"    {name:<9}{sig.best.label:<28}{interval:<22}"
            f"{fmt(sig.deflated.dsr, 3):>7}{fmt(sig.pbo.pbo):>7}  {verdict}"
        )
    return lines


def _cost_section(results: dict[str, Significance], cfg: LabConfig) -> list[str]:
    header = "".join(f"{fmt(m, 0) + 'x':>8}" for m in cfg.cost_multipliers)
    lines = [
        "(iii) Cost sensitivity: net Sharpe of the selected variant vs cost multiplier",
        f"    {'multiplier':<10}{header}{'break-even':>13}",
    ]
    for name, sig in results.items():
        cells = "".join(f"{fmt(s):>8}" for s in sig.costs.sharpes)
        be = sig.costs.break_even
        be_text = "n/a" if math.isnan(be) else fmt(be) + "x"
        lines.append(f"    {name:<10}{cells}{be_text:>13}")
    lines.append(
        "    break-even = gross mean P&L / mean cost; it only matters where there is an edge"
    )
    limit = f"P(DD > {fmt(100 * cfg.max_drawdown, 0)}%) <= {fmt(100 * cfg.drawdown_alpha, 0)}%"
    lines.append(
        f"    {'data':<10}{'turnover/bar':>14}{'max DD at 1x':>15}   largest size with {limit}"
    )
    for name, sig in results.items():
        lines.append(
            f"    {name:<10}{fmt(sig.turnover, 3):>14}{fmt(100 * sig.max_drawdown, 1) + '%':>15}"
            f"   {fmt(sig.sizing.fraction)}x"
        )
    return lines


def _power_section(power: PowerResult, cfg: LabConfig) -> list[str]:
    chosen = " ".join(f"{w}/{fmt(e, 1)}" for w, e in power.chosen)
    mid = power.runs[0]
    lines = [
        "(iv) Power-price mean reversion (simulated half-hourly OU + spikes, "
        f"{cfg.power_bars} bars, {cfg.power_splits}-fold walk-forward)",
        "    window/entry chosen per fold on training rows by mid-fill Sharpe:",
        f"      {chosen}",
        f"    {power.trades} out-of-sample trades; mean bar high-low range "
        f"{fmt(power.mean_range)} price units",
        f"    {'fill rule':<36}{'Sharpe':>8}{'total P&L':>12}{'vs mid':>9}",
    ]
    for run in power.runs:
        if run.pessimism == 0.0:
            rule = "mid (fill at bar open)"
        elif run.pessimism == 1.0:
            rule = "worst (buy the high, sell the low)"
        else:
            rule = f"pessimistic, {fmt(run.pessimism)} of the range"
        share = run.total_pnl / mid.total_pnl if mid.total_pnl > 0 else math.nan
        lines.append(
            f"    {rule:<36}{fmt(run.sharpe):>8}{fmt(run.total_pnl, 1):>12}"
            f"{fmt(100 * share, 0) + '%':>9}"
        )
    return lines


def demo_report(cfg: LabConfig | None = None) -> str:
    """Run every experiment and return the demo report."""
    cfg = cfg or LabConfig()
    planted = make_returns(cfg.n, cfg.beta, cfg.seed)
    null = make_returns(cfg.n, 0.0, cfg.seed)
    start = evaluation_start(cfg.n, cfg.n_splits)
    rows = leakage_table(planted, null, cfg)
    results = {"planted": significance(planted, cfg), "null": significance(null, cfg)}
    power = power_walkforward(make_power_prices(cfg.power_bars, cfg.seed), cfg)
    lines = [
        f"walkforward-lab demo (synthetic data only, seed {cfg.seed})",
        f"Return series: {cfg.n} bars with regime-switching volatility",
        f"  planted: beta = {fmt(cfg.beta)}; null: beta = 0 with the same random draws",
        f"All strategies scored on bars {start}-{cfg.n - 1}; Sharpe annualised at "
        f"{fmt(cfg.periods_per_year, 0)} bars/year",
        "",
        *_leakage_section(rows, cfg),
        "",
        *_significance_section(results, cfg),
        "",
        *_cost_section(results, cfg),
        "",
        *_power_section(power, cfg),
    ]
    return "\n".join(lines) + "\n"


def causal_report(results: list[CheckResult], n: int, n_cuts: int) -> str:
    """Format the harness results for ``walkforward-lab check-causal``."""
    lines = [
        f"Future-independence check: fn(x[:k]) == fn(x)[:k] at {n_cuts} random cuts "
        f"of a {n}-bar synthetic series",
        f"    {'component':<40}{'expected':<10}{'observed':<10}status",
    ]
    for r in results:
        expected = "causal" if r.expect_causal else "leaky"
        observed = "causal" if r.passed else "leaky"
        status = "ok" if r.as_expected else "UNEXPECTED"
        lines.append(f"    {r.name:<40}{expected:<10}{observed:<10}{status}")
        if not r.passed:
            lines.append(f"      {r.detail}")
    ok = all(r.as_expected for r in results)
    lines.append(
        "All components behaved as expected." if ok else "Harness found unexpected behaviour."
    )
    return "\n".join(lines) + "\n"
