"""End-to-end deterministic CreditPulse pipeline: run all models, generate charts, export verified JSON."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from creditpulse.credit.default_models import run_full_credit_suite
from creditpulse.market.backtest import run_rolling_var_backtest
from creditpulse.market.stress_replay import run_stress_replays
from creditpulse.market.var_engine import compute_all_var_models
from creditpulse.viz.charts import (
    plot_backtest_and_2022_replay,
    plot_corporate_credit_stress,
    plot_market_var_distribution,
    plot_merton_and_el,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    issuer_payload = json.loads((ROOT / "data" / "processed" / "issuer_financials.json").read_text(encoding="utf-8"))
    issuers = issuer_payload["issuers"]

    portfolio_meta = json.loads((ROOT / "data" / "processed" / "apac_us_portfolio_meta.json").read_text(encoding="utf-8"))
    prices = pd.read_csv(ROOT / "data" / "processed" / "apac_us_prices.csv", index_col="Date", parse_dates=True)
    weights = {k: float(v["weight"]) for k, v in portfolio_meta["assets"].items()}
    notional = float(portfolio_meta["portfolio_notional_usd"])

    # 1. Corporate Credit Risk Suite (Spreading + Stress + Altman Z/Z'' + Merton DD + EL + IFRS 9)
    credit_suite = run_full_credit_suite(issuers)

    # 2. Market Risk Suite (95%/99% Historical, Parametric, 10k Cholesky MC, Student-t MC + Kupiec + 2022 Replay)
    var_output = compute_all_var_models(prices, weights, notional_usd=notional, mc_paths=10_000, seed=42)
    port_returns = var_output["_series"]["port_returns"]
    asset_returns = var_output["_series"]["asset_returns"]

    backtest_output = run_rolling_var_backtest(port_returns, window=250)
    replay_output = run_stress_replays(asset_returns, port_returns, weights, notional_usd=notional)

    # 3. Generate 4 publication-grade charts
    charts_dir = ROOT / "outputs" / "charts"
    plot_corporate_credit_stress(credit_suite, charts_dir / "01_corporate_credit_stress.png")
    plot_merton_and_el(credit_suite, charts_dir / "02_merton_dd_expected_loss.png")
    plot_market_var_distribution(var_output, charts_dir / "03_market_var_distribution.png")
    plot_backtest_and_2022_replay(backtest_output, replay_output, charts_dir / "04_kupiec_backtest_and_2022_replay.png")

    # 4. Build clean, JSON-serializable snapshot (stripped of internal pandas/numpy series)
    clean_var = {k: v for k, v in var_output.items() if not k.startswith("_")}
    clean_bt = {k: v for k, v in backtest_output.items() if not k.startswith("_")}

    snapshot_body: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "risk_free_rate": issuer_payload["risk_free_rate"],
        "credit_module": {
            "issuers": issuers,
            "scenario_results": credit_suite,
        },
        "market_module": {
            "portfolio_meta": portfolio_meta,
            "var_analysis": clean_var,
            "backtest": clean_bt,
            "stress_replays": replay_output,
        },
    }

    canonical_bytes = json.dumps(snapshot_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha256_hex = hashlib.sha256(canonical_bytes).hexdigest()
    snapshot_body["sha256"] = sha256_hex

    report_path = ROOT / "outputs" / "reports" / "creditpulse_snapshot.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(snapshot_body, indent=2), encoding="utf-8")

    # Print crisp executive audit summary
    print(f"CreditPulse Snapshot SHA-256: {sha256_hex[:16]}... ({len(canonical_bytes):,} bytes)\n")
    print("=== MODULE 1: CREDIT RISK, MERTON DD & EXPECTED LOSS ($500M FACILITY) ===")
    print(f"{'Ticker':<6} {'Scenario':<36} {'AltZ':>6} {'Zone':<9} {'DD(σ)':>6} {'BlendPD':>8} {'LGD':>6} {'EL($M)':>8} {'IFRS 9 Stage'}")
    print("-" * 116)
    for item in credit_suite:
        dr = item["default_risk"]
        print(
            f"{dr['ticker']:<6} {dr['scenario_name']:<36} {dr['altman_z_score']:>6.2f} {dr['altman_zone']:<9} "
            f"{dr['merton_dd']:>6.2f} {dr['blended_pd']*100:>7.2f}% {dr['lgd']*100:>5.0f}% "
            f"${dr['expected_loss_musd']:>6.2f}M  {dr['ifrs9_stage']}"
        )

    print("\n=== MODULE 2A: MARKET RISK VaR & CVaR ($10M APAC/US PORTFOLIO, 1-DAY) ===")
    print(f"{'Method':<34} {'Conf':>5} {'1D VaR%':>8} {'1D CVaR%':>9} {'1D VaR($)':>11} {'1D CVaR($)':>12}")
    print("-" * 86)
    for row in clean_var["var_table"]:
        print(
            f"{row['method']:<34} {int(row['confidence_level']*100):>4}% "
            f"{row['var_1d_pct']:>7.2f}% {row['cvar_1d_pct']:>8.2f}% "
            f"${row['var_1d_usd']:>10,.0f} ${row['cvar_1d_usd']:>11,.0f}"
        )

    print("\n=== MODULE 2B: KUPIEC POF BACKTEST (ROLLING 250-DAY WINDOW) ===")
    for row in clean_bt["kupiec_table"]:
        if row["regime"].startswith("Full") or row["regime"].startswith("2022"):
            print(
                f"  [{row['regime']:<30}] {row['method']:<20} {int(row['confidence_level']*100)}% | "
                f"Exc={row['exceptions']:>2}/{row['observations']} (Exp {row['expected_exceptions']:>4.1f}) | "
                f"LR={row['lr_pof']:>5.2f} | p={row['p_value']:.4f} | {row['model_verdict']} | {row['basel_zone_250d']}"
            )

    r22 = replay_output["rate_shock_2022"]
    cs = replay_output["correlation_regime_shift"]
    print(
        f"\n=== MODULE 2C: 2022 RATE-SHOCK REPLAY ({r22['start_date']} to {r22['end_date']}) ===\n"
        f"  Cumulative Return: {r22['cumulative_return_pct']:.2f}% (${r22['cumulative_pnl_usd']:,.0f}) | "
        f"Max Drawdown: {r22['max_drawdown_pct']:.2f}% | Worst Day: {r22['worst_day_pct']:.2f}% ({r22['worst_day_date']})\n"
        f"  SPY-TLT Correlation Shift: Pre-2022 = {cs['pre_2022_spy_tlt_corr']:+.3f} -> 2022 = {cs['year_2022_spy_tlt_corr']:+.3f} -> Post-2022 = {cs['post_2022_spy_tlt_corr']:+.3f}"
    )


if __name__ == "__main__":
    main()
