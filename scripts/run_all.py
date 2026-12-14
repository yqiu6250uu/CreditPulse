"""End-to-end deterministic CreditPulse pipeline: run all models, generate charts, export verified JSON."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from creditpulse.credit.default_models import run_full_credit_suite
from creditpulse.credit.portfolio_credit import run_full_portfolio_credit_suite
from creditpulse.market.backtest import run_rolling_var_backtest
from creditpulse.market.stress_replay import run_stress_replays
from creditpulse.market.var_engine import compute_all_var_models
from creditpulse.viz.charts import (
    plot_backtest_and_2022_replay,
    plot_corporate_credit_stress,
    plot_ifrs9_ecl_and_basel_rwa,
    plot_market_var_distribution,
    plot_merton_and_el,
    plot_portfolio_credit_var_and_concentration,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    issuer_payload = json.loads((ROOT / "data" / "processed" / "issuer_financials.json").read_text(encoding="utf-8"))
    issuers = issuer_payload["issuers"]
    rf_rate = float(issuer_payload["risk_free_rate"])

    portfolio_meta = json.loads((ROOT / "data" / "processed" / "apac_us_portfolio_meta.json").read_text(encoding="utf-8"))
    prices = pd.read_csv(ROOT / "data" / "processed" / "apac_us_prices.csv", index_col="Date", parse_dates=True)
    weights = {k: float(v["weight"]) for k, v in portfolio_meta["assets"].items()}
    notional = float(portfolio_meta["portfolio_notional_usd"])

    # 1. Borrower-Level Credit Risk Suite (8 Audited SEC 10-K Borrowers: Spreading + Merton DD + Altman Z + IFRS 9)
    credit_suite = run_full_credit_suite(issuers)

    # 2. Portfolio-Level Credit Risk Suite (50k-Path Vasicek Credit VaR + IFRS 9 Multi-Scenario ECL + Basel III IRB RWA)
    portfolio_credit = run_full_portfolio_credit_suite(
        credit_suite, risk_free_rate=rf_rate, n_paths=50_000, seed=42
    )

    # 3. Market Risk Suite (95%/99% Historical, Parametric, 10k Cholesky MC, Student-t MC + Kupiec + 2022 Replay)
    var_output = compute_all_var_models(prices, weights, notional_usd=notional, mc_paths=10_000, seed=42)
    port_returns = var_output["_series"]["port_returns"]
    asset_returns = var_output["_series"]["asset_returns"]

    backtest_output = run_rolling_var_backtest(port_returns, window=250)
    replay_output = run_stress_replays(asset_returns, port_returns, weights, notional_usd=notional)

    # 4. Generate 6 publication-grade charts
    charts_dir = ROOT / "outputs" / "charts"
    plot_corporate_credit_stress(credit_suite, charts_dir / "01_corporate_credit_stress.png")
    plot_merton_and_el(credit_suite, charts_dir / "02_merton_dd_expected_loss.png")
    plot_market_var_distribution(var_output, charts_dir / "03_market_var_distribution.png")
    plot_backtest_and_2022_replay(backtest_output, replay_output, charts_dir / "04_kupiec_backtest_and_2022_replay.png")
    plot_portfolio_credit_var_and_concentration(
        portfolio_credit["credit_var_scenarios"]["moderate_stress"],
        portfolio_credit["credit_var_scenarios"]["base_case"],
        charts_dir / "05_portfolio_credit_var_and_concentration.png",
    )
    plot_ifrs9_ecl_and_basel_rwa(
        portfolio_credit["ifrs9_multi_scenario"],
        portfolio_credit["basel_irb"],
        charts_dir / "06_ifrs9_ecl_and_basel_rwa.png",
    )

    # 5. Build clean, JSON-serializable snapshot (preserving v1 schema keys + adding portfolio_credit_module)
    clean_var = {k: v for k, v in var_output.items() if not k.startswith("_")}
    clean_bt = {k: v for k, v in backtest_output.items() if not k.startswith("_")}
    clean_cvar = {
        k: {ck: cv for ck, cv in v.items() if not ck.startswith("_")}
        for k, v in portfolio_credit["credit_var_scenarios"].items()
    }
    clean_portfolio_credit = {
        "basel_irb": portfolio_credit["basel_irb"],
        "ifrs9_multi_scenario": portfolio_credit["ifrs9_multi_scenario"],
        "credit_var_scenarios": clean_cvar,
    }

    snapshot_body: dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "risk_free_rate": rf_rate,
        "credit_module": {
            "issuers": issuers,
            "scenario_results": credit_suite,
        },
        "portfolio_credit_module": clean_portfolio_credit,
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
    print(f"CreditPulse v2.0 Snapshot SHA-256: {sha256_hex[:16]}... ({len(canonical_bytes):,} bytes)\n")
    print("=== MODULE 1A: BORROWER CREDIT STRESS, MERTON DD & EL (8 BORROWERS, $500M EACH) ===")
    print(f"{'Ticker':<6} {'Scenario':<36} {'DSCR':>6} {'AltZ':>6} {'DD(σ)':>6} {'BlendPD':>8} {'EL($M)':>8} {'IFRS 9 Stage'}")
    print("-" * 116)
    for item in credit_suite:
        sp = item["spread"]
        dr = item["default_risk"]
        if dr["scenario_name"] in ("Base Case", "Moderate Stress (-20% Rev, +200 bps)"):
            print(
                f"{dr['ticker']:<6} {dr['scenario_name']:<36} {sp['dscr']:>5.2f}x {dr['altman_z_score']:>6.2f} "
                f"{dr['merton_dd']:>6.2f} {dr['blended_pd']*100:>7.2f}% "
                f"${dr['expected_loss_musd']:>6.2f}M  {dr['ifrs9_stage']}"
            )

    print("\n=== MODULE 1B: PORTFOLIO CREDIT VaR (50k VASICEK GAUSSIAN COPULA, $4.0B BOOK) ===")
    for label, key in [
        ("Base Case", "base_case"),
        ("Moderate Stress (-20%, +200bp)", "moderate_stress"),
        ("Severe Stress (-40%, +200bp)", "severe_stress"),
        ("Moderate + Crisis Corr (0.35)", "moderate_stress_crisis_corr_35"),
    ]:
        cv = clean_cvar[key]
        print(
            f"  {label:<32} | EL=${cv['simulated_el_musd']:>6.1f}M (Ana ${cv['analytical_el_musd']:>5.1f}M) | "
            f"99% VaR=${cv['credit_var_99_musd']:>6.0f}M | 99.9% VaR=${cv['credit_var_999_musd']:>6.0f}M | "
            f"99.9% ES=${cv['credit_cvar_999_musd']:>6.0f}M | Basel Cap=${cv['basel_irb_pillar1_capital_musd']:>5.0f}M | "
            f"Conc Add-on=${cv['concentration_capital_addon_musd']:>+6.0f}M"
        )

    print("\n  Top Euler 99% Tail ES Contributors (Moderate Stress):")
    for row in clean_cvar["moderate_stress"]["borrower_contributions"][:5]:
        print(
            f"    {row['ticker']:<5} | PD={row['pd_pct']:>5.2f}% | Exp={row['exposure_share_pct']:>4.1f}% | "
            f"Tail ES Share={row['euler_es99_share_pct']:>5.1f}% (${row['euler_es99_contrib_musd']:>5.1f}M) | "
            f"Conc={row['concentration_ratio']:.2f}x | Basel RW={row['basel_risk_weight_pct']:>5.1f}%"
        )

    ps = portfolio_credit["ifrs9_multi_scenario"]["portfolio_summary"]
    print(
        f"\n=== MODULE 1C: IFRS 9 PROBABILITY-WEIGHTED ECL & BASEL III IRB RWA ===\n"
        f"  IFRS 9 PW 12M ECL: ${ps['pw_12m_ecl_musd']:.2f}M -> Recognized ECL (with SICR Lifetime Cliff): "
        f"${ps['pw_recognized_ecl_musd']:.2f}M (+${ps['cliff_effect_musd']:.2f}M / +{ps['cliff_effect_pct']:.1f}%, {ps['recognized_ecl_bps']:.0f} bps of EAD)"
    )
    for r in portfolio_credit["basel_irb"]["scenario_summary"]:
        print(
            f"  Basel IRB [{r['scenario_name']:<36}] RWA=${r['total_rwa_musd']:>8,.1f}M "
            f"({r['rwa_density_pct']:>5.1f}% RW, {r['rwa_inflation_vs_base_pct']:>+5.1f}% vs Base) | "
            f"Pillar 1 Cap=${r['pillar1_capital_musd']:>6.1f}M"
        )

    print("\n=== MODULE 2: MARKET RISK VaR & KUPIEC BACKTEST ($10M APAC/US PORTFOLIO) ===")
    for row in clean_bt["kupiec_table"]:
        if row["regime"].startswith("2022") and np.isclose(row["confidence_level"], 0.99):
            print(
                f"  [2022 Shock] {row['method']:<20} 99% | Exc={row['exceptions']:>2}/{row['observations']} "
                f"(Exp {row['expected_exceptions']:>4.1f}) | LR={row['lr_pof']:>5.2f} | p={row['p_value']:.4f} | {row['basel_zone_250d']}"
            )


if __name__ == "__main__":
    import numpy as np
    main()
