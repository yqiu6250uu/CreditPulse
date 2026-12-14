"""Unit tests for Basel III IRB RWA, IFRS 9 multi-scenario ECL, and Vasicek Credit VaR."""

import json
from pathlib import Path

import numpy as np
import pytest

from creditpulse.credit.default_models import run_full_credit_suite
from creditpulse.credit.portfolio_credit import (
    basel_corporate_asset_correlation,
    compute_basel_irb_borrower,
    compute_basel_irb_suite,
    compute_ifrs9_multi_scenario_ecl,
    run_portfolio_credit_var,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_suite() -> list[dict]:
    payload = json.loads((ROOT / "data" / "processed" / "issuer_financials.json").read_text(encoding="utf-8"))
    return run_full_credit_suite(payload["issuers"])


def test_basel_irb_correlation_bounds_and_monotonicity() -> None:
    r_low = basel_corporate_asset_correlation(0.0005)
    r_mid = basel_corporate_asset_correlation(0.02)
    r_high = basel_corporate_asset_correlation(0.20)
    assert 0.12 <= r_high < r_mid < r_low <= 0.24

    # Higher PD and LGD must strictly increase capital charge K and RWA
    b_safe = compute_basel_irb_borrower("AAA", "Base", pd_val=0.0005, lgd=0.45, ead_musd=500.0)
    b_risky = compute_basel_irb_borrower("HY", "Base", pd_val=0.05, lgd=0.45, ead_musd=500.0)
    b_high_lgd = compute_basel_irb_borrower("HY", "Base", pd_val=0.05, lgd=0.60, ead_musd=500.0)

    assert b_risky.rwa_musd > b_safe.rwa_musd * 3
    assert b_high_lgd.rwa_musd == pytest.approx(b_risky.rwa_musd * (0.60 / 0.45), rel=1e-3)
    assert b_risky.pillar1_capital_musd == pytest.approx(0.08 * b_risky.rwa_musd, abs=0.1)


def test_basel_irb_rwa_procyclicality_under_stress() -> None:
    suite = _load_suite()
    irb = compute_basel_irb_suite(suite)
    by_sc = {r["scenario_name"]: r for r in irb["scenario_summary"]}
    assert by_sc["Moderate Stress (-20% Rev, +200 bps)"]["total_rwa_musd"] > by_sc["Base Case"]["total_rwa_musd"]
    assert by_sc["Severe Stress (-40% Rev, +200 bps)"]["total_rwa_musd"] > by_sc["Moderate Stress (-20% Rev, +200 bps)"]["total_rwa_musd"]


def test_ifrs9_multi_scenario_ecl_cliff_effect() -> None:
    suite = _load_suite()
    out = compute_ifrs9_multi_scenario_ecl(suite, lifetime_years=3, risk_free_rate=0.0488)
    ps = out["portfolio_summary"]
    assert ps["total_ead_musd"] == pytest.approx(4000.0)
    assert ps["pw_recognized_ecl_musd"] >= ps["pw_12m_ecl_musd"]
    assert ps["cliff_effect_musd"] > 0.0
    for row in out["borrower_ecl"]:
        assert row["pw_full_lifetime_ecl_musd"] >= row["pw_recognized_ecl_musd"] - 1e-3
        assert row["pw_recognized_ecl_musd"] >= row["pw_12m_ecl_musd"] - 1e-3


def test_vasicek_credit_var_euler_additivity_and_correlation_sensitivity() -> None:
    suite = _load_suite()
    res_base = run_portfolio_credit_var(
        suite, scenario_name="Moderate Stress (-20% Rev, +200 bps)", n_paths=50_000, seed=42
    )
    res_hi_corr = run_portfolio_credit_var(
        suite, scenario_name="Moderate Stress (-20% Rev, +200 bps)", n_paths=50_000, seed=42, correlation_override=0.35
    )

    # Tail quantile ordering
    assert res_base["credit_cvar_999_musd"] >= res_base["credit_var_999_musd"]
    assert res_base["credit_var_999_musd"] >= res_base["credit_var_99_musd"]
    assert res_base["credit_var_99_musd"] >= res_base["credit_var_95_musd"]

    # Euler Expected-Shortfall risk contributions must sum to 100% of Portfolio 99% Credit ES
    total_rc = sum(r["euler_es99_contrib_musd"] for r in res_base["borrower_contributions"])
    total_share = sum(r["euler_es99_share_pct"] for r in res_base["borrower_contributions"])
    assert total_rc == pytest.approx(res_base["credit_cvar_99_musd"], rel=0.01)
    assert total_share == pytest.approx(100.0, abs=0.2)

    # Higher systematic asset correlation increases extreme 99.9% tail risk
    assert res_hi_corr["credit_cvar_999_musd"] > res_base["credit_cvar_999_musd"]
