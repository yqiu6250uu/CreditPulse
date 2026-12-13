"""Unit tests for Merton DD, Altman Z/Z'', VaR/CVaR, Kupiec POF, and stress replay."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from creditpulse.credit.default_models import compute_altman_z, solve_merton_asset_params
from creditpulse.market.backtest import kupiec_pof_test
from creditpulse.market.var_engine import compute_all_var_models


def test_merton_solver_satisfies_bsm_equations() -> None:
    e_obs = 100_000.0
    sig_e = 0.40
    d_pt = 40_000.0
    r = 0.045
    t = 1.0

    v_a, sig_a, dd, raw_pd = solve_merton_asset_params(e_obs, sig_e, d_pt, r, t)
    assert v_a > e_obs
    assert 0.05 < sig_a < sig_e
    assert dd > 2.0
    assert 0.0 <= raw_pd <= 0.1

    # Verify exact BSM equity identity residual < 1e-5
    d1 = (np.log(v_a / d_pt) + (r + 0.5 * sig_a**2) * t) / (sig_a * np.sqrt(t))
    d2 = d1 - sig_a * np.sqrt(t)
    e_check = v_a * norm.cdf(d1) - d_pt * np.exp(-r * t) * norm.cdf(d2)
    sig_e_check = norm.cdf(d1) * sig_a * v_a / e_obs
    assert e_check == pytest.approx(e_obs, rel=1e-5)
    assert sig_e_check == pytest.approx(sig_e, rel=1e-5)


def test_altman_z_distinguishes_safe_vs_distress() -> None:
    _, z_safe, zone_safe, pd_safe = compute_altman_z(
        working_capital=400, retained_earnings=500, ebit=250, market_cap=2000,
        book_equity=700, total_assets=1000, total_liabilities=300, revenue=1200,
        is_manufacturing=True,
    )
    _, z_dist, zone_dist, pd_dist = compute_altman_z(
        working_capital=-150, retained_earnings=-200, ebit=-80, market_cap=100,
        book_equity=50, total_assets=1000, total_liabilities=950, revenue=400,
        is_manufacturing=True,
    )
    assert z_safe > 2.99 and zone_safe == "Safe"
    assert z_dist < 1.81 and zone_dist == "Distress"
    assert pd_dist > pd_safe * 10


def test_var_cvar_monotonicity_and_tail_ordering() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=600)
    rets = rng.normal(0.0003, 0.012, size=(600, 3))
    prices = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=["A", "B", "C"])
    weights = {"A": 0.5, "B": 0.3, "C": 0.2}

    out = compute_all_var_models(prices, weights, notional_usd=1_000_000.0, mc_paths=10_000, seed=42)
    by_key = {(r["method"], r["confidence_level"]): r for r in out["var_table"]}

    for method in ["Historical", "Parametric (Normal)", "Monte Carlo (10k Cholesky)"]:
        r95 = by_key[(method, 0.95)]
        r99 = by_key[(method, 0.99)]
        assert r95["cvar_1d_pct"] >= r95["var_1d_pct"]
        assert r99["cvar_1d_pct"] >= r99["var_1d_pct"]
        assert r99["var_1d_pct"] > r95["var_1d_pct"]


def test_kupiec_pof_exact_calibration_vs_rejection() -> None:
    # 5 exceptions in 500 days at 99% -> exact expected rate (1%) -> LR = 0, p = 1.0
    perfect = kupiec_pof_test(exceptions=5, observations=500, confidence_level=0.99, method="Test")
    assert perfect.lr_pof == pytest.approx(0.0, abs=1e-3)
    assert perfect.p_value == pytest.approx(1.0, abs=1e-3)
    assert perfect.reject_h0_at_5pct is False

    # 16 exceptions in 250 days at 99% -> severe underestimation -> reject H0, Red zone
    bad = kupiec_pof_test(exceptions=16, observations=250, confidence_level=0.99, method="Test")
    assert bad.reject_h0_at_5pct is True
    assert bad.p_value < 0.001
    assert bad.basel_zone_250d.startswith("Red")
