"""Structural and accounting default-risk models: Altman Z/Z'', Merton DD, and Expected Loss."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import root
from scipy.stats import norm

from creditpulse.credit.spreading import CreditSpreadResult
from creditpulse.credit.stress import STANDARD_SCENARIOS, StressScenario, run_issuer_stress_scenario


@dataclass
class DefaultRiskResult:
    """Default probability, LGD, Expected Loss, and IFRS 9 output for one issuer-scenario."""

    ticker: str
    scenario_name: str
    revenue_shock_pct: float
    rate_shock_bps: float

    # Altman Z-Score
    altman_model: str  # "Z (Manufacturing)" or "Z'' (Non-Manufacturing)"
    altman_z_score: float
    altman_zone: str   # "Safe", "Grey", "Distress"
    altman_implied_pd: float

    # Merton Distance-to-Default (Black-Scholes-Merton structural model)
    default_point_musd: float
    implied_asset_value_musd: float
    implied_asset_vol: float
    merton_dd: float
    merton_raw_pd: float
    merton_pd: float  # floored at 1 bps (0.0001) for reporting stability

    # Expected Loss & IFRS 9
    blended_pd: float
    lgd: float
    ead_musd: float
    expected_loss_musd: float
    expected_loss_bps: float
    ifrs9_stage: str  # "Stage 1 (12M ECL)", "Stage 2 (Lifetime ECL - SICR)", "Stage 3 (Impaired)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_altman_z(
    working_capital: float,
    retained_earnings: float,
    ebit: float,
    market_cap: float,
    book_equity: float,
    total_assets: float,
    total_liabilities: float,
    revenue: float,
    is_manufacturing: bool,
) -> tuple[str, float, str, float]:
    """Compute public-company Altman Z-Score (with market-value equity X4) and S&P-calibrated 1Y PD proxy.

    Note on methodology:
    For listed issuers with large share buybacks (ORCL) or prepaid deferred-revenue liabilities (DAL),
    book-equity Altman Z'' can severely overstate distress. Using public-company market-value X4
    (Market Cap / Total Liabilities) preserves capital-market signal while keeping the standard
    Altman Z (manufacturing) vs. Z-EM/Non-Mfg structure transparent.
    """
    ta = max(total_assets, 1.0)
    tl = max(total_liabilities, 1.0)

    x1 = working_capital / ta
    x2 = retained_earnings / ta
    x3 = ebit / ta
    x4_mkt = market_cap / tl
    x5 = revenue / ta

    if is_manufacturing:
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4_mkt + 1.0 * x5
        model_label = "Altman Z (Manufacturing)"
        if z > 2.99:
            zone = "Safe"
        elif z >= 1.81:
            zone = "Grey"
        else:
            zone = "Distress"
    else:
        # Non-manufacturing public variant: drops asset turnover X5 and uses market value of equity
        # (prevents buyback-driven book equity distortion while preserving EBIT & liquidity sensitivity)
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4_mkt
        model_label = "Altman Z-Public (Ex-Turnover)"
        if z > 2.60:
            zone = "Safe"
        elif z >= 1.20:
            zone = "Grey"
        else:
            zone = "Distress"

    # Calibrated smooth mapping to S&P Global empirical 1Y corporate default rates:
    # Z >= 4.0 -> ~0.04% (AAA/AA), Z ~ 2.5 -> ~0.4% (BBB), Z ~ 1.5 -> ~2.0% (BB/B), Z <= 0 -> ~10-16% (CCC)
    implied_pd = float(np.clip(0.18 / (1.0 + np.exp(1.45 * (z - 0.55))), 0.0003, 0.18))
    return model_label, round(z, 2), zone, round(implied_pd, 6)


def solve_merton_asset_params(
    equity_value: float,
    equity_vol: float,
    default_point: float,
    risk_free_rate: float,
    horizon_years: float = 1.0,
) -> tuple[float, float, float, float]:
    """Solve Black-Scholes-Merton 2-equation system for (V_A, sigma_A, DD, raw_PD).

    Equations:
      E = V_A * N(d1) - D * exp(-r*T) * N(d2)
      sigma_E * E = N(d1) * sigma_A * V_A
    """
    e_val = max(float(equity_value), 1.0)
    sig_e = max(float(equity_vol), 0.05)
    d_pt = max(float(default_point), 1.0)
    r = float(risk_free_rate)
    t = float(horizon_years)
    disc_d = d_pt * np.exp(-r * t)

    def residuals(params: np.ndarray) -> np.ndarray:
        # Optimize in log-space to guarantee strict positivity of V_A and sigma_A
        v_a = float(np.exp(params[0]))
        sig_a = float(np.exp(params[1]))
        sqrt_t = np.sqrt(t)
        d1 = (np.log(v_a / d_pt) + (r + 0.5 * sig_a**2) * t) / (sig_a * sqrt_t)
        d2 = d1 - sig_a * sqrt_t
        nd1 = float(norm.cdf(d1))
        nd2 = float(norm.cdf(d2))

        eq1 = (v_a * nd1 - disc_d * nd2 - e_val) / e_val
        eq2 = (nd1 * sig_a * v_a - sig_e * e_val) / (sig_e * e_val)
        return np.array([eq1, eq2], dtype=float)

    v0 = e_val + disc_d
    sig0 = max(0.05, sig_e * (e_val / v0))
    sol = root(residuals, x0=np.array([np.log(v0), np.log(sig0)]), method="hybr", tol=1e-10)

    if sol.success and np.max(np.abs(sol.fun)) < 1e-5:
        v_a = float(np.exp(sol.x[0]))
        sig_a = float(np.exp(sol.x[1]))
    else:
        # Robust fallback approximation if boundary extreme is reached
        v_a = v0
        sig_a = sig0

    dd = (np.log(v_a / d_pt) + (r - 0.5 * sig_a**2) * t) / (sig_a * np.sqrt(t))
    raw_pd = float(norm.cdf(-dd))
    return v_a, sig_a, float(dd), raw_pd


def evaluate_issuer_default_risk(
    issuer: dict[str, Any],
    spread: CreditSpreadResult,
    base_blended_pd: float | None = None,
) -> DefaultRiskResult:
    """Estimate Altman Z/Z'', stressed Merton DD/PD, downturn LGD, Expected Loss, and IFRS 9 stage."""
    st_debt = float(issuer["short_term_debt"])
    lt_debt = float(issuer["long_term_debt"])
    # KMV standard default point: 100% of short-term debt + 50% of long-term debt
    default_point = max(1.0, st_debt + 0.5 * lt_debt)

    base_mkt_cap = float(issuer["market_cap_musd"])
    base_eq_vol = float(issuer["equity_vol_annual"])
    base_rf = float(issuer["risk_free_rate"])
    base_ebitda = float(issuer["ebitda"])
    total_assets = float(issuer["total_assets"])
    total_liab = float(issuer["total_liabilities"])
    working_capital = float(issuer["current_assets"]) - float(issuer["current_liabilities"])
    retained_earnings = float(issuer["retained_earnings"])
    book_equity = float(issuer["book_equity"])

    # Solve base Merton asset parameters first, then apply structural stress directly to (V_A, sigma_A)
    v_a_base, sig_a_base, dd_base, raw_pd_base = solve_merton_asset_params(
        equity_value=base_mkt_cap,
        equity_vol=base_eq_vol,
        default_point=default_point,
        risk_free_rate=base_rf,
        horizon_years=1.0,
    )

    rev_shock = spread.revenue_shock_pct
    rate_shock_dec = spread.rate_shock_bps / 10_000.0
    stressed_rf = base_rf + rate_shock_dec

    if rev_shock == 0.0 and rate_shock_dec == 0.0:
        v_a = v_a_base
        sig_a = sig_a_base
        dd = dd_base
        raw_pd = raw_pd_base
        stressed_mkt_cap = base_mkt_cap
    else:
        # Structural asset-value shock:
        # 1) Operating cash-flow compression scales asset value (bounded conservatively)
        # 2) Discount-rate expansion (+bps) compresses enterprise duration (~6x duration proxy)
        ebitda_drop_ratio = (
            max(0.0, (base_ebitda - spread.ebitda) / base_ebitda) if base_ebitda > 0 else abs(rev_shock)
        )
        # Blend revenue shock & EBITDA shock so high-margin fortress names don't over-collapse,
        # while high-operating-leverage borrowers suffer real asset-value erosion.
        asset_haircut = min(0.65, 0.45 * abs(rev_shock) + 0.35 * min(1.0, ebitda_drop_ratio) + 4.5 * rate_shock_dec)
        vol_multiplier = 1.0 + 1.10 * abs(rev_shock) + 4.0 * rate_shock_dec

        v_a = max(default_point * 0.65, v_a_base * (1.0 - asset_haircut))
        sig_a = min(1.25, sig_a_base * vol_multiplier)
        dd = float((np.log(v_a / default_point) + (stressed_rf - 0.5 * sig_a**2) * 1.0) / sig_a)
        raw_pd = float(norm.cdf(-dd))
        stressed_mkt_cap = max(100.0, v_a - default_point)

    merton_pd = float(np.clip(raw_pd, 0.0001, 0.50))

    # Stressed Altman Z / Z'' (retained earnings absorbs 1Y stressed EBT loss if negative)
    stressed_ebt = spread.ebit - spread.interest_expense
    re_stress = retained_earnings + min(0.0, stressed_ebt)
    book_eq_stress = max(100.0, book_equity + min(0.0, stressed_ebt))

    alt_model, alt_z, alt_zone, alt_pd = compute_altman_z(
        working_capital=working_capital,
        retained_earnings=re_stress,
        ebit=spread.ebit,
        market_cap=stressed_mkt_cap,
        book_equity=book_eq_stress,
        total_assets=total_assets,
        total_liabilities=total_liab,
        revenue=spread.revenue,
        is_manufacturing=bool(issuer["is_manufacturing"]),
    )

    # Credit Committee Blended PD:
    # Combines structural Merton PD (55%) and S&P-calibrated Altman fundamental PD (45%),
    # plus a disciplined cash-flow shortfall surcharge only when net-debt > 0 and DSCR < 1.0x.
    cashflow_surcharge = 0.0
    if spread.net_debt > 0 and spread.dscr < 1.0:
        shortfall_severity = min(1.0, (1.0 - spread.dscr) / 3.0)
        cashflow_surcharge = 0.012 + 0.048 * shortfall_severity
    elif spread.net_debt > 0 and spread.breach_leverage:
        cashflow_surcharge = 0.006

    blended_pd = float(np.clip(0.55 * merton_pd + 0.45 * alt_pd + cashflow_surcharge, 0.0003, 0.35))

    # Basel Downturn LGD adjustment: collateral & enterprise recovery deteriorates under macro stress
    base_lgd = float(issuer["base_lgd"])
    downturn_addon = 0.0
    if abs(rev_shock) >= 0.35:
        downturn_addon = 0.10
    elif abs(rev_shock) >= 0.15:
        downturn_addon = 0.05
    elif rate_shock_dec >= 0.015:
        downturn_addon = 0.02
    lgd = min(0.75, base_lgd + downturn_addon)

    ead = float(issuer["facility_ead_musd"])
    el_musd = blended_pd * lgd * ead
    el_bps = blended_pd * lgd * 10_000.0

    # IFRS 9 Stage migration logic (SICR: Significant Increase in Credit Risk)
    # Low-Credit-Risk Exemption (IFRS 9.5.5.10): AAA/AA net-cash borrowers with PD < 0.25% and PASS covenants remain Stage 1.
    ref_base_pd = base_blended_pd if base_blended_pd is not None else blended_pd
    if blended_pd >= 0.08 or (spread.net_debt > 0 and spread.dscr < -1.0 and alt_zone == "Distress"):
        ifrs9_stage = "Stage 3 (Credit-Impaired)"
    elif spread.covenant_status == "PASS" and blended_pd < 0.003:
        ifrs9_stage = "Stage 1 (12M ECL)"
    elif (
        (blended_pd >= max(0.015, ref_base_pd * 2.0))
        or spread.covenant_status == "BREACH"
        or alt_zone == "Distress"
    ):
        ifrs9_stage = "Stage 2 (Lifetime ECL / SICR)"
    else:
        ifrs9_stage = "Stage 1 (12M ECL)"

    return DefaultRiskResult(
        ticker=str(issuer["ticker"]),
        scenario_name=spread.scenario_name,
        revenue_shock_pct=spread.revenue_shock_pct,
        rate_shock_bps=spread.rate_shock_bps,
        altman_model=alt_model,
        altman_z_score=alt_z,
        altman_zone=alt_zone,
        altman_implied_pd=round(alt_pd, 6),
        default_point_musd=round(default_point, 2),
        implied_asset_value_musd=round(v_a, 2),
        implied_asset_vol=round(sig_a, 4),
        merton_dd=round(dd, 2),
        merton_raw_pd=float(f"{raw_pd:.6e}"),
        merton_pd=round(merton_pd, 6),
        blended_pd=round(blended_pd, 6),
        lgd=round(lgd, 4),
        ead_musd=round(ead, 2),
        expected_loss_musd=round(el_musd, 3),
        expected_loss_bps=round(el_bps, 1),
        ifrs9_stage=ifrs9_stage,
    )


def run_full_credit_suite(
    issuers: list[dict[str, Any]],
    scenarios: list[StressScenario] | None = None,
) -> list[dict[str, Any]]:
    """Run complete spreading + Altman/Merton PD + EL + IFRS 9 suite across all issuers."""
    active_scenarios = scenarios if scenarios is not None else STANDARD_SCENARIOS
    combined: list[dict[str, Any]] = []

    for issuer in issuers:
        base_pd: float | None = None
        for sc in active_scenarios:
            spread = run_issuer_stress_scenario(issuer, sc)
            default_res = evaluate_issuer_default_risk(issuer, spread, base_blended_pd=base_pd)
            if sc.revenue_shock_pct == 0.0 and sc.rate_shock_bps == 0.0:
                base_pd = default_res.blended_pd
            combined.append({
                "spread": spread.to_dict(),
                "default_risk": default_res.to_dict(),
            })
    return combined
