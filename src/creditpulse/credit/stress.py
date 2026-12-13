"""Corporate credit downside stress-testing engine (revenue & interest-rate shocks)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from creditpulse.credit.spreading import CreditSpreadResult, compute_credit_spread


@dataclass(frozen=True)
class StressScenario:
    """Definition of a macro/operating stress scenario."""

    name: str
    revenue_shock_pct: float  # e.g., -0.20 for -20% revenue shock
    rate_shock_bps: float     # e.g., 200.0 for +200 bps interest-rate shock
    working_capital_shock_pct_rev: float = 0.0  # optional stress cash drain from DSO extension


STANDARD_SCENARIOS: list[StressScenario] = [
    StressScenario("Base Case", revenue_shock_pct=0.0, rate_shock_bps=0.0),
    StressScenario("Rate Shock (+200 bps)", revenue_shock_pct=0.0, rate_shock_bps=200.0),
    StressScenario("Moderate Stress (-20% Rev, +200 bps)", revenue_shock_pct=-0.20, rate_shock_bps=200.0),
    StressScenario("Severe Stress (-40% Rev, +200 bps)", revenue_shock_pct=-0.40, rate_shock_bps=200.0),
]


def run_issuer_stress_scenario(
    issuer: dict[str, Any],
    scenario: StressScenario,
    full_repricing: bool = False,
) -> CreditSpreadResult:
    """Apply operating-leverage revenue shock and rate-repricing shock to one issuer.

    Methodology:
    1. Operating Leverage:
       Base cash operating costs = Revenue_0 - EBITDA_0.
       Fixed cost portion (alpha) stays rigid; variable cost portion (1 - alpha) scales with revenue.
    2. Rate Shock Transmission:
       By default, rate shock (+bps) reprices (floating_debt_ratio + near_term_refi_ratio) of Total Debt.
       If full_repricing=True, 100% of Total Debt is repriced (long-run refinancing sensitivity).
    3. Dynamic Cash Taxes:
       Effective tax rate inferred from base EBT (clamped to [15%, 28%]).
       Under stress, Cash Taxes = max(0, Stressed EBT * effective_tax_rate).
    """
    rev_0 = float(issuer["revenue"])
    ebitda_0 = float(issuer["ebitda"])
    da_0 = float(issuer["da"])
    int_0 = float(issuer["interest_expense"])
    tax_0 = float(issuer["cash_taxes"])
    maint_capex_0 = float(issuer["maintenance_capex"])
    total_debt = float(issuer["total_debt"])
    cash_0 = float(issuer["cash_and_st_investments"])
    sched_prin = float(issuer["scheduled_principal_due"])
    curr_assets = float(issuer["current_assets"])
    curr_liab = float(issuer["current_liabilities"])

    alpha = float(issuer["operating_leverage_fixed_cost_share"])
    repricing_share = (
        1.0
        if full_repricing
        else min(1.0, float(issuer["floating_debt_ratio"]) + float(issuer["near_term_refi_ratio"]))
    )

    # 1. Revenue & Operating Leverage -> Stressed EBITDA
    rev_stress = rev_0 * (1.0 + scenario.revenue_shock_pct)
    base_cash_opex = rev_0 - ebitda_0
    fixed_opex = alpha * base_cash_opex
    variable_opex_stress = (1.0 - alpha) * base_cash_opex * (1.0 + scenario.revenue_shock_pct)
    ebitda_stress = rev_stress - (fixed_opex + variable_opex_stress)

    # 2. Interest Rate Shock (+bps on exposed debt slice)
    delta_rate = scenario.rate_shock_bps / 10_000.0
    interest_stress = int_0 + (total_debt * repricing_share * delta_rate)

    # 3. Dynamic Cash Taxes (continuous at Base Case, floored at 0 on losses)
    #    - If base EBT > 0: adjust base cash taxes continuously by (delta_EBT * eff_tax_rate),
    #      reflecting true interest tax shields & lower profit taxes, floored at 0.
    #    - If base EBT <= 0 (e.g., consolidated loss with foreign-entity cash taxes like INTC):
    #      avoid phantom tax windfalls from rate hikes; scale baseline cash taxes conservatively
    #      with revenue contraction (1 + revenue_shock_pct).
    ebit_0 = ebitda_0 - da_0
    ebt_0 = ebit_0 - int_0
    ebit_stress = ebitda_stress - da_0
    ebt_stress = ebit_stress - interest_stress

    if scenario.revenue_shock_pct == 0.0 and scenario.rate_shock_bps == 0.0:
        cash_taxes_stress = tax_0
    elif ebt_0 > 0.0 and tax_0 > 0.0:
        eff_tax_rate = min(0.28, max(0.15, tax_0 / ebt_0))
        delta_ebt = ebt_stress - ebt_0
        cash_taxes_stress = max(0.0, tax_0 + delta_ebt * eff_tax_rate)
    else:
        cash_taxes_stress = max(0.0, tax_0 * max(0.0, 1.0 + scenario.revenue_shock_pct))

    # 4. Working capital drain (0 in standard scenarios; configurable for stress extensions)
    delta_wc = rev_0 * scenario.working_capital_shock_pct_rev

    return compute_credit_spread(
        ticker=str(issuer["ticker"]),
        revenue=rev_stress,
        ebitda=ebitda_stress,
        da=da_0,
        interest_expense=interest_stress,
        cash_taxes=cash_taxes_stress,
        maintenance_capex=maint_capex_0,
        total_debt=total_debt,
        cash_and_st_investments=cash_0,
        scheduled_principal_due=sched_prin,
        current_assets=curr_assets,
        current_liabilities=curr_liab,
        delta_working_capital=delta_wc,
        scenario_name=scenario.name,
        revenue_shock_pct=scenario.revenue_shock_pct,
        rate_shock_bps=scenario.rate_shock_bps,
    )


def run_stress_matrix(
    issuers: list[dict[str, Any]],
    scenarios: list[StressScenario] | None = None,
    full_repricing: bool = False,
) -> list[CreditSpreadResult]:
    """Run all stress scenarios across the entire issuer universe."""
    active_scenarios = scenarios if scenarios is not None else STANDARD_SCENARIOS
    results: list[CreditSpreadResult] = []
    for issuer in issuers:
        for sc in active_scenarios:
            results.append(run_issuer_stress_scenario(issuer, sc, full_repricing=full_repricing))
    return results
