"""Institutional corporate financial spreading & covenant redline evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Standard wholesale corporate banking covenant redlines (investment-grade / crossover norms)
COVENANT_THRESHOLDS = {
    "min_icr_ebitda": 3.0,        # EBITDA / Interest Expense < 3.0x -> warning
    "critical_icr_ebitda": 1.5,   # EBITDA / Interest Expense < 1.5x -> critical
    "max_net_leverage": 4.0,      # Net Debt / EBITDA > 4.0x -> warning
    "min_dscr": 1.20,             # CFADS / Debt Service < 1.20x -> lock-up / warning
    "critical_dscr": 1.00,        # CFADS / Debt Service < 1.00x -> cash shortfall
}


@dataclass
class CreditSpreadResult:
    """Single-scenario credit spreading output for one corporate issuer."""

    ticker: str
    scenario_name: str
    revenue_shock_pct: float
    rate_shock_bps: float

    # Core cash-flow bridge (USD millions)
    revenue: float
    ebitda: float
    ebit: float
    cash_taxes: float
    maintenance_capex: float
    delta_working_capital: float
    cfads: float

    # Debt & service burden (USD millions)
    total_debt: float
    cash_and_st_investments: float
    net_debt: float
    interest_expense: float
    scheduled_principal_due: float
    total_debt_service: float

    # Core credit ratios
    ebitda_margin_pct: float
    icr_ebitda: float
    icr_ebit: float
    gross_debt_to_ebitda: float | None
    net_debt_to_ebitda: float | None
    dscr: float
    current_ratio: float

    # Covenant breach diagnostics
    breach_icr: bool
    breach_leverage: bool
    breach_dscr: bool
    covenant_status: str  # "PASS", "WATCH", "BREACH"
    breach_flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_credit_spread(
    ticker: str,
    revenue: float,
    ebitda: float,
    da: float,
    interest_expense: float,
    cash_taxes: float,
    maintenance_capex: float,
    total_debt: float,
    cash_and_st_investments: float,
    scheduled_principal_due: float,
    current_assets: float,
    current_liabilities: float,
    delta_working_capital: float = 0.0,
    scenario_name: str = "Base Case",
    revenue_shock_pct: float = 0.0,
    rate_shock_bps: float = 0.0,
) -> CreditSpreadResult:
    """Compute EBITDA-to-CFADS bridge, core coverage/leverage ratios, and covenant flags."""
    ebit = ebitda - da
    net_debt = total_debt - cash_and_st_investments

    # CFADS = EBITDA - Cash Taxes - Maintenance CapEx - Working Capital Cash Absorption
    cfads = ebitda - cash_taxes - maintenance_capex - delta_working_capital
    total_debt_service = interest_expense + scheduled_principal_due

    ebitda_margin_pct = (ebitda / revenue * 100.0) if revenue > 0 else 0.0
    icr_ebitda = (ebitda / interest_expense) if interest_expense > 0 else float("inf")
    icr_ebit = (ebit / interest_expense) if interest_expense > 0 else float("inf")
    dscr = (cfads / total_debt_service) if total_debt_service > 0 else float("inf")
    current_ratio = (current_assets / current_liabilities) if current_liabilities > 0 else float("inf")

    # Leverage ratios become undefined (None / NM) when EBITDA <= 0
    if ebitda > 0:
        gross_lev: float | None = total_debt / ebitda
        net_lev: float | None = net_debt / ebitda
    else:
        gross_lev = None
        net_lev = None

    breach_flags: list[str] = []
    breach_icr = icr_ebitda < COVENANT_THRESHOLDS["min_icr_ebitda"]
    if breach_icr:
        breach_flags.append(f"ICR {icr_ebitda:.2f}x < {COVENANT_THRESHOLDS['min_icr_ebitda']:.1f}x")

    # Leverage breach if EBITDA <= 0 (with positive net debt) or Net Debt / EBITDA > 4.0x
    if net_debt > 0 and (net_lev is None or net_lev > COVENANT_THRESHOLDS["max_net_leverage"]):
        breach_leverage = True
        lev_label = "NM (EBITDA<=0)" if net_lev is None else f"{net_lev:.2f}x"
        breach_flags.append(f"Net Lev {lev_label} > {COVENANT_THRESHOLDS['max_net_leverage']:.1f}x")
    else:
        breach_leverage = False

    breach_dscr = dscr < COVENANT_THRESHOLDS["min_dscr"]
    if breach_dscr:
        breach_flags.append(f"DSCR {dscr:.2f}x < {COVENANT_THRESHOLDS['min_dscr']:.2f}x")

    # Overall status classification
    if dscr < COVENANT_THRESHOLDS["critical_dscr"] or icr_ebitda < COVENANT_THRESHOLDS["critical_icr_ebitda"] or len(breach_flags) >= 2:
        status = "BREACH"
    elif len(breach_flags) == 1:
        status = "WATCH"
    else:
        status = "PASS"

    return CreditSpreadResult(
        ticker=ticker,
        scenario_name=scenario_name,
        revenue_shock_pct=revenue_shock_pct,
        rate_shock_bps=rate_shock_bps,
        revenue=round(revenue, 2),
        ebitda=round(ebitda, 2),
        ebit=round(ebit, 2),
        cash_taxes=round(cash_taxes, 2),
        maintenance_capex=round(maintenance_capex, 2),
        delta_working_capital=round(delta_working_capital, 2),
        cfads=round(cfads, 2),
        total_debt=round(total_debt, 2),
        cash_and_st_investments=round(cash_and_st_investments, 2),
        net_debt=round(net_debt, 2),
        interest_expense=round(interest_expense, 2),
        scheduled_principal_due=round(scheduled_principal_due, 2),
        total_debt_service=round(total_debt_service, 2),
        ebitda_margin_pct=round(ebitda_margin_pct, 2),
        icr_ebitda=round(icr_ebitda, 2),
        icr_ebit=round(icr_ebit, 2),
        gross_debt_to_ebitda=round(gross_lev, 2) if gross_lev is not None else None,
        net_debt_to_ebitda=round(net_lev, 2) if net_lev is not None else None,
        dscr=round(dscr, 2),
        current_ratio=round(current_ratio, 2),
        breach_icr=breach_icr,
        breach_leverage=breach_leverage,
        breach_dscr=breach_dscr,
        covenant_status=status,
        breach_flags=breach_flags,
    )
