"""Unit tests for CreditPulse corporate credit spreading and stress testing."""

import pytest

from creditpulse.credit.spreading import compute_credit_spread
from creditpulse.credit.stress import StressScenario, run_issuer_stress_scenario


def _sample_issuer() -> dict:
    return {
        "ticker": "TEST",
        "revenue": 1000.0,
        "ebitda": 200.0,
        "da": 50.0,
        "interest_expense": 40.0,
        "cash_taxes": 22.0,
        "maintenance_capex": 48.0,
        "total_debt": 600.0,
        "cash_and_st_investments": 100.0,
        "scheduled_principal_due": 60.0,
        "current_assets": 250.0,
        "current_liabilities": 200.0,
        "floating_debt_ratio": 0.25,
        "near_term_refi_ratio": 0.25,
        "operating_leverage_fixed_cost_share": 0.50,
    }


def test_base_case_spreading_exact_bridge() -> None:
    res = compute_credit_spread(
        ticker="TEST",
        revenue=1000.0,
        ebitda=200.0,
        da=50.0,
        interest_expense=40.0,
        cash_taxes=22.0,
        maintenance_capex=48.0,
        total_debt=600.0,
        cash_and_st_investments=100.0,
        scheduled_principal_due=60.0,
        current_assets=250.0,
        current_liabilities=200.0,
    )
    # CFADS = 200 - 22 - 48 = 130; Debt Service = 40 + 60 = 100
    assert res.cfads == pytest.approx(130.0)
    assert res.total_debt_service == pytest.approx(100.0)
    assert res.dscr == pytest.approx(1.30)
    assert res.icr_ebitda == pytest.approx(5.00)
    assert res.net_debt_to_ebitda == pytest.approx(2.50)
    assert res.covenant_status == "PASS"


def test_operating_leverage_amplifies_revenue_shock() -> None:
    issuer = _sample_issuer()
    # Base cash OpEx = 800 (400 fixed + 400 variable)
    # Under -20% rev: Rev = 800, OpEx = 400 + 320 = 720 -> EBITDA = 80 (-60% drop!)
    sc = StressScenario("Moderate", revenue_shock_pct=-0.20, rate_shock_bps=200.0)
    res = run_issuer_stress_scenario(issuer, sc)
    assert res.revenue == pytest.approx(800.0)
    assert res.ebitda == pytest.approx(80.0)
    # Rate shock: 600 * (0.25 + 0.25) * 0.02 = +6 -> Interest = 46
    assert res.interest_expense == pytest.approx(46.0)
    # EBT = (80 - 50) - 46 = -16 < 0 -> Cash taxes floored at 0
    assert res.cash_taxes == pytest.approx(0.0)
    # CFADS = 80 - 0 - 48 = 32; Debt Service = 46 + 60 = 106 -> DSCR = 0.30x -> BREACH
    assert res.cfads == pytest.approx(32.0)
    assert res.dscr == pytest.approx(32.0 / 106.0, abs=0.01)
    assert res.covenant_status == "BREACH"
    assert res.breach_dscr is True
    assert res.breach_icr is True
    assert res.breach_leverage is True


def test_negative_ebitda_handles_leverage_safely() -> None:
    issuer = _sample_issuer()
    sc = StressScenario("Severe", revenue_shock_pct=-0.40, rate_shock_bps=200.0)
    res = run_issuer_stress_scenario(issuer, sc)
    # Rev = 600, OpEx = 400 + 240 = 640 -> EBITDA = -40
    assert res.ebitda == pytest.approx(-40.0)
    assert res.net_debt_to_ebitda is None
    assert res.breach_leverage is True
    assert res.covenant_status == "BREACH"
