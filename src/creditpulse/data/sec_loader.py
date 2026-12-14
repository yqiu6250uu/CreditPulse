"""SEC EDGAR & Yahoo Finance data loader with full filing provenance."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
import yfinance as yf

SEC_HEADERS = {
    "User-Agent": "CreditPulse Quantitative Risk Research (yqiu6250@gmail.com)",
    "Accept-Encoding": "gzip, deflate",
}

ISSUER_UNIVERSE: dict[str, dict[str, Any]] = {
    "INTC": {
        "name": "Intel Corporation",
        "cik": "0000050863",
        "sector": "Semiconductors (Capital-Intensive Foundry)",
        "credit_tier": "Stressed / Downgrade-Watch IG",
        "is_manufacturing": True,
        "floating_debt_ratio": 0.25,
        "near_term_refi_ratio": 0.20,
        "maintenance_capex_pct_rev": 0.12,
        "operating_leverage_fixed_cost_share": 0.55,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.45,
        "facility_ead_musd": 500.0,
    },
    "ORCL": {
        "name": "Oracle Corporation",
        "cik": "0001341439",
        "sector": "Enterprise Cloud & AI Infrastructure",
        "credit_tier": "Leveraged Investment Grade",
        "is_manufacturing": False,
        "floating_debt_ratio": 0.15,
        "near_term_refi_ratio": 0.22,
        "maintenance_capex_pct_rev": 0.08,
        "operating_leverage_fixed_cost_share": 0.50,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.45,
        "facility_ead_musd": 500.0,
    },
    "DAL": {
        "name": "Delta Air Lines, Inc.",
        "cik": "0000027904",
        "sector": "Aviation & Transport Infrastructure",
        "credit_tier": "Cyclical Sub-IG / Crossover",
        "is_manufacturing": False,
        "floating_debt_ratio": 0.30,
        "near_term_refi_ratio": 0.25,
        "maintenance_capex_pct_rev": 0.06,
        "operating_leverage_fixed_cost_share": 0.48,
        "seniority": "Senior Secured (Aircraft / Slots)",
        "base_lgd": 0.35,
        "facility_ead_musd": 500.0,
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "cik": "0000789019",
        "sector": "Hyperscale Cloud & Software",
        "credit_tier": "Fortress AAA Benchmark",
        "is_manufacturing": False,
        "floating_debt_ratio": 0.10,
        "near_term_refi_ratio": 0.12,
        "maintenance_capex_pct_rev": 0.05,
        "operating_leverage_fixed_cost_share": 0.45,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.40,
        "facility_ead_musd": 500.0,
    },
    "BA": {
        "name": "The Boeing Company",
        "cik": "0000012927",
        "sector": "Aerospace & Defense Manufacturing",
        "credit_tier": "Distressed / Fallen-Angel Watch",
        "is_manufacturing": True,
        "floating_debt_ratio": 0.15,
        "near_term_refi_ratio": 0.18,
        "maintenance_capex_pct_rev": 0.03,
        "operating_leverage_fixed_cost_share": 0.52,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.45,
        "facility_ead_musd": 500.0,
    },
    "T": {
        "name": "AT&T Inc.",
        "cik": "0000732712",
        "sector": "Telecom & Connectivity Infrastructure",
        "credit_tier": "High-Debt Utility-Like IG",
        "is_manufacturing": False,
        "floating_debt_ratio": 0.12,
        "near_term_refi_ratio": 0.15,
        "maintenance_capex_pct_rev": 0.12,
        "operating_leverage_fixed_cost_share": 0.55,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.42,
        "facility_ead_musd": 500.0,
    },
    "XOM": {
        "name": "Exxon Mobil Corporation",
        "cik": "0000034088",
        "sector": "Integrated Energy & Commodities",
        "credit_tier": "Low-Leverage Cyclical AA",
        "is_manufacturing": True,
        "floating_debt_ratio": 0.20,
        "near_term_refi_ratio": 0.15,
        "maintenance_capex_pct_rev": 0.06,
        "operating_leverage_fixed_cost_share": 0.40,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.38,
        "facility_ead_musd": 500.0,
    },
    "WMT": {
        "name": "Walmart Inc.",
        "cik": "0000104169",
        "sector": "Consumer Staples & Retail",
        "credit_tier": "Defensive Thin-Margin AA",
        "is_manufacturing": False,
        "floating_debt_ratio": 0.15,
        "near_term_refi_ratio": 0.15,
        "maintenance_capex_pct_rev": 0.025,
        "operating_leverage_fixed_cost_share": 0.12,
        "seniority": "Senior Unsecured",
        "base_lgd": 0.40,
        "facility_ead_musd": 500.0,
    },
}


@dataclass
class IssuerFinancialSnapshot:
    """Audited annual financial snapshot (all monetary values in USD millions)."""

    ticker: str
    name: str
    cik: str
    sector: str
    credit_tier: str
    is_manufacturing: bool
    fiscal_year: int
    fiscal_period_end: str
    filing_date: str
    accession_number: str
    sec_filing_url: str

    # Income statement & cash flow (USD millions)
    revenue: float
    ebit: float
    da: float
    ebitda: float
    interest_expense: float
    cash_taxes: float
    operating_cash_flow: float
    total_capex: float
    maintenance_capex: float

    # Balance sheet (USD millions)
    cash_and_st_investments: float
    short_term_debt: float
    long_term_debt: float
    total_debt: float
    current_assets: float
    current_liabilities: float
    total_assets: float
    total_liabilities: float
    retained_earnings: float
    book_equity: float

    # Credit & structural parameters
    scheduled_principal_due: float
    floating_debt_ratio: float
    near_term_refi_ratio: float
    operating_leverage_fixed_cost_share: float
    seniority: str
    base_lgd: float
    facility_ead_musd: float

    # Market inputs for Merton DD & Altman Z
    market_cap_musd: float
    equity_vol_annual: float
    risk_free_rate: float
    market_data_as_of: str

    # Tag audit trail
    xbrl_tags_used: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fetch_companyfacts(cik: str, cache_dir: Path) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"CIK{cik}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.35)  # Respect SEC fair-access rate limit
            return data
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch SEC companyfacts for CIK {cik}: {last_err}")


def _extract_latest_10k_fact(
    us_gaap: dict[str, Any],
    candidate_tags: list[str],
    target_end: str | None = None,
    duration_fact: bool = True,
) -> tuple[float | None, dict[str, Any] | None, str | None]:
    """Return latest audited 10-K value in USD millions along with provenance."""
    best_item: dict[str, Any] | None = None
    best_tag: str | None = None
    best_key: tuple[str, int, str] | None = None

    for priority_idx, tag in enumerate(candidate_tags):
        concept = us_gaap.get(tag)
        if not concept:
            continue
        usd_entries = concept.get("units", {}).get("USD", [])
        candidates = []
        for item in usd_entries:
            if item.get("form") != "10-K":
                continue
            if item.get("fp") != "FY":
                continue
            if target_end and item.get("end") != target_end:
                continue
            if duration_fact:
                start = item.get("start")
                end = item.get("end")
                if not start or not end:
                    continue
                days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days
                if days < 330 or days > 380:
                    continue
            candidates.append(item)

        if candidates:
            candidates.sort(key=lambda x: (x.get("end", ""), x.get("filed", "")), reverse=True)
            chosen = candidates[0]
            # Prefer latest fiscal end date across all candidate tags; break ties by tag priority
            rank_key = (chosen.get("end", ""), -priority_idx, chosen.get("filed", ""))
            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_item = chosen
                best_tag = f"us-gaap:{tag}"

    if best_item is None:
        return None, None, None
    return float(best_item["val"]) / 1e6, best_item, best_tag


def _fetch_market_inputs(ticker: str) -> tuple[float, float, str]:
    """Fetch current market cap (USD millions) and 252-day realized equity volatility."""
    t = yf.Ticker(ticker)
    hist = t.history(period="2y", auto_adjust=True)
    if hist.empty or len(hist) < 60:
        raise RuntimeError(f"Insufficient price history for {ticker}")

    log_returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    window = log_returns.iloc[-252:] if len(log_returns) >= 252 else log_returns
    equity_vol = float(window.std(ddof=1) * np.sqrt(252))

    info = t.fast_info
    market_cap = float(info["marketCap"]) / 1e6
    as_of = hist.index[-1].strftime("%Y-%m-%d")
    return market_cap, equity_vol, as_of


def _fetch_risk_free_rate() -> float:
    """Fetch 10-Year US Treasury yield (^TNX) as decimal; fallback to 0.0425."""
    try:
        tnx = yf.Ticker("^TNX").history(period="1mo")
        if not tnx.empty:
            return float(tnx["Close"].iloc[-1]) / 100.0
    except Exception:
        pass
    return 0.0425


def build_issuer_universe(
    raw_cache_dir: Path,
    output_path: Path,
) -> list[IssuerFinancialSnapshot]:
    """Fetch audited SEC 10-K financials + market data for the 4-issuer credit universe."""
    rf_rate = _fetch_risk_free_rate()
    snapshots: list[IssuerFinancialSnapshot] = []

    for ticker, meta in ISSUER_UNIVERSE.items():
        facts = _fetch_companyfacts(meta["cik"], raw_cache_dir)
        us_gaap = facts["facts"]["us-gaap"]
        tags_used: dict[str, str] = {}

        # Anchor on Revenue to lock the exact latest 10-K fiscal end date
        rev, rev_item, rev_tag = _extract_latest_10k_fact(
            us_gaap,
            [
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
                "SalesRevenueNet",
            ],
            duration_fact=True,
        )
        if rev is None or rev_item is None or rev_tag is None:
            raise RuntimeError(f"Could not extract 10-K revenue for {ticker}")
        target_end = rev_item["end"]
        tags_used["revenue"] = rev_tag

        def pull(
            field: str,
            tags: list[str],
            duration: bool = True,
            default: float = 0.0,
        ) -> float:
            val, _, used_tag = _extract_latest_10k_fact(
                us_gaap, tags, target_end=target_end, duration_fact=duration
            )
            if val is not None and used_tag is not None:
                tags_used[field] = used_tag
                return val
            tags_used[field] = "fallback_zero"
            return default

        interest_exp = abs(
            pull(
                "interest_expense",
                [
                    "InterestExpense",
                    "InterestExpenseNonoperating",
                    "InterestExpenseDebt",
                    "InterestAndDebtExpense",
                    "InterestPaidNet",
                ],
            )
        )
        ebit_val = pull("ebit", ["OperatingIncomeLoss"])
        if tags_used.get("ebit") == "fallback_zero":
            pretax = pull(
                "pretax_income",
                [
                    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                ],
            )
            ebit = pretax + interest_exp
            tags_used["ebit"] = "derived:PreTaxIncome+InterestExpense"
        else:
            ebit = ebit_val

        da = pull(
            "da",
            [
                "DepreciationDepletionAndAmortization",
                "DepreciationAndAmortization",
                "DepreciationAmortizationAndAccretionNet",
                "Depreciation",
            ],
        )
        ebitda = ebit + da
        cash_taxes = abs(
            pull(
                "cash_taxes",
                ["IncomeTaxesPaidNet", "IncomeTaxesPaid", "IncomeTaxExpenseBenefit"],
            )
        )
        ocf = pull("operating_cash_flow", ["NetCashProvidedByUsedInOperatingActivities"])
        total_capex = abs(
            pull(
                "total_capex",
                [
                    "PaymentsToAcquirePropertyPlantAndEquipment",
                    "PaymentsToAcquireProductiveAssets",
                    "PaymentsForFlightEquipment",
                    "PaymentsToAcquireFlightEquipment",
                ],
            )
        )

        cash_only = pull(
            "cash",
            [
                "CashAndCashEquivalentsAtCarryingValue",
                "CashCashEquivalentsAndShortTermInvestments",
            ],
            duration=False,
        )
        st_inv = pull(
            "short_term_investments",
            [
                "ShortTermInvestments",
                "MarketableSecuritiesCurrent",
                "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
            ],
            duration=False,
            default=0.0,
        )
        # Avoid double-counting if combined tag was used
        cash_and_st = (
            cash_only
            if tags_used.get("cash") == "us-gaap:CashCashEquivalentsAndShortTermInvestments"
            else cash_only + st_inv
        )

        st_debt = pull(
            "short_term_debt",
            [
                "DebtCurrent",
                "LongTermDebtCurrent",
                "LongTermDebtAndCapitalLeaseObligationsCurrent",
                "ShortTermBorrowings",
            ],
            duration=False,
            default=0.0,
        )
        lt_debt_noncurrent = pull(
            "long_term_debt",
            [
                "LongTermDebtNoncurrent",
                "LongTermDebtAndCapitalLeaseObligations",
            ],
            duration=False,
            default=0.0,
        )
        combined_debt = pull(
            "total_debt_reported",
            [
                "DebtLongtermAndShorttermCombinedAmount",
                "LongTermDebt",
                "DebtInstrumentCarryingAmount",
            ],
            duration=False,
            default=0.0,
        )
        if lt_debt_noncurrent > 0.0:
            lt_debt = lt_debt_noncurrent
            total_debt = st_debt + lt_debt
        elif combined_debt > 0.0:
            total_debt = combined_debt
            lt_debt = max(0.0, combined_debt - st_debt)
            tags_used["long_term_debt"] = "derived:CombinedDebt-ShortTermDebt"
        else:
            lt_debt = 0.0
            total_debt = st_debt

        current_assets = pull("current_assets", ["AssetsCurrent"], duration=False)
        current_liabilities = pull("current_liabilities", ["LiabilitiesCurrent"], duration=False)
        total_assets = pull("total_assets", ["Assets"], duration=False)
        total_liabilities = pull("total_liabilities", ["Liabilities"], duration=False)
        retained_earnings = pull(
            "retained_earnings", ["RetainedEarningsAccumulatedDeficit"], duration=False
        )
        book_equity = pull("book_equity", ["StockholdersEquity"], duration=False)
        if total_liabilities == 0.0 and total_assets > 0.0:
            total_liabilities = total_assets - book_equity
            tags_used["total_liabilities"] = "derived:Assets-StockholdersEquity"

        # Maintenance capex: capped at actual total capex, floored conservatively by sector ratio
        maint_capex = min(total_capex, rev * meta["maintenance_capex_pct_rev"])
        if maint_capex <= 0:
            maint_capex = rev * meta["maintenance_capex_pct_rev"]

        # Scheduled annual principal amortization: exact 10-K next-12M maturity schedule, else ST debt
        next_12m_principal = pull(
            "scheduled_principal_due",
            ["LongTermDebtMaturitiesRepaymentsOfPrincipalInNextTwelveMonths"],
            duration=False,
            default=0.0,
        )
        if next_12m_principal > 0.0:
            scheduled_principal = next_12m_principal
        elif st_debt > 0.0:
            scheduled_principal = st_debt
        else:
            scheduled_principal = 0.10 * lt_debt

        market_cap, eq_vol, mkt_as_of = _fetch_market_inputs(ticker)

        accn = rev_item["accn"]
        cik_int = str(int(meta["cik"]))
        accn_clean = accn.replace("-", "")
        sec_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_clean}/{accn}-index.htm"

        snap = IssuerFinancialSnapshot(
            ticker=ticker,
            name=meta["name"],
            cik=meta["cik"],
            sector=meta["sector"],
            credit_tier=meta["credit_tier"],
            is_manufacturing=meta["is_manufacturing"],
            fiscal_year=int(rev_item["fy"]),
            fiscal_period_end=target_end,
            filing_date=rev_item["filed"],
            accession_number=accn,
            sec_filing_url=sec_url,
            revenue=round(rev, 2),
            ebit=round(ebit, 2),
            da=round(da, 2),
            ebitda=round(ebitda, 2),
            interest_expense=round(interest_exp, 2),
            cash_taxes=round(cash_taxes, 2),
            operating_cash_flow=round(ocf, 2),
            total_capex=round(total_capex, 2),
            maintenance_capex=round(maint_capex, 2),
            cash_and_st_investments=round(cash_and_st, 2),
            short_term_debt=round(st_debt, 2),
            long_term_debt=round(lt_debt, 2),
            total_debt=round(total_debt, 2),
            current_assets=round(current_assets, 2),
            current_liabilities=round(current_liabilities, 2),
            total_assets=round(total_assets, 2),
            total_liabilities=round(total_liabilities, 2),
            retained_earnings=round(retained_earnings, 2),
            book_equity=round(book_equity, 2),
            scheduled_principal_due=round(scheduled_principal, 2),
            floating_debt_ratio=meta["floating_debt_ratio"],
            near_term_refi_ratio=meta["near_term_refi_ratio"],
            operating_leverage_fixed_cost_share=meta["operating_leverage_fixed_cost_share"],
            seniority=meta["seniority"],
            base_lgd=meta["base_lgd"],
            facility_ead_musd=meta["facility_ead_musd"],
            market_cap_musd=round(market_cap, 2),
            equity_vol_annual=round(eq_vol, 4),
            risk_free_rate=round(rf_rate, 4),
            market_data_as_of=mkt_as_of,
            xbrl_tags_used=tags_used,
        )
        snapshots.append(snap)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "risk_free_rate": round(rf_rate, 4),
        "issuers": [s.to_dict() for s in snapshots],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return snapshots
