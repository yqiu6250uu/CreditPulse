"""CLI script to fetch & audit SEC EDGAR 10-K + market inputs for CreditPulse."""

from pathlib import Path

from creditpulse.data.sec_loader import build_issuer_universe

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    snapshots = build_issuer_universe(
        raw_cache_dir=ROOT / "data" / "raw" / "sec",
        output_path=ROOT / "data" / "processed" / "issuer_financials.json",
    )
    print(f"Successfully fetched {len(snapshots)} audited 10-K snapshots:\n")
    header = (
        f"{'Ticker':<6} {'FYEnd':<11} {'Rev($M)':>10} {'EBITDA':>10} "
        f"{'IntExp':>9} {'TotDebt':>10} {'Cash+ST':>10} {'STDebt':>9} {'MktCap':>11} {'EqVol':>7}"
    )
    print(header)
    print("-" * len(header))
    for s in snapshots:
        print(
            f"{s.ticker:<6} {s.fiscal_period_end:<11} {s.revenue:>10,.1f} {s.ebitda:>10,.1f} "
            f"{s.interest_expense:>9,.1f} {s.total_debt:>10,.1f} {s.cash_and_st_investments:>10,.1f} "
            f"{s.short_term_debt:>9,.1f} {s.market_cap_musd:>11,.1f} {s.equity_vol_annual:>6.1%}"
        )


if __name__ == "__main__":
    main()
