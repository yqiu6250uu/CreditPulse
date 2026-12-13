"""Run corporate credit spreading & downside stress-testing matrix on audited SEC data."""

import json
from pathlib import Path

from creditpulse.credit.stress import run_stress_matrix

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    payload = json.loads((ROOT / "data" / "processed" / "issuer_financials.json").read_text())
    results = run_stress_matrix(payload["issuers"])

    header = (
        f"{'Ticker':<6} {'Scenario':<36} {'EBITDA':>9} {'CFADS':>9} "
        f"{'IntExp':>8} {'ICR':>7} {'NetLev':>7} {'DSCR':>7} {'Status':<7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        lev_str = f"{r.net_debt_to_ebitda:>6.2f}x" if r.net_debt_to_ebitda is not None else "    NM "
        print(
            f"{r.ticker:<6} {r.scenario_name:<36} {r.ebitda:>9,.0f} {r.cfads:>9,.0f} "
            f"{r.interest_expense:>8,.0f} {r.icr_ebitda:>6.2f}x {lev_str} {r.dscr:>6.2f}x {r.covenant_status:<7}"
        )


if __name__ == "__main__":
    main()
