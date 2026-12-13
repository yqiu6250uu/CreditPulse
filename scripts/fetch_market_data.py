"""CLI script to fetch & freeze APAC/US multi-asset daily prices (2019-present)."""

from pathlib import Path

from creditpulse.data.market_loader import fetch_portfolio_prices

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    prices = fetch_portfolio_prices(
        output_csv=ROOT / "data" / "processed" / "apac_us_prices.csv",
        metadata_json=ROOT / "data" / "processed" / "apac_us_portfolio_meta.json",
    )
    print(
        f"Fetched {len(prices)} trading days from {prices.index[0].date()} to {prices.index[-1].date()}."
    )
    print("\nLatest adjusted close prices:")
    print(prices.tail(3).round(2))


if __name__ == "__main__":
    main()
