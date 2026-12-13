"""Yahoo Finance daily adjusted-close loader for the APAC/US multi-asset portfolio."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

PORTFOLIO_CONFIG: dict[str, dict[str, Any]] = {
    "SPY": {"name": "SPDR S&P 500 ETF", "region": "US", "asset_class": "Equity", "weight": 0.25},
    "QQQ": {"name": "Invesco QQQ Trust (Nasdaq-100)", "region": "US", "asset_class": "Tech Equity", "weight": 0.15},
    "EWH": {"name": "iShares MSCI Hong Kong ETF", "region": "APAC (HK)", "asset_class": "Equity", "weight": 0.10},
    "EWS": {"name": "iShares MSCI Singapore ETF", "region": "APAC (SG)", "asset_class": "Equity", "weight": 0.10},
    "TLT": {"name": "iShares 20+ Year Treasury Bond ETF", "region": "US", "asset_class": "Long-Duration Rates", "weight": 0.20},
    "LQD": {"name": "iShares iBoxx $ IG Corporate Bond ETF", "region": "US", "asset_class": "IG Credit", "weight": 0.10},
    "GLD": {"name": "SPDR Gold Shares", "region": "Global", "asset_class": "Macro Hedge", "weight": 0.10},
}


def fetch_portfolio_prices(
    output_csv: Path,
    metadata_json: Path,
    start_date: str = "2019-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices for the 7-asset APAC/US portfolio and freeze to CSV."""
    tickers = list(PORTFOLIO_CONFIG.keys())
    raw = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers].copy()
    else:
        prices = raw[tickers].copy()

    prices = prices.dropna(how="any")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(output_csv, float_format="%.6f")

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_date": prices.index[0].strftime("%Y-%m-%d"),
        "end_date": prices.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(prices)),
        "portfolio_notional_usd": 10_000_000.0,
        "assets": PORTFOLIO_CONFIG,
    }
    metadata_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return prices
