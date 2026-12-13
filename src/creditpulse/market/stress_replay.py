"""Historical stress-replay engine: 2022 Fed Rate-Shock & COVID-19 correlation breakdown."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _replay_window(
    asset_returns: pd.DataFrame,
    port_returns: pd.Series,
    weights: dict[str, float],
    notional_usd: float,
    start_date: str,
    end_date: str,
    label: str,
) -> dict[str, Any]:
    sub_assets = asset_returns.loc[start_date:end_date]
    sub_port = port_returns.loc[start_date:end_date]
    if sub_port.empty:
        raise ValueError(f"Empty stress window {start_date}..{end_date}")

    wealth = (1.0 + sub_port).cumprod()
    cum_return = float(wealth.iloc[-1] - 1.0)
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    max_dd = float(drawdown.min())
    trough_date = drawdown.idxmin().strftime("%Y-%m-%d")

    worst_day_pct = float(sub_port.min() * 100.0)
    worst_day_date = sub_port.idxmin().strftime("%Y-%m-%d")

    # Asset-level cumulative returns & approximate weighted P&L contribution
    contributions: list[dict[str, Any]] = []
    # Exact additive daily contribution sum over window (scaled to cumulative portfolio P&L)
    daily_weighted = sub_assets.mul(pd.Series(weights), axis=1)
    # Compounded equity-curve attribution: each day's dollar P&L = prior_wealth * notional * w_i * r_{i,t}
    prior_wealth = wealth.shift(1).fillna(1.0)
    dollar_contribs = daily_weighted.mul(prior_wealth * notional_usd, axis=0).sum(axis=0)

    for ticker, w in weights.items():
        asset_cum = float((1.0 + sub_assets[ticker]).prod() - 1.0)
        pnl_usd = float(dollar_contribs[ticker])
        contributions.append({
            "ticker": ticker,
            "weight_pct": round(w * 100.0, 1),
            "asset_cum_return_pct": round(asset_cum * 100.0, 2),
            "pnl_contribution_usd": round(pnl_usd, 2),
            "pnl_contribution_pct": round(pnl_usd / notional_usd * 100.0, 2),
        })

    contributions.sort(key=lambda x: x["pnl_contribution_usd"])

    # Equity-Bond correlation (SPY vs TLT) during the stress window
    spy_tlt_corr = float(sub_assets["SPY"].corr(sub_assets["TLT"]))

    return {
        "name": label,
        "start_date": sub_port.index[0].strftime("%Y-%m-%d"),
        "end_date": sub_port.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(sub_port)),
        "cumulative_return_pct": round(cum_return * 100.0, 2),
        "cumulative_pnl_usd": round(cum_return * notional_usd, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "max_drawdown_usd": round(max_dd * notional_usd, 2),
        "trough_date": trough_date,
        "worst_day_date": worst_day_date,
        "worst_day_pct": round(worst_day_pct, 2),
        "spy_tlt_correlation": round(spy_tlt_corr, 3),
        "asset_contributions": contributions,
    }


def run_stress_replays(
    asset_returns: pd.DataFrame,
    port_returns: pd.Series,
    weights: dict[str, float],
    notional_usd: float = 10_000_000.0,
) -> dict[str, Any]:
    """Run 2022 Fed Rate-Shock Stress Replay & COVID-19 Liquidity Shock comparison."""
    rate_shock_2022 = _replay_window(
        asset_returns,
        port_returns,
        weights,
        notional_usd,
        start_date="2022-01-03",
        end_date="2022-10-21",
        label="2022 Fed Rate-Shock (Peak-to-Trough)",
    )
    covid_2020 = _replay_window(
        asset_returns,
        port_returns,
        weights,
        notional_usd,
        start_date="2020-02-19",
        end_date="2020-03-23",
        label="2020 COVID-19 Liquidity Shock",
    )

    # Correlation regime shift: SPY vs TLT across Pre-2022 vs 2022 Rate-Shock vs Post-2022
    corr_pre_2022 = float(asset_returns.loc["2019-01-01":"2021-12-31", "SPY"].corr(
        asset_returns.loc["2019-01-01":"2021-12-31", "TLT"]
    ))
    corr_2022 = float(asset_returns.loc["2022-01-01":"2022-12-31", "SPY"].corr(
        asset_returns.loc["2022-01-01":"2022-12-31", "TLT"]
    ))
    corr_post_2022 = float(asset_returns.loc["2023-01-01":, "SPY"].corr(
        asset_returns.loc["2023-01-01":, "TLT"]
    ))

    # Full-sample SPY vs TLT 126-day (6-month) rolling correlation (monthly sampled for UI)
    rolling_corr = asset_returns["SPY"].rolling(126).corr(asset_returns["TLT"]).dropna()
    rolling_corr_compact = [
        {"date": dt.strftime("%Y-%m-%d"), "spy_tlt_corr": round(float(val), 3)}
        for dt, val in rolling_corr.iloc[::10].items()
    ]

    return {
        "rate_shock_2022": rate_shock_2022,
        "covid_2020": covid_2020,
        "correlation_regime_shift": {
            "pre_2022_spy_tlt_corr": round(corr_pre_2022, 3),
            "year_2022_spy_tlt_corr": round(corr_2022, 3),
            "post_2022_spy_tlt_corr": round(corr_post_2022, 3),
        },
        "rolling_spy_tlt_corr": rolling_corr_compact,
    }
