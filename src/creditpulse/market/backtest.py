"""Rolling VaR backtesting and Kupiec Proportion of Failures (POF) statistical validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


@dataclass
class KupiecTestResult:
    """Kupiec POF likelihood-ratio test and Basel traffic-light classification."""

    method: str
    confidence_level: float
    regime: str
    observations: int
    exceptions: int
    expected_exceptions: float
    exception_rate_pct: float
    expected_rate_pct: float
    lr_pof: float
    p_value: float
    reject_h0_at_5pct: bool
    model_verdict: str
    basel_zone_250d: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def kupiec_pof_test(
    exceptions: int,
    observations: int,
    confidence_level: float,
    method: str,
    regime: str = "Full Out-of-Sample",
) -> KupiecTestResult:
    """Compute exact Kupiec POF likelihood ratio statistic LR_POF ~ chi2(df=1)."""
    p = 1.0 - confidence_level
    n = int(observations)
    x = int(exceptions)
    expected = n * p

    if n <= 0:
        raise ValueError("observations must be positive")

    p_hat = x / n
    if x == 0:
        lr = -2.0 * (n * np.log(1.0 - p))
    elif x == n:
        lr = -2.0 * (n * np.log(p))
    else:
        log_l0 = (n - x) * np.log(1.0 - p) + x * np.log(p)
        log_l1 = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
        lr = max(0.0, float(-2.0 * (log_l0 - log_l1)))

    p_val = float(1.0 - chi2.cdf(lr, df=1))
    reject = bool(p_val < 0.05)

    # Basel traffic light is defined per 250 trading days at 99% confidence
    scaled_250 = x * (250.0 / n)
    if np.isclose(confidence_level, 0.99):
        if scaled_250 <= 4.0:
            zone = "Green (0-4 / 250d)"
        elif scaled_250 <= 9.0:
            zone = "Yellow (5-9 / 250d)"
        else:
            zone = "Red (>=10 / 250d)"
    else:
        zone = "N/A (99% Basel metric)"

    if not reject:
        verdict = "PASS (Calibrated)"
    elif p_hat > p:
        verdict = "REJECT (Underestimates Risk)"
    else:
        verdict = "REJECT (Over-Conservative)"

    return KupiecTestResult(
        method=method,
        confidence_level=confidence_level,
        regime=regime,
        observations=n,
        exceptions=x,
        expected_exceptions=round(expected, 2),
        exception_rate_pct=round(p_hat * 100.0, 2),
        expected_rate_pct=round(p * 100.0, 2),
        lr_pof=round(lr, 3),
        p_value=round(p_val, 4),
        reject_h0_at_5pct=reject,
        model_verdict=verdict,
        basel_zone_250d=zone,
    )


def run_rolling_var_backtest(
    port_returns: pd.Series,
    window: int = 250,
    confidence_levels: tuple[float, ...] = (0.95, 0.99),
) -> dict[str, Any]:
    """Run strict out-of-sample rolling 250-day Historical & Parametric VaR backtest."""
    if len(port_returns) <= window + 5:
        raise ValueError(f"Need > {window + 5} return observations for rolling backtest.")

    records: list[dict[str, Any]] = []
    r_vals = port_returns.to_numpy()
    dates = port_returns.index

    z95 = float(norm.ppf(0.95))
    z99 = float(norm.ppf(0.99))

    for i in range(window, len(r_vals)):
        hist_slice = r_vals[i - window : i]  # strictly t-window .. t-1 (no look-ahead bias!)
        realized = float(r_vals[i])

        mu = float(hist_slice.mean())
        sigma = float(hist_slice.std(ddof=1))

        hist_var_95 = float(-np.percentile(hist_slice, 5.0))
        hist_var_99 = float(-np.percentile(hist_slice, 1.0))
        param_var_95 = float(-(mu - z95 * sigma))
        param_var_99 = float(-(mu - z99 * sigma))

        records.append({
            "date": dates[i],
            "realized_return": realized,
            "hist_var_95": hist_var_95,
            "hist_var_99": hist_var_99,
            "param_var_95": param_var_95,
            "param_var_99": param_var_99,
            "breach_hist_95": realized < -hist_var_95,
            "breach_hist_99": realized < -hist_var_99,
            "breach_param_95": realized < -param_var_95,
            "breach_param_99": realized < -param_var_99,
        })

    bt_df = pd.DataFrame(records).set_index("date")

    # Run Kupiec POF across Full Out-of-Sample AND 2022 Rate-Shock sub-regime
    regimes = [
        ("Full Out-of-Sample (2020-2026)", bt_df),
        ("2022 Fed Rate-Shock Year", bt_df.loc["2022-01-01":"2022-12-31"]),
        ("Post-2022 Regime (2023-2026)", bt_df.loc["2023-01-01":]),
    ]

    kupiec_results: list[dict[str, Any]] = []
    for regime_name, sub in regimes:
        if len(sub) < 20:
            continue
        for alpha in confidence_levels:
            pct = int(round(alpha * 100))
            for method_key, method_label in [("hist", "Historical"), ("param", "Parametric (Normal)")]:
                exc = int(sub[f"breach_{method_key}_{pct}"].sum())
                res = kupiec_pof_test(
                    exceptions=exc,
                    observations=len(sub),
                    confidence_level=alpha,
                    method=method_label,
                    regime=regime_name,
                )
                kupiec_results.append(res.to_dict())

    # Compact weekly-sampled + all-breach timeline for clean web rendering
    breach_mask = bt_df["breach_param_99"] | bt_df["breach_hist_99"]
    sampled_idx = bt_df.index[::5].union(bt_df.index[breach_mask])
    compact_series = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "return_pct": round(float(row["realized_return"] * 100.0), 3),
            "param_var_99_pct": round(float(-row["param_var_99"] * 100.0), 3),
            "hist_var_99_pct": round(float(-row["hist_var_99"] * 100.0), 3),
            "breach_param_99": bool(row["breach_param_99"]),
            "breach_hist_99": bool(row["breach_hist_99"]),
        }
        for dt, row in bt_df.loc[sampled_idx].iterrows()
    ]

    return {
        "window_days": window,
        "backtest_start": bt_df.index[0].strftime("%Y-%m-%d"),
        "backtest_end": bt_df.index[-1].strftime("%Y-%m-%d"),
        "total_test_days": int(len(bt_df)),
        "kupiec_table": kupiec_results,
        "timeline_compact": compact_series,
        "_df": bt_df,
    }
