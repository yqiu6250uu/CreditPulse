"""Publication-grade editorial charts for CreditPulse (matching EquityLens visual system)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import norm

# Colorblind-safe editorial financial palette (matches EquityLens ivory + deep navy aesthetic)
BG_COLOR = "#FAF8F4"
PANEL_BG = "#FFFFFF"
NAVY = "#162C46"
SLATE = "#4A607A"
TEAL = "#24726B"
AMBER = "#C4821D"
CRIMSON = "#B43E32"
GRID_COLOR = "#E6E1D8"
TEXT_MUTED = "#5A6573"


def _apply_editorial_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": "#D5CFC4",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "figure.dpi": 160,
    })


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_corporate_credit_stress(credit_suite: list[dict[str, Any]], out_path: Path) -> None:
    """Chart 1: DSCR compression and ICR degradation across stress scenarios."""
    _apply_editorial_style()
    df = pd.DataFrame([
        {
            "ticker": row["spread"]["ticker"],
            "scenario": row["spread"]["scenario_name"],
            "dscr": row["spread"]["dscr"],
            "icr": row["spread"]["icr_ebitda"],
            "net_lev": row["spread"]["net_debt_to_ebitda"],
        }
        for row in credit_suite
    ])

    tickers = ["INTC", "ORCL", "DAL", "MSFT"]
    scenarios = [
        ("Base Case", NAVY),
        ("Rate Shock (+200 bps)", TEAL),
        ("Moderate Stress (-20% Rev, +200 bps)", AMBER),
        ("Severe Stress (-40% Rev, +200 bps)", CRIMSON),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    x = np.arange(len(tickers))
    width = 0.19

    # Panel A: DSCR (capped visually at 6.5x for MSFT clarity, with exact label annotated)
    for idx, (sc_name, color) in enumerate(scenarios):
        sub = df[df["scenario"] == sc_name].set_index("ticker").reindex(tickers)
        vals = sub["dscr"].to_numpy(dtype=float)
        capped = np.clip(vals, -4.5, 6.5)
        bars = ax1.bar(x + (idx - 1.5) * width, capped, width=width, label=sc_name, color=color, edgecolor="white", linewidth=0.5)
        for t_name, bar, raw_v in zip(tickers, bars, vals):
            show_label = (idx in (0, 3)) if t_name == "MSFT" else (idx in (0, 2, 3))
            if show_label:
                y_pos = bar.get_height() + (0.28 if raw_v >= 0 else -0.34)
                lbl = f"{0.0 if abs(raw_v) < 0.05 else raw_v:.1f}x"
                ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, lbl, ha="center", va="center", fontsize=7.8, color=NAVY, fontweight="bold")

    ax1.axhline(1.20, color=AMBER, linestyle="--", linewidth=1.2, label="Lock-Up Covenant (1.20x)")
    ax1.axhline(1.00, color=CRIMSON, linestyle=":", linewidth=1.3, label="Cash Shortfall (1.00x)")
    ax1.axhline(0.0, color="#666666", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, fontweight="bold")
    ax1.set_ylim(-4.8, 7.8)
    ax1.set_ylabel("DSCR (CFADS / Total Debt Service, capped at 6.5x)")
    ax1.set_title("Operating Leverage Breaks ORCL & DAL DSCR Under -20% Shock")
    _clean_spines(ax1)

    # Panel B: ICR (EBITDA / Interest, capped view for readability)
    for idx, (sc_name, color) in enumerate(scenarios):
        sub = df[df["scenario"] == sc_name].set_index("ticker").reindex(tickers)
        vals = sub["icr"].to_numpy(dtype=float)
        capped = np.clip(vals, -6.5, 16.0)
        bars = ax2.bar(x + (idx - 1.5) * width, capped, width=width, label=sc_name, color=color, edgecolor="white", linewidth=0.5)
        for t_name, bar, raw_v in zip(tickers, bars, vals):
            show_label = (idx in (0, 3)) if t_name == "MSFT" else (idx in (0, 2, 3))
            if show_label:
                y_pos = bar.get_height() + (0.65 if raw_v >= 0 else -0.68)
                lbl = f"{raw_v:.1f}x"
                ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, lbl, ha="center", va="center", fontsize=7.8, color=NAVY, fontweight="bold")

    ax2.axhline(3.0, color=AMBER, linestyle="--", linewidth=1.2, label="IG Warning Redline (3.0x)")
    ax2.axhline(1.5, color=CRIMSON, linestyle=":", linewidth=1.3, label="Critical Stress (1.5x)")
    ax2.axhline(0.0, color="#666666", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontweight="bold")
    ax2.set_ylim(-7.5, 18.5)
    ax2.set_ylabel("Interest Coverage Ratio (EBITDA / Interest, capped at 16x)")
    ax2.set_title("ICR Deterioration Across Credit Spectrum")
    _clean_spines(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, facecolor=PANEL_BG, edgecolor="#D5CFC4", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("CreditPulse Corporate Credit Stress Test: Cash-Flow & Coverage Resilience", fontsize=14, fontweight="bold", color=NAVY, y=0.99)
    fig.text(0.5, 0.935, "Source: Audited SEC EDGAR 10-K Filings (FY2025/FY2026) | Operating-leverage revenue shocks & exposed-debt rate repricing", ha="center", fontsize=9.5, color=TEXT_MUTED)
    plt.tight_layout(rect=[0, 0.08, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_merton_and_el(credit_suite: list[dict[str, Any]], out_path: Path) -> None:
    """Chart 2: Merton Distance-to-Default erosion and Expected Loss jump ($500M facility)."""
    _apply_editorial_style()
    df = pd.DataFrame([
        {
            "ticker": row["default_risk"]["ticker"],
            "scenario": row["default_risk"]["scenario_name"],
            "dd": row["default_risk"]["merton_dd"],
            "el_musd": row["default_risk"]["expected_loss_musd"],
            "pd_pct": row["default_risk"]["blended_pd"] * 100.0,
            "stage": row["default_risk"]["ifrs9_stage"],
        }
        for row in credit_suite
    ])

    tickers = ["INTC", "ORCL", "DAL", "MSFT"]
    base = df[df["scenario"] == "Base Case"].set_index("ticker").reindex(tickers)
    mod = df[df["scenario"] == "Moderate Stress (-20% Rev, +200 bps)"].set_index("ticker").reindex(tickers)
    sev = df[df["scenario"] == "Severe Stress (-40% Rev, +200 bps)"].set_index("ticker").reindex(tickers)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    y = np.arange(len(tickers))

    # Panel A: Slope/Dumbbell chart for Merton DD compression
    for i, t in enumerate(tickers):
        ax1.plot([sev.loc[t, "dd"], base.loc[t, "dd"]], [i, i], color="#B8B2A6", linewidth=2.5, zorder=1)
    ax1.scatter(base["dd"], y, color=NAVY, s=90, zorder=3, label="Base Case DD")
    ax1.scatter(mod["dd"], y, color=AMBER, s=90, zorder=3, label="Moderate Stress (-20%, +200 bps)")
    ax1.scatter(sev["dd"], y, color=CRIMSON, s=95, zorder=3, label="Severe Stress (-40%, +200 bps)")

    for i, t in enumerate(tickers):
        ax1.text(base.loc[t, "dd"] + 0.28, i, f"{base.loc[t, 'dd']:.1f}σ", fontsize=8.5, color=NAVY, fontweight="bold", va="center", ha="left")
        ax1.text(sev.loc[t, "dd"] - 0.15, i - 0.24, f"{sev.loc[t, 'dd']:.1f}σ", fontsize=8.5, color=CRIMSON, fontweight="bold", ha="center")

    ax1.axvline(2.0, color=CRIMSON, linestyle="--", linewidth=1.1, label="Elevated Structural Risk (2.0σ)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(tickers, fontweight="bold")
    ax1.set_ylim(3.55, -0.58)
    ax1.set_xlim(0.0, 16.2)
    ax1.set_xlabel("Merton Distance-to-Default (Standard Deviations to Default Point)")
    ax1.set_title("Merton Distance-to-Default Cushion Compresses Sharply in Stress")
    ax1.legend(loc="upper right", frameon=True, facecolor=PANEL_BG)
    _clean_spines(ax1)

    # Panel B: Expected Loss ($M per $500M Facility)
    width = 0.25
    x = np.arange(len(tickers))
    b1 = ax2.bar(x - width, base["el_musd"], width=width, color=NAVY, label="Base Case")
    b2 = ax2.bar(x, mod["el_musd"], width=width, color=AMBER, label="Moderate Stress")
    b3 = ax2.bar(x + width, sev["el_musd"], width=width, color=CRIMSON, label="Severe Stress")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.3:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"${h:.1f}M", ha="center", va="bottom", fontsize=8, color=NAVY, fontweight="bold")
    ax2.text(3, 1.8, "<$0.1M\n(AAA Stage 1)", ha="center", va="bottom", fontsize=8.2, color=TEAL, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontweight="bold")
    ax2.set_ylabel("Expected Loss (USD Millions per $500M Facility)")
    ax2.set_title("Expected Loss (EL = PD x LGD x EAD) & Downturn LGD Impact")
    ax2.legend(loc="upper right", frameon=True, facecolor=PANEL_BG)
    _clean_spines(ax2)

    fig.suptitle("Structural Default Risk & Expected Loss Migration (Merton DD + Altman Z/Z'')", fontsize=14, fontweight="bold", color=NAVY, y=0.99)
    fig.text(0.5, 0.935, "Illustrative $500M credit facility per issuer | Downturn LGD add-on (+5% Moderate, +10% Severe) | Market data Dec 2026", ha="center", fontsize=9.5, color=TEXT_MUTED)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_market_var_distribution(var_output: dict[str, Any], out_path: Path) -> None:
    """Chart 3: Portfolio return distribution showing fat tails vs Normal PDF and VaR/CVaR cutoffs."""
    _apply_editorial_style()
    port_rets = var_output["_series"]["port_returns"].to_numpy() * 100.0
    stats = var_output["portfolio_stats"]

    # Extract 99% cutoffs
    table = var_output["var_table"]
    def get_val(method_prefix: str, conf: float, key: str) -> float:
        for row in table:
            if row["method"].startswith(method_prefix) and np.isclose(row["confidence_level"], conf):
                return float(row[key])
        return 0.0

    hist_var99 = get_val("Historical", 0.99, "var_1d_pct")
    hist_cvar99 = get_val("Historical", 0.99, "cvar_1d_pct")
    param_var99 = get_val("Parametric", 0.99, "var_1d_pct")
    mc_var99 = get_val("Monte Carlo (10k Cholesky)", 0.99, "var_1d_pct")

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.hist(port_rets, bins=65, density=True, color=SLATE, alpha=0.72, edgecolor="white", linewidth=0.4, label="Realized Daily Returns (2019-2026)")

    # Overlay fitted Normal PDF to make fat-tail underestimation visually obvious
    xs = np.linspace(port_rets.min() - 0.5, port_rets.max() + 0.5, 400)
    mu_pct = stats["daily_mean_pct"]
    sig_pct = stats["daily_vol_pct"]
    ax.plot(xs, norm.pdf(xs, mu_pct, sig_pct), color=NAVY, linewidth=2.0, linestyle="-", label=f"Normal PDF (μ={mu_pct:.2f}%, σ={sig_pct:.2f}%)")

    ax.axvline(-param_var99, color=TEAL, linestyle="--", linewidth=1.8, label=f"99% Parametric VaR (-{param_var99:.2f}%)")
    ax.axvline(-mc_var99, color=AMBER, linestyle="-.", linewidth=1.8, label=f"99% MC 10k VaR (-{mc_var99:.2f}%)")
    ax.axvline(-hist_var99, color=CRIMSON, linestyle="--", linewidth=1.9, label=f"99% Historical VaR (-{hist_var99:.2f}%)")
    ax.axvline(-hist_cvar99, color="#7A1C15", linestyle=":", linewidth=2.2, label=f"99% Historical CVaR / ES (-{hist_cvar99:.2f}%)")

    # Shade left tail beyond 99% Historical VaR
    ax.axvspan(port_rets.min() - 0.5, -hist_var99, color=CRIMSON, alpha=0.09)

    ax.annotate(
        f"Fat-Tail Reality:\nExcess Kurtosis = {stats['excess_kurtosis']:.2f}\nSkewness = {stats['skewness']:.2f}\nWorst Day = {stats['worst_day_pct']:.2f}% ({stats['worst_day_date']})",
        xy=(-hist_cvar99, 0.04),
        xytext=(-6.2, 0.28),
        fontsize=9,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG_COLOR, "edgecolor": CRIMSON, "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "linewidth": 1.2},
    )

    ax.set_xlim(-6.8, 5.2)
    ax.set_xlabel("Daily Portfolio Return (%)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Fat Tails Make 99% Historical CVaR Materially Exceed Normal Parametric VaR", pad=10)
    ax.legend(loc="upper right", frameon=True, facecolor=PANEL_BG, edgecolor="#D5CFC4")
    _clean_spines(ax)

    fig.text(0.5, 0.01, f"APAC/US Multi-Asset Portfolio ($10M Notional: SPY 25%, QQQ 15%, EWH 10%, EWS 10%, TLT 20%, LQD 10%, GLD 10%) | {var_output['observations']} Trading Days ({var_output['sample_start']} to {var_output['sample_end']})", ha="center", fontsize=8.8, color=TEXT_MUTED)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def plot_backtest_and_2022_replay(
    backtest_output: dict[str, Any],
    replay_output: dict[str, Any],
    out_path: Path,
) -> None:
    """Chart 4: Rolling 99% VaR Kupiec backtest timeline + 2022 Rate-Shock P&L attribution."""
    _apply_editorial_style()
    bt_df: pd.DataFrame = backtest_output["_df"]
    rate_2022 = replay_output["rate_shock_2022"]
    corr_shift = replay_output["correlation_regime_shift"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 8.6), gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Top Panel: Rolling 250-day 99% VaR Backtest
    dates = bt_df.index
    rets_pct = bt_df["realized_return"] * 100.0
    p_var_pct = -bt_df["param_var_99"] * 100.0
    h_var_pct = -bt_df["hist_var_99"] * 100.0

    ax1.bar(dates, rets_pct, width=2.0, color="#B9C4CF", alpha=0.75, label="Realized Daily Return (%)")
    ax1.plot(dates, p_var_pct, color=NAVY, linewidth=1.4, label="Rolling 250d 99% Parametric VaR")
    ax1.plot(dates, h_var_pct, color=TEAL, linewidth=1.3, linestyle="--", label="Rolling 250d 99% Historical VaR")

    breaches = bt_df[bt_df["breach_param_99"]]
    ax1.scatter(breaches.index, breaches["realized_return"] * 100.0, color=CRIMSON, s=26, zorder=5, label=f"Parametric 99% Exceptions (n={len(breaches)})")

    # Shade 2022 Rate-Shock regime
    ax1.axvspan(pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-21"), color=AMBER, alpha=0.12, label="2022 Fed Rate-Shock Window")

    # Grab 2022 & Full-sample Parametric 99% Kupiec stats
    full_p99 = next(r for r in backtest_output["kupiec_table"] if r["regime"].startswith("Full") and r["method"].startswith("Parametric") and np.isclose(r["confidence_level"], 0.99))
    y22_p99 = next(r for r in backtest_output["kupiec_table"] if r["regime"].startswith("2022") and r["method"].startswith("Parametric") and np.isclose(r["confidence_level"], 0.99))
    ax1.text(
        0.37, 0.06,
        f"Kupiec POF (99% Parametric):\n"
        f"• Full Sample: {full_p99['exceptions']}/{full_p99['observations']} exc (Exp {full_p99['expected_exceptions']:.1f}), LR={full_p99['lr_pof']:.2f}, p={full_p99['p_value']:.4f} -> {full_p99['model_verdict']}\n"
        f"• 2022 Shock: {y22_p99['exceptions']}/{y22_p99['observations']} exc (Exp {y22_p99['expected_exceptions']:.1f}), LR={y22_p99['lr_pof']:.2f}, p={y22_p99['p_value']:.4f} -> {y22_p99['basel_zone_250d']}",
        transform=ax1.transAxes,
        fontsize=8.5,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG_COLOR, "edgecolor": "#C9C1B3"},
    )
    ax1.set_ylabel("Daily Return / VaR Limit (%)")
    ax1.set_title("Rolling 250-Day 99% VaR Backtest: Exception Clustering During 2020 COVID & 2022 Rate Shock")
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor=PANEL_BG)
    _clean_spines(ax1)

    # Bottom Panel: 2022 Rate-Shock Asset P&L Contribution ($10M Notional)
    contribs = rate_2022["asset_contributions"]
    labels = [f"{c['ticker']} ({c['weight_pct']:.0f}%)" for c in contribs]
    vals_k = [c["pnl_contribution_usd"] / 1e3 for c in contribs]
    colors = [CRIMSON if v < 0 else TEAL for v in vals_k]

    bars = ax2.barh(labels, vals_k, color=colors, edgecolor="white", height=0.62)
    ax2.axvline(0.0, color=NAVY, linewidth=0.9)
    for bar, c in zip(bars, contribs):
        w = bar.get_width()
        offset = -18 if w < 0 else 18
        ha = "right" if w < 0 else "left"
        sign = "-" if w < 0 else "+"
        ax2.text(w + offset, bar.get_y() + bar.get_height() / 2, f"{sign}${abs(w):,.0f}K ({c['asset_cum_return_pct']:+.1f}%)", va="center", ha=ha, fontsize=8.8, color=NAVY, fontweight="bold")

    ax2.set_xlim(min(vals_k) * 1.42, max(max(vals_k) * 1.4, 160))
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"-${abs(v):,.0f}K" if v < 0 else f"${v:,.0f}K"))
    ax2.set_xlabel("Portfolio Dollar P&L Contribution on $10M Notional (USD Thousands)")
    ax2.set_title(
        f"2022 Fed Rate-Shock Replay ({rate_2022['start_date']} to {rate_2022['end_date']}): "
        f"Portfolio {rate_2022['cumulative_return_pct']:.1f}% (${rate_2022['cumulative_pnl_usd']/1e6:.2f}M) as SPY-TLT Corr Flipped "
        f"{corr_shift['pre_2022_spy_tlt_corr']:+.2f} -> {corr_shift['year_2022_spy_tlt_corr']:+.2f}"
    )
    _clean_spines(ax2)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
