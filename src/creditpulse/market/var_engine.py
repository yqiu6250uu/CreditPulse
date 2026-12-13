"""Multi-asset market risk engine: Historical, Parametric, and 10,000-path Monte Carlo VaR/CVaR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t


@dataclass
class VarMethodSummary:
    """1-day and 10-day VaR and CVaR (Expected Shortfall) metrics for one methodology."""

    method: str
    confidence_level: float
    var_1d_pct: float
    cvar_1d_pct: float
    var_1d_usd: float
    cvar_1d_usd: float
    var_10d_usd: float
    cvar_10d_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_portfolio_returns(
    prices: pd.DataFrame,
    weights: dict[str, float],
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, list[str]]:
    """Compute daily simple asset returns and weighted portfolio returns."""
    tickers = list(weights.keys())
    w = np.array([weights[t] for t in tickers], dtype=float)
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {w.sum():.6f}")

    asset_returns = prices[tickers].pct_change().dropna()
    port_returns = pd.Series(
        asset_returns.to_numpy() @ w,
        index=asset_returns.index,
        name="portfolio_return",
    )
    return asset_returns, port_returns, w, tickers


def _build_summary(
    method: str,
    confidence: float,
    var_1d_pct: float,
    cvar_1d_pct: float,
    notional: float,
) -> VarMethodSummary:
    # Express VaR and CVaR as positive loss magnitudes (standard risk-desk convention)
    v1 = max(0.0, float(var_1d_pct))
    cv1 = max(v1, float(cvar_1d_pct))
    sqrt10 = np.sqrt(10.0)
    return VarMethodSummary(
        method=method,
        confidence_level=confidence,
        var_1d_pct=round(v1 * 100.0, 4),
        cvar_1d_pct=round(cv1 * 100.0, 4),
        var_1d_usd=round(v1 * notional, 2),
        cvar_1d_usd=round(cv1 * notional, 2),
        var_10d_usd=round(v1 * notional * sqrt10, 2),
        cvar_10d_usd=round(cv1 * notional * sqrt10, 2),
    )


def compute_all_var_models(
    prices: pd.DataFrame,
    weights: dict[str, float],
    notional_usd: float = 10_000_000.0,
    confidence_levels: tuple[float, ...] = (0.95, 0.99),
    mc_paths: int = 10_000,
    seed: int = 42,
    student_t_df: int = 5,
) -> dict[str, Any]:
    """Compute Historical, Parametric, Normal Monte Carlo (10,000 paths), and Fat-Tail Student-t MC VaR/CVaR."""
    asset_returns, port_returns, w, tickers = compute_portfolio_returns(prices, weights)
    r_np = port_returns.to_numpy()
    mu_vec = asset_returns.mean().to_numpy()
    cov_mat = asset_returns.cov().to_numpy()

    port_mu = float(w @ mu_vec)
    port_sigma = float(np.sqrt(w @ cov_mat @ w))

    # 10,000-path correlated Monte Carlo via Cholesky decomposition (Sigma = L @ L^T)
    rng = np.random.default_rng(seed)
    chol_l = np.linalg.cholesky(cov_mat)

    z_norm = rng.standard_normal(size=(mc_paths, len(tickers)))
    mc_norm_asset_rets = mu_vec + z_norm @ chol_l.T
    mc_norm_port_rets = mc_norm_asset_rets @ w

    # Fat-tail Student-t correlated Monte Carlo (scaled to exact sample covariance)
    chi2_draws = rng.chisquare(df=student_t_df, size=(mc_paths, 1))
    t_scale = np.sqrt((student_t_df - 2.0) / chi2_draws)
    mc_t_asset_rets = mu_vec + (z_norm * t_scale) @ chol_l.T
    mc_t_port_rets = mc_t_asset_rets @ w

    summaries: list[dict[str, Any]] = []
    for alpha in confidence_levels:
        tail_prob = 1.0 - alpha
        z_alpha = float(norm.ppf(alpha))

        # 1. Historical Simulation
        hist_q = float(np.percentile(r_np, tail_prob * 100.0))
        hist_tail = r_np[r_np <= hist_q]
        hist_var = -hist_q
        hist_cvar = float(-hist_tail.mean()) if len(hist_tail) > 0 else hist_var
        summaries.append(_build_summary("Historical", alpha, hist_var, hist_cvar, notional_usd).to_dict())

        # 2. Parametric Variance-Covariance (Normal)
        param_var = -(port_mu - z_alpha * port_sigma)
        param_cvar = -port_mu + port_sigma * float(norm.pdf(z_alpha)) / tail_prob
        summaries.append(_build_summary("Parametric (Normal)", alpha, param_var, param_cvar, notional_usd).to_dict())

        # 3. 10,000-Path Correlated Monte Carlo (Normal Cholesky)
        mc_q = float(np.percentile(mc_norm_port_rets, tail_prob * 100.0))
        mc_tail = mc_norm_port_rets[mc_norm_port_rets <= mc_q]
        mc_var = -mc_q
        mc_cvar = float(-mc_tail.mean()) if len(mc_tail) > 0 else mc_var
        summaries.append(_build_summary("Monte Carlo (10k Cholesky)", alpha, mc_var, mc_cvar, notional_usd).to_dict())

        # 4. 10,000-Path Fat-Tail Monte Carlo (Student-t, df=5)
        mct_q = float(np.percentile(mc_t_port_rets, tail_prob * 100.0))
        mct_tail = mc_t_port_rets[mc_t_port_rets <= mct_q]
        mct_var = -mct_q
        mct_cvar = float(-mct_tail.mean()) if len(mct_tail) > 0 else mct_var
        summaries.append(_build_summary(f"Monte Carlo (10k Student-t df={student_t_df})", alpha, mct_var, mct_cvar, notional_usd).to_dict())

    # Component Volatility & Marginal Risk Contribution per asset (Euler decomposition)
    marginal_sigma = (cov_mat @ w) / port_sigma
    component_sigma = w * marginal_sigma
    risk_contrib_pct = component_sigma / port_sigma * 100.0

    risk_contributions = [
        {
            "ticker": t,
            "weight_pct": round(float(weights[t]) * 100.0, 2),
            "annual_vol_pct": round(float(asset_returns[t].std() * np.sqrt(252) * 100.0), 2),
            "risk_contribution_pct": round(float(risk_contrib_pct[i]), 2),
        }
        for i, t in enumerate(tickers)
    ]

    # Distribution diagnostics (skewness, excess kurtosis prove fat tails vs Normal)
    excess_kurtosis = float(port_returns.kurtosis())
    skewness = float(port_returns.skew())
    ann_return = float((1.0 + port_returns).prod() ** (252.0 / len(port_returns)) - 1.0)
    ann_vol = float(port_sigma * np.sqrt(252.0))
    sharpe = float((ann_return - 0.03) / ann_vol) if ann_vol > 0 else 0.0

    # Histogram bins for frontend visualization (compact & exact)
    hist_counts, hist_edges = np.histogram(r_np * 100.0, bins=45)
    histogram_data = [
        {
            "bin_center_pct": round(float(0.5 * (hist_edges[i] + hist_edges[i + 1])), 3),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    return {
        "sample_start": port_returns.index[0].strftime("%Y-%m-%d"),
        "sample_end": port_returns.index[-1].strftime("%Y-%m-%d"),
        "observations": int(len(port_returns)),
        "notional_usd": notional_usd,
        "mc_paths": mc_paths,
        "seed": seed,
        "portfolio_stats": {
            "daily_mean_pct": round(port_mu * 100.0, 4),
            "daily_vol_pct": round(port_sigma * 100.0, 4),
            "annualized_return_pct": round(ann_return * 100.0, 2),
            "annualized_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe_ratio_rf3pct": round(sharpe, 2),
            "skewness": round(skewness, 3),
            "excess_kurtosis": round(excess_kurtosis, 3),
            "worst_day_date": port_returns.idxmin().strftime("%Y-%m-%d"),
            "worst_day_pct": round(float(port_returns.min() * 100.0), 2),
            "best_day_date": port_returns.idxmax().strftime("%Y-%m-%d"),
            "best_day_pct": round(float(port_returns.max() * 100.0), 2),
        },
        "var_table": summaries,
        "risk_contributions": risk_contributions,
        "return_histogram": histogram_data,
        "_series": {
            "port_returns": port_returns,
            "mc_norm_port_rets": mc_norm_port_rets,
            "mc_t_port_rets": mc_t_port_rets,
            "asset_returns": asset_returns,
        },
    }
