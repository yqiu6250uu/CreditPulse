"""Portfolio credit risk engine: Basel III IRB RWA, IFRS 9 multi-scenario ECL, and Vasicek Credit VaR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

# Standard probability weights across the 4 macro regimes for IFRS 9 expected credit losses
DEFAULT_SCENARIO_WEIGHTS: dict[str, float] = {
    "Base Case": 0.50,
    "Rate Shock (+200 bps)": 0.20,
    "Moderate Stress (-20% Rev, +200 bps)": 0.20,
    "Severe Stress (-40% Rev, +200 bps)": 0.10,
}


@dataclass
class BaselIRBBorrowerResult:
    """Basel III Corporate IRB regulatory capital output for one borrower-scenario."""

    ticker: str
    scenario_name: str
    pd_input: float
    pd_floored: float
    lgd: float
    ead_musd: float
    maturity_years: float
    asset_correlation: float
    maturity_adjustment: float
    capital_requirement_k: float
    risk_weight_pct: float
    rwa_musd: float
    pillar1_capital_musd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def basel_corporate_asset_correlation(pd_val: float) -> float:
    """BCBS CRE31.5 corporate asset correlation R(PD) in [0.12, 0.24]."""
    pd_eff = float(np.clip(pd_val, 0.0005, 0.9999))
    w = (1.0 - np.exp(-50.0 * pd_eff)) / (1.0 - np.exp(-50.0))
    return float(0.12 * w + 0.24 * (1.0 - w))


def compute_basel_irb_borrower(
    ticker: str,
    scenario_name: str,
    pd_val: float,
    lgd: float,
    ead_musd: float,
    maturity_years: float = 2.5,
    pd_floor: float = 0.0005,
) -> BaselIRBBorrowerResult:
    """Compute exact Basel III Corporate IRB capital charge K, RWA, and Risk Weight (%).

    Follows BCBS CRE31.5:
      R(PD) = 0.12 * (1 - exp(-50*PD))/(1 - exp(-50)) + 0.24 * [1 - (1 - exp(-50*PD))/(1 - exp(-50))]
      b(PD) = (0.11852 - 0.05478 * ln(PD))^2
      MA    = (1 + (M - 2.5) * b) / (1 - 1.5 * b)
      K     = [LGD * N((N^-1(PD) + sqrt(R) * N^-1(0.999)) / sqrt(1 - R)) - PD * LGD] * MA
      RWA   = 12.5 * K * EAD
    """
    pd_eff = float(np.clip(pd_val, pd_floor, 0.9999))
    lgd_eff = float(np.clip(lgd, 0.05, 0.95))
    r_corr = basel_corporate_asset_correlation(pd_eff)

    b_val = (0.11852 - 0.05478 * np.log(pd_eff)) ** 2
    ma = (1.0 + (maturity_years - 2.5) * b_val) / (1.0 - 1.5 * b_val)

    z_pd = float(norm.ppf(pd_eff))
    z_999 = float(norm.ppf(0.999))
    cond_pd = float(norm.cdf((z_pd + np.sqrt(r_corr) * z_999) / np.sqrt(1.0 - r_corr)))

    k = max(0.0, (lgd_eff * cond_pd - pd_eff * lgd_eff) * ma)
    rwa_musd = 12.5 * k * ead_musd
    risk_weight_pct = 12.5 * k * 100.0
    pillar1_cap = k * ead_musd

    return BaselIRBBorrowerResult(
        ticker=ticker,
        scenario_name=scenario_name,
        pd_input=round(pd_val, 6),
        pd_floored=round(pd_eff, 6),
        lgd=round(lgd_eff, 4),
        ead_musd=round(ead_musd, 2),
        maturity_years=maturity_years,
        asset_correlation=round(r_corr, 4),
        maturity_adjustment=round(ma, 4),
        capital_requirement_k=round(k, 6),
        risk_weight_pct=round(risk_weight_pct, 2),
        rwa_musd=round(rwa_musd, 2),
        pillar1_capital_musd=round(pillar1_cap, 2),
    )


def compute_basel_irb_suite(
    credit_suite: list[dict[str, Any]],
    maturity_years: float = 2.5,
) -> dict[str, Any]:
    """Compute borrower-level and portfolio-level Basel III IRB RWA across all scenarios."""
    rows: list[dict[str, Any]] = []
    by_scenario: dict[str, list[BaselIRBBorrowerResult]] = {}

    for item in credit_suite:
        dr = item["default_risk"]
        res = compute_basel_irb_borrower(
            ticker=str(dr["ticker"]),
            scenario_name=str(dr["scenario_name"]),
            pd_val=float(dr["blended_pd"]),
            lgd=float(dr["lgd"]),
            ead_musd=float(dr["ead_musd"]),
            maturity_years=maturity_years,
        )
        rows.append(res.to_dict())
        by_scenario.setdefault(res.scenario_name, []).append(res)

    scenario_summary: list[dict[str, Any]] = []
    base_rwa: float | None = None
    for sc_name, sc_rows in by_scenario.items():
        tot_ead = sum(r.ead_musd for r in sc_rows)
        tot_rwa = sum(r.rwa_musd for r in sc_rows)
        tot_cap = sum(r.pillar1_capital_musd for r in sc_rows)
        rwa_density = (tot_rwa / tot_ead * 100.0) if tot_ead > 0 else 0.0
        if sc_name == "Base Case":
            base_rwa = tot_rwa
        scenario_summary.append({
            "scenario_name": sc_name,
            "total_ead_musd": round(tot_ead, 2),
            "total_rwa_musd": round(tot_rwa, 2),
            "rwa_density_pct": round(rwa_density, 2),
            "pillar1_capital_musd": round(tot_cap, 2),
            "rwa_inflation_vs_base_pct": 0.0,
        })

    if base_rwa and base_rwa > 0:
        for row in scenario_summary:
            row["rwa_inflation_vs_base_pct"] = round(
                (row["total_rwa_musd"] / base_rwa - 1.0) * 100.0, 1
            )

    return {
        "maturity_years": maturity_years,
        "borrower_results": rows,
        "scenario_summary": scenario_summary,
    }


def compute_ifrs9_multi_scenario_ecl(
    credit_suite: list[dict[str, Any]],
    scenario_weights: dict[str, float] | None = None,
    lifetime_years: int = 3,
    risk_free_rate: float = 0.0488,
) -> dict[str, Any]:
    """Compute probability-weighted IFRS 9 ECL and quantify the Stage 1 -> Stage 2 cliff effect.

    For Stage 1 borrowers, recognized ECL equals discounted 12-month ECL.
    For Stage 2 (SICR) and Stage 3 (Impaired) borrowers, recognized ECL switches to discounted
    cumulative lifetime ECL over the facility remaining life (`lifetime_years`), capturing the
    exact accounting provision cliff effect triggered by macro stress.
    """
    weights = scenario_weights or DEFAULT_SCENARIO_WEIGHTS
    weight_sum = sum(weights.values())
    if not np.isclose(weight_sum, 1.0, atol=1e-6):
        raise ValueError(f"IFRS 9 scenario weights must sum to 1.0, got {weight_sum}")

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    stage_counts_by_scenario: dict[str, dict[str, int]] = {}

    for item in credit_suite:
        dr = item["default_risk"]
        ticker = str(dr["ticker"])
        sc = str(dr["scenario_name"])
        grouped.setdefault(ticker, {})[sc] = dr

        stage_label = str(dr["ifrs9_stage"])
        bucket = "Stage 1" if stage_label.startswith("Stage 1") else (
            "Stage 2" if stage_label.startswith("Stage 2") else "Stage 3"
        )
        sc_counts = stage_counts_by_scenario.setdefault(
            sc, {"Stage 1": 0, "Stage 2": 0, "Stage 3": 0}
        )
        sc_counts[bucket] += 1

    borrower_ecl: list[dict[str, Any]] = []
    port_pw_12m = 0.0
    port_pw_recognized = 0.0
    port_ead = 0.0

    for ticker, sc_map in grouped.items():
        pw_12m = 0.0
        pw_recognized = 0.0
        pw_lifetime_full = 0.0
        ead_ref = 0.0
        base_stage = ""
        mod_stage = ""
        sev_stage = ""

        for sc_name, w in weights.items():
            dr = sc_map[sc_name]
            pd_1y = float(dr["blended_pd"])
            lgd = float(dr["lgd"])
            ead = float(dr["ead_musd"])
            ead_ref = ead
            stage = str(dr["ifrs9_stage"])
            if sc_name == "Base Case":
                base_stage = stage
            elif sc_name.startswith("Moderate"):
                mod_stage = stage
            elif sc_name.startswith("Severe"):
                sev_stage = stage

            # Effective interest rate proxy for discounting expected credit cash shortfalls
            eir = risk_free_rate + 0.015 + 0.5 * pd_1y * lgd
            ecl_12m = (pd_1y * lgd * ead) / ((1.0 + eir) ** 0.5)

            # Survival-adjusted cumulative lifetime ECL across `lifetime_years`
            ecl_lifetime = 0.0
            surv = 1.0
            for yr in range(1, lifetime_years + 1):
                marginal_pd = surv * pd_1y
                ecl_lifetime += (marginal_pd * lgd * ead) / ((1.0 + eir) ** (yr - 0.5))
                surv *= (1.0 - pd_1y)

            recognized = ecl_12m if stage.startswith("Stage 1") else ecl_lifetime
            pw_12m += w * ecl_12m
            pw_lifetime_full += w * ecl_lifetime
            pw_recognized += w * recognized

        cliff_musd = pw_recognized - pw_12m
        cliff_pct = (cliff_musd / pw_12m * 100.0) if pw_12m > 0 else 0.0

        port_pw_12m += pw_12m
        port_pw_recognized += pw_recognized
        port_ead += ead_ref

        borrower_ecl.append({
            "ticker": ticker,
            "ead_musd": round(ead_ref, 2),
            "base_stage": base_stage,
            "moderate_stage": mod_stage,
            "severe_stage": sev_stage,
            "pw_12m_ecl_musd": round(pw_12m, 3),
            "pw_recognized_ecl_musd": round(pw_recognized, 3),
            "pw_full_lifetime_ecl_musd": round(pw_lifetime_full, 3),
            "cliff_effect_musd": round(cliff_musd, 3),
            "cliff_effect_pct": round(cliff_pct, 1),
            "recognized_ecl_bps": round(pw_recognized / ead_ref * 10_000.0, 1) if ead_ref > 0 else 0.0,
        })

    borrower_ecl.sort(key=lambda x: x["pw_recognized_ecl_musd"], reverse=True)
    port_cliff = port_pw_recognized - port_pw_12m

    return {
        "scenario_weights": weights,
        "lifetime_years": lifetime_years,
        "portfolio_summary": {
            "total_ead_musd": round(port_ead, 2),
            "pw_12m_ecl_musd": round(port_pw_12m, 3),
            "pw_recognized_ecl_musd": round(port_pw_recognized, 3),
            "cliff_effect_musd": round(port_cliff, 3),
            "cliff_effect_pct": round(port_cliff / port_pw_12m * 100.0, 1) if port_pw_12m > 0 else 0.0,
            "recognized_ecl_bps": round(port_pw_recognized / port_ead * 10_000.0, 1) if port_ead > 0 else 0.0,
        },
        "stage_migration_counts": stage_counts_by_scenario,
        "borrower_ecl": borrower_ecl,
    }


def run_portfolio_credit_var(
    credit_suite: list[dict[str, Any]],
    scenario_name: str = "Base Case",
    n_paths: int = 50_000,
    seed: int = 42,
    correlation_override: float | None = None,
    stochastic_lgd: bool = True,
) -> dict[str, Any]:
    """Run 50,000-path Vasicek one-factor Gaussian copula Credit VaR with systematic downturn LGD.

    Model:
      Z_i = sqrt(R_i) * Y + sqrt(1 - R_i) * eps_i,   Y, eps_i ~ i.i.d. N(0, 1)
      Default_i = 1(Z_i < N^-1(PD_i))

    Wrong-way downturn LGD (when stochastic_lgd=True):
      LGD_i = N(N^-1(mu_LGD_i) * sqrt(1 + w_y^2 + w_e^2) - w_y * Y + w_e * eta_i)
      This probit-normal construction guarantees E[LGD_i] = mu_LGD_i unconditionally while
      causing realized loss severities to spike during systematic macro recessions (Y << 0).
    """
    rows = [
        item["default_risk"]
        for item in credit_suite
        if item["default_risk"]["scenario_name"] == scenario_name
    ]
    if not rows:
        raise ValueError(f"No borrowers found for scenario '{scenario_name}'")

    tickers = [str(r["ticker"]) for r in rows]
    pds = np.array([float(r["blended_pd"]) for r in rows], dtype=float)
    lgds = np.array([float(r["lgd"]) for r in rows], dtype=float)
    eads = np.array([float(r["ead_musd"]) for r in rows], dtype=float)
    n_names = len(tickers)
    total_ead = float(eads.sum())

    if correlation_override is not None:
        rhos = np.full(n_names, float(correlation_override), dtype=float)
    else:
        rhos = np.array([basel_corporate_asset_correlation(p) for p in pds], dtype=float)

    rng = np.random.default_rng(seed)
    y_sys = rng.standard_normal(size=(n_paths, 1))
    eps = rng.standard_normal(size=(n_paths, n_names))

    sqrt_r = np.sqrt(rhos)[None, :]
    sqrt_1mr = np.sqrt(1.0 - rhos)[None, :]
    z_latent = sqrt_r * y_sys + sqrt_1mr * eps

    thresholds = norm.ppf(np.clip(pds, 1e-6, 0.9999))[None, :]
    defaults = (z_latent < thresholds).astype(float)

    if stochastic_lgd:
        w_y = 0.25  # Systematic downturn severity sensitivity (wrong-way risk)
        w_e = 0.15  # Idiosyncratic recovery noise
        scale = np.sqrt(1.0 + w_y**2 + w_e**2)
        mu_z = norm.ppf(np.clip(lgds, 0.05, 0.95))[None, :] * scale
        eta = rng.standard_normal(size=(n_paths, n_names))
        realized_lgd = norm.cdf(mu_z - w_y * y_sys + w_e * eta)
    else:
        realized_lgd = np.broadcast_to(lgds[None, :], (n_paths, n_names))

    borrower_losses = defaults * realized_lgd * eads[None, :]
    port_losses = borrower_losses.sum(axis=1)

    analytical_el = float(np.sum(pds * lgds * eads))
    sim_el = float(np.mean(port_losses))

    var_95 = float(np.quantile(port_losses, 0.95))
    var_99 = float(np.quantile(port_losses, 0.99))
    var_999 = float(np.quantile(port_losses, 0.999))

    tail_99_mask = port_losses >= var_99
    tail_999_mask = port_losses >= var_999
    cvar_99 = float(np.mean(port_losses[tail_99_mask]))
    cvar_999 = float(np.mean(port_losses[tail_999_mask]))

    ul_99 = max(0.0, var_99 - sim_el)
    ul_999 = max(0.0, var_999 - sim_el)

    # Exact Basel III IRB Pillar 1 capital (infinitely granular ASRF benchmark)
    basel_results = [
        compute_basel_irb_borrower(t, scenario_name, float(p), float(l), float(e))
        for t, p, l, e in zip(tickers, pds, lgds, eads)
    ]
    basel_p1_cap = sum(r.pillar1_capital_musd for r in basel_results)
    basel_rwa = sum(r.rwa_musd for r in basel_results)
    conc_addon = ul_999 - basel_p1_cap

    # Exact Euler Tail Risk Contributions at 99% ES: E[L_i | L_port >= VaR_99]
    rc_99 = np.mean(borrower_losses[tail_99_mask], axis=0)
    rc_999 = np.mean(borrower_losses[tail_999_mask], axis=0)
    contrib_rows: list[dict[str, Any]] = []
    for i, t in enumerate(tickers):
        exp_share = eads[i] / total_ead * 100.0
        rc99_share = (float(rc_99[i]) / cvar_99 * 100.0) if cvar_99 > 0 else 0.0
        rc999_share = (float(rc_999[i]) / cvar_999 * 100.0) if cvar_999 > 0 else 0.0
        contrib_rows.append({
            "ticker": t,
            "ead_musd": round(float(eads[i]), 2),
            "exposure_share_pct": round(exp_share, 2),
            "pd_pct": round(float(pds[i]) * 100.0, 2),
            "lgd_pct": round(float(lgds[i]) * 100.0, 1),
            "asset_correlation": round(float(rhos[i]), 4),
            "standalone_el_musd": round(float(pds[i] * lgds[i] * eads[i]), 3),
            "euler_es99_contrib_musd": round(float(rc_99[i]), 2),
            "euler_es99_share_pct": round(rc99_share, 2),
            "euler_es999_contrib_musd": round(float(rc_999[i]), 2),
            "euler_es999_share_pct": round(rc999_share, 2),
            "concentration_ratio": round(rc99_share / exp_share, 2) if exp_share > 0 else 0.0,
            "basel_rwa_musd": basel_results[i].rwa_musd,
            "basel_risk_weight_pct": basel_results[i].risk_weight_pct,
        })

    contrib_rows.sort(key=lambda x: x["euler_es99_contrib_musd"], reverse=True)

    return {
        "scenario_name": scenario_name,
        "n_borrowers": n_names,
        "n_paths": n_paths,
        "seed": seed,
        "stochastic_downturn_lgd": stochastic_lgd,
        "correlation_mode": (
            f"Fixed ({correlation_override:.2f})"
            if correlation_override is not None
            else "Basel III CRE31 R(PD)"
        ),
        "total_ead_musd": round(total_ead, 2),
        "analytical_el_musd": round(analytical_el, 2),
        "simulated_el_musd": round(sim_el, 2),
        "credit_var_95_musd": round(var_95, 2),
        "credit_var_99_musd": round(var_99, 2),
        "credit_var_999_musd": round(var_999, 2),
        "credit_cvar_99_musd": round(cvar_99, 2),
        "credit_cvar_999_musd": round(cvar_999, 2),
        "unexpected_loss_99_musd": round(ul_99, 2),
        "unexpected_loss_999_musd": round(ul_999, 2),
        "basel_irb_rwa_musd": round(basel_rwa, 2),
        "basel_irb_pillar1_capital_musd": round(basel_p1_cap, 2),
        "concentration_capital_addon_musd": round(conc_addon, 2),
        "borrower_contributions": contrib_rows,
        "_losses": port_losses,
    }


def run_full_portfolio_credit_suite(
    credit_suite: list[dict[str, Any]],
    risk_free_rate: float = 0.0488,
    n_paths: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete portfolio credit risk analytics: Basel IRB, IFRS 9 ECL, and Credit VaR."""
    basel_irb = compute_basel_irb_suite(credit_suite, maturity_years=2.5)
    ifrs9_ecl = compute_ifrs9_multi_scenario_ecl(
        credit_suite,
        scenario_weights=DEFAULT_SCENARIO_WEIGHTS,
        lifetime_years=3,
        risk_free_rate=risk_free_rate,
    )

    cvar_base = run_portfolio_credit_var(
        credit_suite, scenario_name="Base Case", n_paths=n_paths, seed=seed
    )
    cvar_mod = run_portfolio_credit_var(
        credit_suite,
        scenario_name="Moderate Stress (-20% Rev, +200 bps)",
        n_paths=n_paths,
        seed=seed,
    )
    cvar_sev = run_portfolio_credit_var(
        credit_suite,
        scenario_name="Severe Stress (-40% Rev, +200 bps)",
        n_paths=n_paths,
        seed=seed,
    )
    cvar_crisis_corr = run_portfolio_credit_var(
        credit_suite,
        scenario_name="Moderate Stress (-20% Rev, +200 bps)",
        n_paths=n_paths,
        seed=seed,
        correlation_override=0.35,
    )

    return {
        "basel_irb": basel_irb,
        "ifrs9_multi_scenario": ifrs9_ecl,
        "credit_var_scenarios": {
            "base_case": cvar_base,
            "moderate_stress": cvar_mod,
            "severe_stress": cvar_sev,
            "moderate_stress_crisis_corr_35": cvar_crisis_corr,
        },
    }
