# CreditPulse: Corporate Credit Stress-Testing & Market VaR Engine

CreditPulse is a Python risk analytics toolkit built on audited SEC EDGAR 10-K filings and 2019–2026 daily market data. It combines two workflows that wholesale banking and risk desks run side by side: borrower-level cash-flow stress testing with structural default modelling, and multi-asset portfolio Value at Risk (VaR), Expected Shortfall (CVaR), and backtesting.

Live interactive edition inside EquityLens: https://equitylens-portfolio-v01.pages.dev/credit-lab

## What the numbers actually show

Four analytical findings stand out from running the models on current filings and market history:

1. **Headline Net Debt/EBITDA can hide immediate debt-service weakness.** Intel (`INTC`, FY2025 10-K) reports $46.6B of total debt against $37.4B of cash and short-term investments, which produces a modest 1.07x Net Debt/EBITDA ratio. Once $2.3B of cash taxes and $6.3B of maintenance capex are deducted from $8.5B of EBITDA, base-case CFADS turns slightly negative (-$98M, DSCR -0.03x) because GAAP operating income is already negative (-$2.2B) while fab investment consumes cash.
2. **Operating leverage turns a -20% revenue decline into a covenant breach for thin-margin and heavily levered borrowers.** Delta Air Lines (`DAL`, FY2025) passes base-case banking covenants at 1.09x Net Debt/EBITDA and 1.48x DSCR. With fixed operating costs near 48% of cash OpEx, a -20% revenue shock combined with +200 bps refinancing stress reduces EBITDA by 84% ($8.27B to $1.32B) and pushes DSCR to -1.05x. Oracle (`ORCL`, FY2026) carries $129.5B of total debt tied to AI data-center buildout; it absorbs a standalone +200 bps rate shock (1.52x DSCR), but a simultaneous -20% revenue contraction raises Net Debt/EBITDA from 3.46x to 5.23x and pushes DSCR below 1.0x to 0.94x. Microsoft (`MSFT`, FY2026) remains net cash and stays above 5.2x DSCR even under a -40% revenue collapse.
3. **Accounting Z-scores and structural Merton models disagree on deferred-revenue and buyback-heavy balance sheets.** Delta's negative working capital reflects prepaid ticket liabilities rather than illiquidity, and Oracle's negative retained earnings reflect cumulative share repurchases. Both pull book-oriented Altman scores down even while equity markets imply healthy base-case Merton Distance-to-Default (6.11 sigma for DAL, 3.14 sigma for ORCL). Reading structural market signals alongside cash-flow spreading avoids over-reliance on any single indicator.
4. **Normal parametric VaR failed during the 2022 rate shock because equity-bond diversification broke.** On a $10M APAC/US multi-asset portfolio (`SPY` 25%, `QQQ` 15%, `EWH` 10%, `EWS` 10%, `TLT` 20%, `LQD` 10%, `GLD` 10%) over 1,997 trading days (2019-01-03 to 2026-12-11), realized returns show excess kurtosis of 9.29. One-day 99% Historical CVaR is 3.10% ($309,890), compared with 1.77% ($176,510) for 99% Parametric Normal VaR. During the 2022 Fed tightening cycle, rolling 250-day 99% Parametric VaR recorded 15 exceptions in 251 days against 2.5 expected (Kupiec LR = 29.29, p < 0.0001, Basel Red Zone). Between January 3 and October 21, 2022, the portfolio fell 24.22% (-$2.42M), with long-duration Treasuries (`TLT`, -36.1%, -$762K contribution) posting the single largest dollar loss as `SPY`-`TLT` correlation flipped from -0.41 (2019-2021) to +0.09 (2022).

## Visual outputs

### Corporate credit spreading and covenant stress
![Corporate credit stress test](outputs/charts/01_corporate_credit_stress.png)

### Structural Merton Distance-to-Default and Expected Loss
![Merton DD and Expected Loss](outputs/charts/02_merton_dd_expected_loss.png)

### Multi-asset return tail distribution (99% VaR vs. CVaR)
![Market VaR distribution](outputs/charts/03_market_var_distribution.png)

### Rolling 250-day Kupiec POF backtest and 2022 Fed rate-shock replay
![Kupiec backtest and 2022 replay](outputs/charts/04_kupiec_backtest_and_2022_replay.png)

## Quantitative methodology

### Module 1: Corporate credit stress testing and Expected Loss (`src/creditpulse/credit/`)

- **Audited SEC ingestion (`sec_loader.py`):** Pulls SEC EDGAR XBRL CompanyFacts for `INTC` (FY2025), `ORCL` (FY2026), `DAL` (FY2025), and `MSFT` (FY2026), reconciling issuer-specific debt, interest, capex, and 12-month principal maturity tags directly against filed 10-K statements.
- **Cash-flow spreading (`spreading.py`):** Computes `CFADS = EBITDA - Cash Taxes - Maintenance CapEx - Delta Working Capital`, `ICR = EBITDA / Interest`, `Net Debt / EBITDA`, and `DSCR = CFADS / (Interest + Scheduled Principal Due)`. Bank covenant redlines flag `ICR < 3.0x`, `Net Debt / EBITDA > 4.0x`, and `DSCR < 1.20x` (critical shortfall below `1.00x`).
- **Downside stress transmission (`stress.py`):** Applies operating leverage so fixed cash operating costs remain rigid while variable costs scale with `-20%` and `-40%` revenue shocks. Interest-rate shocks (`+200 bps`) reprice the exposed floating-rate and near-term refinancing debt slice, and cash taxes adjust continuously with stressed EBT (floored at zero on losses, with conservative revenue scaling when base consolidated EBT is already negative).
- **Default probability and Expected Loss (`default_models.py`):**
  - Solves the two-equation Black-Scholes-Merton structural system in log-space via `scipy.optimize.root` to recover implied asset value $V_A$, asset volatility $\sigma_A$, and 1-year Distance-to-Default $DD$ relative to the KMV default point ($D = \text{ST Debt} + 0.5 \times \text{LT Debt}$).
  - Computes public-company Altman Z-scores mapped to S&P empirical 1-year default curves, blends structural and fundamental PD signals with a DSCR shortfall surcharge, and calculates `EL = PD * LGD * EAD` on an illustrative $500M credit facility with Basel downturn LGD add-ons (+5% moderate stress, +10% severe stress) and IFRS 9 Stage 1/2/3 migration logic.

### Module 2: Market risk VaR, CVaR, Kupiec POF, and stress replay (`src/creditpulse/market/`)

- **Three VaR and CVaR engines (`var_engine.py`):** Calculates 1-day and 10-day ($\sqrt{10}$) 95% and 99% VaR and Expected Shortfall using Historical Simulation, Parametric Variance-Covariance, 10,000-path correlated Normal Monte Carlo (Cholesky factorization of the empirical covariance matrix, `seed=42`), and a fat-tail Student-t ($\nu=5$) Monte Carlo benchmark, plus Euler risk contributions per asset.
- **Out-of-sample validation (`backtest.py`):** Runs a strict look-ahead-free 250-day rolling backtest across 1,747 trading days (2020-2026) and evaluates exceedance counts with the Kupiec Proportion of Failures likelihood-ratio test ($LR_{POF} \sim \chi^2_1$) and Basel 99% traffic-light zones.
- **Historical stress replay (`stress_replay.py`):** Replays the 2022 Fed rate-shock drawdown (`2022-01-03` to `2022-10-21`) and the 2020 COVID-19 liquidity shock (`2020-02-19` to `2020-03-23`), decomposing compounded dollar P&L by asset and tracking the 126-day rolling `SPY`-`TLT` correlation shift.

## Repository structure

```text
CreditPulse/
├── data/processed/            # Frozen audited SEC 10-K financials & 2019-2026 daily ETF prices
├── outputs/
│   ├── charts/                # Four publication-grade PNG figures
│   └── reports/               # SHA-256 verified JSON snapshot powering EquityLens /credit-lab
├── scripts/
│   ├── fetch_sec_financials.py
│   ├── fetch_market_data.py
│   ├── run_credit_spreading.py
│   └── run_all.py
├── src/creditpulse/
│   ├── credit/                # spreading.py, stress.py, default_models.py
│   ├── market/                # var_engine.py, backtest.py, stress_replay.py
│   ├── data/                  # sec_loader.py, market_loader.py
│   └── viz/                   # charts.py
└── tests/                     # pytest unit verification (BSM residuals, VaR/CVaR, Kupiec POF)
```

## Reproducing locally

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run unit tests
.venv/bin/pytest -v

# Re-run full deterministic pipeline (regenerates charts and SHA-256 snapshot)
.venv/bin/python scripts/run_all.py
```

## Scope and limitations

- Corporate credit outputs use consolidated annual 10-K filings and stylized capital-structure parameters (floating/refinancing ratios, sector maintenance-capex ratios, and a $500M illustrative facility EAD). Real credit underwriting requires debt-footnote covenant schedules, revolver availability, and legal-entity subordination analysis.
- Merton Distance-to-Default relies on observed equity volatility, which can understate credit risk during equity valuation bubbles and overstate risk during temporary market selloffs.
- Market VaR uses USD-listed ETFs (`EWH`, `EWS`, `SPY`, `QQQ`, `TLT`, `LQD`, `GLD`) to eliminate cross-exchange holiday misalignment; unhedged local-currency FX exposures would require explicit FX risk factors.

## Author

Yuqi Qiu | MSc Political Economy of Late Development, LSE | BSc Political Economy, KCL  
Independent financial research and quantitative risk portfolio: https://equitylens-portfolio-v01.pages.dev/
