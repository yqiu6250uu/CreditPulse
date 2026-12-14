# CreditPulse: Wholesale Credit Risk, IFRS 9 ECL, Basel III IRB & Market VaR Engine

CreditPulse is a Python quantitative risk analytics toolkit built on audited SEC EDGAR 10-K filings (8 cross-sector corporate borrowers representing an illustrative $4.0B wholesale loan book) and 2019–2026 daily market data. It connects three workflows run by wholesale banking credit and enterprise risk teams: borrower-level cash-flow spreading and structural default modelling, portfolio-level credit capital and IFRS 9 provisioning (Vasicek Gaussian copula Credit VaR, Euler risk attribution, Basel III IRB RWA), and multi-asset market VaR backtesting under macro rate shocks.

Live interactive edition inside EquityLens: https://equitylens-portfolio-v01.pages.dev/credit-lab

## Key empirical findings

1. **Headline Net Debt/EBITDA hides immediate cash-flow fragility.** Intel (`INTC`, FY2025) reports $46.6B of total debt against $37.4B of cash and short-term investments (1.07x Net Debt/EBITDA), yet base-case CFADS turns negative (-$98M, DSCR -0.03x) once $2.3B of cash taxes and $6.3B of maintenance capex are deducted from $8.5B of EBITDA. Boeing (`BA`, FY2025) posts a 0.29x base-case DSCR as $6.2B of EBITDA faces $2.8B in interest and $8.4B in next-12-month debt maturities.
2. **Operating leverage drives abrupt covenant breaches under a -20% revenue and +200 bps rate shock.** Oracle (`ORCL`, FY2026, $129.5B debt) absorbs a standalone +200 bps shock (1.52x DSCR) but drops to 0.94x DSCR and 5.23x Net Debt/EBITDA when revenue contracts 20%. Delta (`DAL`, FY2025) flips from 1.48x to -1.05x DSCR, and AT&T (`T`, FY2025, $158.2B debt) compresses from 1.15x to 0.45x DSCR. Microsoft (`MSFT`, 8.71x stressed DSCR) and Exxon Mobil (`XOM`, 1.12x stressed DSCR) retain positive debt coverage throughout moderate stress.
3. **Single-name concentration forces economic capital well above Basel III IRB Pillar 1.** In a 50,000-path Vasicek one-factor Gaussian copula simulation with Basel CRE31 asset correlations $R(PD)$ and systematic wrong-way downturn LGD, moderate-stress portfolio Expected Loss is $123.1M, 99.0% Credit VaR is $893M, and 99.9% Credit VaR reaches $1,365M (99.9% Credit ES $1,558M). Implied economic capital ($1,242M UL) exceeds the infinitely granular Basel III IRB Pillar 1 capital charge ($453M) by +$789M (rising to +$1,299M under crisis correlation $\rho = 0.35$). Euler decomposition shows five stressed borrowers (`INTC` 22.1%, `BA` 17.9%, `ORCL` 16.9%, `T` 16.4%, `DAL` 15.6%) generate 88.9% of 99% tail Expected Shortfall from 62.5% of book exposure.
4. **IFRS 9 Stage 2 migration creates a +152% provision cliff, while Basel III IRB RWA is sharply procyclical.** Across weighted macro regimes (50% Base, 20% Rate Shock, 20% Moderate, 10% Severe over a 3-year lifetime horizon), SICR Stage 1-to-Stage 2/3 transitions raise probability-weighted ECL from $71.8M (12-month baseline) to $180.9M (+$109.1M cliff effect, 452 bps of EAD). Portfolio Basel III IRB RWA rises from $3,410M (85.2% average risk weight) in Base Case to $5,664M (+66.1%) in Moderate Stress and $8,647M (+153.6%) in Severe Stress.
5. **The same rate-shock regime breaks trading-book Normal VaR.** On a $10M APAC/US multi-asset portfolio (`SPY`, `QQQ`, `EWH`, `EWS`, `TLT`, `LQD`, `GLD`) over 1,997 trading days (2019–2026, excess kurtosis 9.29), 99% Historical CVaR is 3.10% ($309,890) versus 1.77% ($176,510) for Normal Parametric VaR. During the 2022 Fed tightening cycle, rolling 250-day 99% Parametric VaR logged 15 exceptions in 251 days against 2.5 expected (Kupiec LR = 29.29, p < 0.0001, Basel Red Zone) as `SPY`-`TLT` correlation flipped from -0.41 to +0.09 and the portfolio drew down 24.22% (-$2.42M).

## Visual outputs

### Corporate credit spreading and covenant stress (8 SEC 10-K borrowers)
![Corporate credit stress test](outputs/charts/01_corporate_credit_stress.png)

### Structural Merton Distance-to-Default and single-facility Expected Loss
![Merton DD and Expected Loss](outputs/charts/02_merton_dd_expected_loss.png)

### 50,000-path Vasicek copula Credit VaR and Euler concentration decomposition
![Portfolio Credit VaR and concentration](outputs/charts/05_portfolio_credit_var_and_concentration.png)

### IFRS 9 multi-scenario ECL cliff effect and Basel III IRB RWA procyclicality
![IFRS 9 ECL and Basel III IRB RWA](outputs/charts/06_ifrs9_ecl_and_basel_rwa.png)

### Trading-book return tail distribution and 2022 rate-shock Kupiec backtest
![Market VaR distribution](outputs/charts/03_market_var_distribution.png)
![Kupiec backtest and 2022 replay](outputs/charts/04_kupiec_backtest_and_2022_replay.png)

## Quantitative methodology

### Module 1: Borrower credit spreading and structural default (`src/creditpulse/credit/`)

- **Audited SEC EDGAR ingestion (`sec_loader.py`):** Pulls SEC EDGAR XBRL CompanyFacts for 8 cross-sector corporates (`INTC`, `ORCL`, `DAL`, `MSFT`, `BA`, `T`, `XOM`, `WMT`), selecting the latest FY2025/FY2026 10-K tags with full provenance and reconciling next-12-month debt maturities, interest, D&A, and cash taxes.
- **Cash-flow spreading and stress (`spreading.py`, `stress.py`):** Computes `CFADS = EBITDA - Cash Taxes - Maintenance CapEx - Delta Working Capital`, `ICR`, `Net Debt / EBITDA`, and `DSCR` under fixed-cost operating leverage shocks (-20% and -40% revenue) and exposed-debt rate repricing (+200 bps).
- **Structural Merton DD and Altman Z (`default_models.py`):** Solves the two-equation Black-Scholes-Merton system in log-space via `scipy.optimize.root` to recover asset value $V_A$, asset volatility $\sigma_A$, and KMV Distance-to-Default relative to $D = \text{ST Debt} + 0.5 \times \text{LT Debt}$, blended with S&P-calibrated Altman Z/Z-Public scores and downturn LGD add-ons (+5% moderate, +10% severe).

### Module 2: Portfolio Credit VaR, IFRS 9 ECL & Basel III IRB (`src/creditpulse/credit/portfolio_credit.py`)

- **Basel III Corporate IRB (BCBS CRE31.5):** Computes PD-dependent asset correlation $R(PD) \in [0.12, 0.24]$, maturity adjustment ($M = 2.5$ years), 5 bps PD floor, capital charge $K$, Risk-Weighted Assets ($RWA = 12.5 \times K \times EAD$), and Pillar 1 capital across all four macro regimes.
- **IFRS 9 probability-weighted ECL:** Evaluates 12-month ECL (Stage 1) versus survival-adjusted 3-year cumulative Lifetime ECL (Stage 2/3 after SICR breach) discounted at effective interest rate across weighted macro scenarios (50% / 20% / 20% / 10%) to isolate the accounting provision cliff effect.
- **50,000-path Vasicek one-factor Gaussian copula Monte Carlo:** Simulates correlated defaults ($Z_i = \sqrt{R_i}Y + \sqrt{1-R_i}\varepsilon_i$) paired with systematic wrong-way probit-normal LGD ($\mathbb{E}[\text{LGD}_i] = \mu_{\text{LGD},i}$ unconditionally, rising when systematic factor $Y < 0$). Computes 95%/99%/99.9% Credit VaR, Credit Expected Shortfall, Basel ASRF concentration add-on, and exact additive Euler tail risk contributions ($\mathbb{E}[L_i \mid L_{\text{port}} \ge \text{VaR}_{99}]$).

### Module 3: Multi-asset market VaR, Kupiec POF & stress replay (`src/creditpulse/market/`)

- **VaR/CVaR engines (`var_engine.py`):** Computes 1-day and 10-day 95%/99% Historical, Parametric Normal, 10,000-path Cholesky Normal Monte Carlo, and Student-t ($\nu=5$) Monte Carlo VaR and Expected Shortfall with Euler asset contributions.
- **Validation and replay (`backtest.py`, `stress_replay.py`):** Runs a look-ahead-free 250-day rolling backtest across 1,747 days with Kupiec POF likelihood-ratio testing ($LR_{POF} \sim \chi^2_1$), Basel traffic-light zones, and 2022 Fed rate-shock and 2020 COVID-19 P&L attribution.

## Repository structure

```text
CreditPulse/
├── data/processed/            # Frozen audited SEC 10-K financials (8 issuers) & 2019-2026 ETF prices
├── outputs/
│   ├── charts/                # Six publication-grade PNG figures
│   └── reports/               # SHA-256 verified v2.0 JSON snapshot
├── scripts/
│   ├── fetch_sec_financials.py
│   ├── fetch_market_data.py
│   ├── run_credit_spreading.py
│   └── run_all.py
├── src/creditpulse/
│   ├── credit/                # spreading.py, stress.py, default_models.py, portfolio_credit.py
│   ├── market/                # var_engine.py, backtest.py, stress_replay.py
│   ├── data/                  # sec_loader.py, market_loader.py
│   └── viz/                   # charts.py
└── tests/                     # 11 pytest unit tests (spreading, Merton, Basel IRB, IFRS 9, Vasicek, Kupiec)
```

## Reproducing locally

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run full unit test suite (11 tests)
.venv/bin/pytest -v

# Re-run deterministic pipeline (regenerates all 6 charts and SHA-256 snapshot)
.venv/bin/python scripts/run_all.py
```

## Scope and limitations

- Borrower spreading uses consolidated annual 10-K filings and stylized facility parameters ($500M uniform EAD per borrower, sector fixed-cost shares, and stylized debt-repricing slices). Live credit underwriting requires debt-footnote maturity ladders, revolver undrawn commitments, and subsidiary structural subordination analysis.
- Single-factor Gaussian copula models capture average systematic correlation but can understate joint tail dependence compared with Student-t copulas; the crisis-correlation stress run ($\rho = 0.35$) provides a transparent sensitivity bound.
- Market VaR uses USD-listed ETFs (`EWH`, `EWS`, `SPY`, `QQQ`, `TLT`, `LQD`, `GLD`) to eliminate cross-exchange holiday gaps; unhedged local-currency books require explicit FX risk factors.

## Author

Yuqi Qiu | MSc Political Economy of Late Development, LSE | BSc Political Economy, KCL  
Portfolio & Research Hub: https://equitylens-portfolio-v01.pages.dev/
