# Testing a Momentum Factor on Indian Equities After Transaction Costs

**Author: Sparsh Kumar**  
Unpublished research · Frozen analysis: 19 December 2026

This repository implements an exploratory cross-sectional momentum study on Indian equities, including monthly portfolio formation, transaction-cost sensitivity, and robustness tests. The retrospective constituent universe prevents an unbiased investability claim.

## Repository structure

| File | Purpose |
| --- | --- |
| `01_fetch_and_clean.py` | Acquire, clean, and audit daily and monthly data. |
| `02_backtest.py` | Form lagged portfolios, calculate returns and costs, and generate Tables 1–2 and Figures 1–2. |
| `03_robustness.py` | Evaluate subperiods, regimes, weighting, and cost decay; generate Table 3 and Figure 3. |
| `04_build_paper.py` | Build the frozen-edition manuscript. |
| `05_audit.py` | Independently reconcile data, portfolio weights, results, and manuscript. |
| `requirements.txt` | Dependency versions used for the frozen run. |
| `.gitignore` | Exclude local environments, data, and generated outputs. |

## Setup

Use Python 3.12 in a virtual environment:

```bash
python -m pip install -r requirements.txt
```

Obtain the official [NIFTY 200 constituent list](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-200) and save it as `ind_nifty200list.csv`. Record its observation date. The private research archive contains the original constituent snapshot and frozen data.

## Reproduction

Run from the project directory with new or empty output directories:

```bash
python 01_fetch_and_clean.py --constituents-csv ind_nifty200list.csv --outdir data --workers 2 --attempts 3
python 02_backtest.py --accept-reviewed-audit
python 03_robustness.py
```

Inspect `data/data_audit.json` after acquisition. Exit code 2 (`review_required`) indicates unresolved data-quality flags; use `--accept-reviewed-audit` only after reviewing the disclosures. A failed acquisition is not a valid dataset. Resumable downloads use `.download_cache/`; for a fresh retrieval vintage, choose a new `--cache-dir`.

To reproduce the reported numbers exactly, use the frozen `data/` files from the private archive and run stages 2–3 with a new `results/` directory. Fresh Yahoo Finance downloads may yield a different vintage. You may supply an official NIFTY 500 total-return benchmark with `--benchmark-tri-csv path/to/tri.csv`; this changes the analysis and requires a new manuscript review.

## Methodology

- **Period:** Daily observations from 1 January 2015 through 18 December 2026; monthly analysis excludes incomplete December 2026. Adjusted prices use the installed yfinance auto-adjust transformation; volume is not imputed.
- **Cleaning:** Causal forward fill of at most five observed sessions; flag adjacent observed daily returns exceeding 40% in absolute value without automatic repair. The private archive includes `data_quality_review.csv`.
- **Liquidity:** A 60-session median of vendor close multiplied by reported volume, at least INR 50 million (5 crore), with 60 valid observations.
- **Momentum and timing:** `prices_m.shift(1).pct_change(12, fill_method=None)`; alphabetical tie-breaks; portfolio weights formed at month-end and applied to the following monthly return with `w_target.shift(1)`.
- **Portfolios:** Equal-weight top quintile; hypothetical +100% winners/−100% losers; volatility-scaled score; inverse-volatility top quintile; membership buffer (enter top 10%, retain through top 40%, exit otherwise).
- **Costs:** 0, 10, 25, 50, 75, and 100 bps per unit one-way target-to-target turnover (half L1 weight change). Zero risk-free rate and cash return; no drift correction or terminal liquidation. Newey–West inference uses three Bartlett lags. Missing held returns are not imputed.
- **Regimes:** Ex-post descriptive categories; nonconsecutive selected months have no path-dependent CAGR, drawdown, or HAC statistic.

## Outputs and verification

`data/` contains adjusted and vendor-close panels, volume, benchmark, monthly prices and returns, the constituent snapshot, and the hashed acquisition audit. `results/` contains Tables 1–3, Figures 1–3 (300 DPI), portfolio weights, monthly returns, cost and break-even results, event attribution, and audit manifests.

For the exact frozen edition only:

```bash
python 04_build_paper.py
python 05_audit.py
```

The manuscript builder rejects a different Stage 1 vintage or changed result CSVs before writing the frozen-edition paper. It produces Markdown, PDF, and audit metadata; pass `--save-draft-sections` if intermediate section drafts are needed. Correspondence details can be supplied privately with `--author-email`, `--author-phone`, or the corresponding `MOMENTUM_AUTHOR_EMAIL` and `MOMENTUM_AUTHOR_PHONE` environment variables.

The numerical audit independently checks monthly sampling, liquidity eligibility, momentum ranks, buffer membership, weights, execution lag, returns, turnover, cost debits, performance statistics, and manuscript table cells. Scripts 01 and 02 include offline software tests via `--self-test`. Stage 3 verifies input lineage before writing outputs. Flagged-event attribution is a whole-month weighted contribution; repeated flags on the same security/month must not be summed as separate effects.

## Limitations and data policy

The contemporary constituent snapshot introduces survivorship and membership look-ahead bias despite lagged execution. The default NIFTY 500 benchmark is a price index, not a total-return index. Corporate-action discontinuities and differences between fresh vendor prices and frozen prices require external reconciliation. The traded-value proxy is not exchange-verified. Modeled transaction costs are assumptions; hypothetical short positions omit borrow and financing fees. Numerical reproducibility does not establish economic accuracy.

The source repository intentionally excludes downloaded vendor data, the constituent snapshot, unpublished manuscript, and generated outputs. Retain the private frozen archive for exact replication and review data-distribution rights before sharing.
