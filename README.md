# Testing a Momentum Factor on Indian Equities After Transaction Costs

**Author: Sparsh Kumar**

Unpublished empirical-research pipeline. Frozen analysis dated 19 December 2026. **Exploratory, not an unbiased investable factor test.** Source code, exact data vintage, manuscript, and audit are supplied in the private research archive.

## Setup

Use Python 3.12 in a virtual environment. Install dependencies with `python -m pip install -r requirements.txt`. Internet access to Yahoo Finance is needed for fresh acquisition. Obtain the official NIFTY 200 constituent CSV from https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-200 and save it as `ind_nifty200list.csv` (the frozen snapshot is supplied in the private archive). Preserve the observation date; contemporary membership must not be represented as historical membership.

## Three-command reproduction

Run from the project directory, with new/empty `data/` and `results/` directories:

```bash
python 01_fetch_and_clean.py --constituents-csv ind_nifty200list.csv --outdir data --workers 2 --attempts 3
python 02_backtest.py --accept-reviewed-audit
python 03_robustness.py
```

**Checkpoint between commands 1 and 2:** inspect `data/data_audit.json`. Status `review_required` (exit code 2) means prices exist but flagged issues need review, not a clean acquisition. The acceptance flag is an explicit research decision to proceed with disclosed source limitations; do not use it blindly. A failed download/run must not be treated as evidence. The downloader uses resumable per-symbol checkpoints in `.download_cache/`; a retry must use an empty output directory. For a wholly new acquisition, choose a new cache directory with `--cache-dir` rather than combining checkpoints from different retrieval vintages. The downloaded vintage can change as Yahoo revises historical series. Use the private frozen `data/` files instead of rerunning acquisition to reproduce the exact reported estimates, and run steps 2 and 3 with a new `results/` directory.

If you have an official NIFTY 500 total-return index daily CSV, pass `--benchmark-tri-csv path/to/tri.csv` in step 1. That constitutes a different research vintage; recompute all metrics and do not reuse this manuscript's numbers.

## Methods

- Daily acquisition: 2015-01-01 through 2026-12-18 inclusive; final complete calendar month November 2026. Vendor adjusted closes use the installed yfinance auto-adjust transformation, independently checked against `auto_adjust=True`; reported volume is not filled.
- Five-session causal price forward fill, adjacent-observed return flags above 40% absolute, no silent deletion or invented adjustment. The supplementary `data_quality_review.csv` records contextual review of the frozen flags.
- Liquidity proxy: 60-session median vendor close times volume at least INR 50,000,000. Momentum is `prices_m.shift(1).pct_change(12, fill_method=None)`. Rank ties alphabetically; form at month-end and use `w_exec = w_target.shift(1)` for the next monthly return.
- Baseline equal-weight top quintile; long-short +100% winners and -100% losers; volatility-scaled score; inverse-volatility weighted top quintile; buffer enters top 10%, retains existing members through top 40% (top 25% hold, 25–40% neutral), exits otherwise, equal-weights each target.
- Costs: 0, 10, 25, 50, 75 and 100 bps per unit one-way turnover (half L1 target-weight change). Zero risk-free rate, zero cash return, no drift correction or terminal liquidation. Newey–West three-lag Bartlett HAC. No missing held-return imputation.
- Regime classification is ex post and descriptive. Nonconsecutive selected months have no path-dependent CAGR/drawdown or HAC statistic.

## Outputs

`data/`: adjusted and vendor-close daily panels, volume, traded-value proxy, benchmark, monthly prices and returns, exact constituent snapshot, and hashed audit. `results/`: numbered table CSVs, numbered 300-DPI figures, break-even costs, target and execution weights, monthly gross/net returns, event attribution, and hashes.

Optional frozen-edition manuscript and numerical reconciliation (requires the exact frozen data and results; PDF fonts are bundled with Matplotlib):

```bash
python 04_build_paper.py
python 05_audit.py
```

The manuscript builder uses exact CSV data for its numerical claims and builds two draft passes, Markdown and PDF. It refuses a different Stage 1 audit or a changed result CSV, so a new universe, TRI or research vintage cannot accidentally inherit the frozen paper’s data-specific prose. The audit independently checks hashes, monthly price sampling, liquidity eligibility, momentum ranks, buffer membership, weights, timing, attribution, cost debits, performance statistics, table cells, break-even roots, structural requirements and PDF readability. If using alternate directory names, pass `--data-dir`, `--results-dir`, and `--paper-dir` to scripts 04 and 05 (script 03 instead uses `--out-dir` for the results path).

The paper credits Sparsh Kumar in the title block and PDF author metadata. For a correspondence-ready private edition, supply the author's contact details with `--author-email` and `--author-phone`, or set `MOMENTUM_AUTHOR_EMAIL` and `MOMENTUM_AUTHOR_PHONE` before running script 04. These personal contact details are deliberately not hard-coded in the repository.

Stage 3 verifies the full Stage 1/2 lineage **before** writing robustness outputs. Event attribution reports the **whole-month** weighted contribution for each flagged event; multiple flags on the same security/month repeat that contribution and must not be summed as distinct return effects.

## Recheck and regression results

The frozen data were reused rather than overwritten. A Stage 1 rerun from all 200 retained symbol checkpoints reproduces every original Parquet panel exactly; its fresh independent Yahoo spot-check disagrees with the cached vintage and remains flagged for review. Do not treat this as evidence that live vendor prices are immutable. Scripts 01 and 02 pass their offline software self-tests; a fresh Stage 2/3 computation regenerates all three tables and break-even costs byte-for-byte, and the independent audit passes 1,912 numerical and structural checks. The manuscript figures, abstract and table values remain unchanged. The strengthened audit does not validate disputed corporate-action economic returns or resolve the historical universe bias.

If a different dataset yields a strategy active before the common launch date, Stage 2 now stops rather than silently omitting earlier positions and transaction costs. Establish a common launch/reset convention before analysing such a vintage.

## Limitations and distribution

The freeze uses present-day constituents, hence survivor and membership look-ahead bias persists even with causal execution weights. The default benchmark is a price index, not TRI. Corporate-action return discontinuities remain unresolved; the numerical audit does not validate economic shareholder returns. Cost scenarios are assumptions, not actual charges. The hypothetical long-short excludes borrow and financing; the proxy is not separately verified NSE traded value. See the manuscript and red-team report. Reconcile these issues before describing results as unbiased or executable.

Do not publish vendor price/volume files, the constituent snapshot, or unpublished manuscript without reviewing data-distribution rights and author preferences. The Git-ready source bundle intentionally excludes raw data and manuscript. Keep the private frozen archive securely for exact reproduction.
