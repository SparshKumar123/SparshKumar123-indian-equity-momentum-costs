#!/usr/bin/env python3
"""Stage 1 — fetch and audit an Indian-equity momentum research panel.

No empirical values are hard-coded. The default constituent snapshot is NOT a
point-in-time historical universe. It is appropriate only for an explicitly
survivorship-biased exploratory backtest. See README.md for the data contract.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import logging
import os
import platform
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2015-01-01")
CUTOFF = pd.Timestamp("2026-12-18")
END_EXCLUSIVE = CUTOFF + pd.Timedelta(days=1)
BENCHMARK_SYMBOL = "^CRSLDX"
BENCHMARK_COLUMN = "BENCHMARK"
UNIVERSE_SIZE = {"nifty200": 200, "nifty500": 500}
FILL_LIMIT = 5
EXTREME_THRESHOLD = 0.40

CONSTITUENT_URLS = {
    u: [
        f"https://www.niftyindices.com/IndexConstituent/ind_{u}list.csv",
        f"https://archives.nseindia.com/content/indices/ind_{u}list.csv",
        f"https://www.nseindia.com/content/indices/ind_{u}list.csv",
    ]
    for u in UNIVERSE_SIZE
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def date_string(x) -> str | None:
    return None if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def json_write(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def canonical_col(s: str) -> str:
    return "".join(c.lower() for c in str(s) if c.isalnum())


def index_normalize(obj: pd.DataFrame | pd.Series):
    obj = obj.copy()
    idx = pd.DatetimeIndex(obj.index)
    if idx.tz is not None:
        # Yahoo daily dates represent local exchange dates; preserve wall date.
        idx = idx.tz_localize(None)
    obj.index = idx.normalize()
    obj.index.name = "date"
    if obj.index.has_duplicates:
        raise ValueError("Duplicate exchange dates; inspect source before proceeding.")
    return obj.sort_index().loc[START:CUTOFF]


def parse_constituents(content: bytes) -> list[str]:
    frame = pd.read_csv(io.BytesIO(content), dtype=str, encoding="utf-8-sig")
    matches = [c for c in frame if canonical_col(c) in {"symbol", "ticker"}]
    if len(matches) != 1:
        raise ValueError("Constituents CSV must contain exactly one Symbol or Ticker column.")
    raw = frame[matches[0]]
    if raw.isna().any() or raw.str.strip().eq("").any():
        raise ValueError("Constituents CSV contains a blank symbol.")
    symbols = raw.str.strip().str.upper()
    symbols = symbols.map(lambda s: s if s.endswith(".NS") else s + ".NS")
    if symbols.duplicated().any():
        raise ValueError("Duplicate ticker(s) in constituents CSV.")
    if not symbols.str.fullmatch(r"[A-Z0-9&_.\-]+\.NS").all():
        raise ValueError("Unexpected symbol characters; inspect CSV.")
    return sorted(symbols.tolist())


def get_constituents(args, audit: dict, requests) -> tuple[list[str], bytes]:
    if args.constituents_csv:
        path = Path(args.constituents_csv)
        content = path.read_bytes()
        tickers = parse_constituents(content)
        source = str(path.resolve())
    else:
        headers = {"User-Agent": "Mozilla/5.0 (research reproducibility script)",
                   "Accept": "text/csv,*/*;q=0.8"}
        errors = []
        for url in CONSTITUENT_URLS[args.universe]:
            try:
                response = requests.get(url, headers=headers, timeout=20)
                response.raise_for_status()
                candidate = parse_constituents(response.content)
                # Reject HTML/corrupt/incorrect universe rather than guessing.
                if len(candidate) != UNIVERSE_SIZE[args.universe] and not args.allow_universe_count_mismatch:
                    raise ValueError(f"Expected {UNIVERSE_SIZE[args.universe]} symbols; found {len(candidate)}.")
                content, tickers, source = response.content, candidate, url
                break
            except Exception as exc:
                errors.append({"url": url, "error": f"{type(exc).__name__}: {exc}"})
        else:
            audit["constituent_download_errors"] = errors
            raise RuntimeError("Could not retrieve a valid constituent CSV. Download the official list and pass --constituents-csv.")
        audit["constituent_download_errors"] = errors

    audit["constituent_snapshot"] = {
        "source": source,
        "source_file_sha256": sha256_bytes(content),
        "retrieved_or_read_at_utc": utc_now(),
        "as_of_date_user_supplied": args.constituents_as_of,
        "historical_membership_available": False,
        "limitation": (
            "A single constituent snapshot selects the entire historical sample. "
            "It creates survivorship and retrospective membership-selection bias. "
            "Lagging portfolio weights cannot remove that universe bias. "
            "No claim of a fully point-in-time investable backtest is justified."
        ),
    }
    audit["requested_ticker_count"] = len(tickers)
    audit["requested_tickers"] = tickers
    if len(tickers) != UNIVERSE_SIZE[args.universe]:
        if not args.allow_universe_count_mismatch:
            raise ValueError(f"Expected {UNIVERSE_SIZE[args.universe]} symbols; got {len(tickers)}.")
        audit["review_reasons"].append("Constituent count differs from nominal index size (explicit override).")
    if not tickers:
        raise ValueError("Empty constituent universe.")
    return tickers, content


def extract_field(frame: pd.DataFrame, field: str, symbols: list[str]) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=symbols, dtype=float)
    if isinstance(frame.columns, pd.MultiIndex):
        matches = [i for i in range(frame.columns.nlevels) if field in frame.columns.get_level_values(i)]
        if len(matches) != 1:
            return pd.DataFrame(index=frame.index, columns=symbols, dtype=float)
        result = frame.xs(field, axis=1, level=matches[0], drop_level=True)
        if isinstance(result, pd.Series):
            result = result.to_frame()
        if isinstance(result.columns, pd.MultiIndex):
            raise ValueError("Unexpected Yahoo Finance column structure.")
    elif len(symbols) == 1 and field in frame.columns:
        result = frame[[field]].rename(columns={field: symbols[0]})
    else:
        return pd.DataFrame(index=frame.index, columns=symbols, dtype=float)
    result.columns = result.columns.astype(str).str.upper()
    return index_normalize(result.reindex(columns=symbols).apply(pd.to_numeric, errors="coerce"))


class YahooLogCapture(logging.Handler):
    def __init__(self, destination: list):
        super().__init__(logging.WARNING)
        self.destination = destination

    def emit(self, record):
        self.destination.append(record.getMessage())


def yf_download_fields(yf, symbols, fields, auto_adjust, args, audit):
    """Batched downloads, retry only tickers with absent required fields."""
    accumulated = {field: pd.DataFrame(columns=symbols, dtype=float) for field in fields}
    attempts = audit.setdefault("yahoo_download_attempts", [])

    def fetch(group, attempt):
        details = {"tickers": group, "auto_adjust": auto_adjust, "attempt": attempt,
                   "started_at_utc": utc_now()}
        try:
            frame = yf.download(
                group, start=START.strftime("%Y-%m-%d"), end=END_EXCLUSIVE.strftime("%Y-%m-%d"),
                interval="1d", auto_adjust=auto_adjust, back_adjust=False, repair=False,
                actions=False, keepna=True, group_by="column", multi_level_index=True,
                threads=min(args.batch_size, 4) if len(group) > 1 else False,
                progress=False, timeout=20,
            )
            result = {field: extract_field(frame, field, group) for field in fields}
            details["observations_by_field"] = {
                field: {k: int(v) for k, v in df.count().items()} for field, df in result.items()
            }
            details["outcome"] = "returned_data" if any(df.notna().any().any() for df in result.values()) else "empty"
            for field, df in result.items():
                # Prefer new non-missing observations while retaining prior data.
                accumulated[field] = df.combine_first(accumulated[field]).reindex(columns=symbols)
        except Exception as exc:
            details["outcome"] = "exception"
            details["error"] = f"{type(exc).__name__}: {exc}"
        details["finished_at_utc"] = utc_now()
        attempts.append(details)

    for off in range(0, len(symbols), args.batch_size):
        group = symbols[off:off+args.batch_size]
        print(f"Yahoo download: {len(group)} tickers, auto_adjust={auto_adjust}, batch {off // args.batch_size + 1}", flush=True)
        fetch(group, 1)
        time.sleep(args.pause_seconds)

    absent = [
        symbol for symbol in symbols
        if any(accumulated[field][symbol].notna().sum() == 0 for field in fields)
    ]
    if len(absent) == len(symbols) and len(symbols) > 1:
        raise RuntimeError("All symbols lack at least one required Yahoo field. Stop to avoid retrying the whole universe.")
    for symbol in absent:
        time.sleep(args.pause_seconds)
        fetch([symbol], 2)
    return {field: index_normalize(df) for field, df in accumulated.items()}


def fetch_equity_panel(yf, tickers, args, audit):
    """One vendor history request per ticker, resumable validated checkpoints.

    Yahoo's auto_adjust=True transformation renames Adj Close to Close (see
    yf.utils.auto_adjust). Fetch both columns once, then use that exact
    installed yfinance transformation so dividend-adjusted and vendor closes
    share an identical price vintage. An independent auto_adjust=True sample
    is checked against the locally transformed adjusted-close series.
    """
    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    fields = ["Close", "Volume", "UnadjustedClose"]
    errors = {}
    status = {}
    frames = {}
    started = utc_now()

    def key(s):
        return cache / (s + "_" + START.strftime("%Y%m%d") + "_" + CUTOFF.strftime("%Y%m%d") + "_yf" + yf.__version__ + ".parquet")

    def validate(frame):
        frame = index_normalize(frame)
        if not set(fields).issubset(frame.columns) or frame.empty:
            raise ValueError("Missing fields or empty ticker history")
        frame = frame[fields].apply(pd.to_numeric, errors="coerce")
        if any(not frame[c].notna().any() for c in fields):
            raise ValueError("A required field contains no observations")
        return frame

    def download(ticker):
        path = key(ticker)
        if path.exists():
            try:
                return validate(pd.read_parquet(path)), "checkpoint"
            except Exception:
                path.unlink()
        raw = yf.Ticker(ticker).history(
            start=START.strftime("%Y-%m-%d"), end=END_EXCLUSIVE.strftime("%Y-%m-%d"),
            interval="1d", auto_adjust=False, back_adjust=False, repair=False,
            actions=False, keepna=True, timeout=12, raise_errors=True)
        if raw.empty:
            raise RuntimeError("Yahoo returned an empty history")
        adjusted = yf.utils.auto_adjust(raw)
        f = validate(pd.DataFrame({"Close": adjusted["Close"], "Volume": adjusted["Volume"],
                                   "UnadjustedClose": raw["Close"]}))
        tmp = path.with_suffix(".tmp.parquet")
        f.to_parquet(tmp, engine="pyarrow", index=True)
        os.replace(tmp,path)
        return f, "download"

    remaining = list(tickers)
    for attempt in range(1, args.attempts + 1):
        if not remaining:
            break
        print(f"Equity acquisition attempt {attempt}: {len(remaining)} symbols, {args.workers} workers; completed checkpoints: {len(frames)}", flush=True)
        backlog = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download, t): t for t in remaining}
            for future in as_completed(futures):
                ticker = futures[future]
                try:
                    frame, origin = future.result()
                    frames[ticker] = frame
                    status[ticker] = {"origin": origin, "attempt": attempt,
                                      "observations": {k:int(v) for k,v in frame.count().items()},
                                      "checkpoint_sha256": sha256_file(key(ticker))}
                    errors.pop(ticker, None)
                except Exception as exc:
                    errors[ticker] = f"{type(exc).__name__}: {exc}"
                    backlog.append(ticker)
                if (len(frames)+len(backlog)) % 10 == 0:
                    print(f"  valid checkpoints: {len(frames)}/{len(tickers)}; unresolved this pass: {len(backlog)}", flush=True)
        remaining = backlog
        json_write(cache / "download_progress.json", {"started_at_utc":started,"updated_at_utc":utc_now(),
            "valid_checkpoint_tickers":sorted(frames),"failed_tickers":errors,"per_ticker_status":status})
        if remaining and attempt < args.attempts:
            time.sleep(20)
    audit["equity_download"] = {"started_at_utc":started,"finished_at_utc":utc_now(),
        "method":"One auto_adjust=False Yahoo history per symbol, followed by installed yfinance.utils.auto_adjust (the exact auto_adjust=True transformation).",
        "checkpoint_count":len(frames),"unresolved_tickers":errors,
        "per_ticker_status":status}
    if not frames:
        raise RuntimeError("No equity observations downloaded; stage cannot continue.")
    # Verify the adjusted output for one well-covered ticker against an
    # independent, explicit auto_adjust=True history request.
    verify = "RELIANCE.NS" if "RELIANCE.NS" in frames else sorted(frames)[0]
    try:
        direct = yf.Ticker(verify).history(start=START.strftime("%Y-%m-%d"),
            end=END_EXCLUSIVE.strftime("%Y-%m-%d"),interval="1d", auto_adjust=True,
            back_adjust=False,repair=False,actions=False,keepna=True,timeout=12,raise_errors=True)
        direct = index_normalize(direct)
        compared = pd.concat([frames[verify]["Close"].rename("local"),direct["Close"].rename("direct")],axis=1).dropna()
        equal = bool(len(compared) and np.allclose(compared["local"],compared["direct"],rtol=1e-10,atol=1e-8))
        delta=(compared["local"]-compared["direct"]).abs()
        relative=delta/compared["direct"].abs().replace(0,np.nan)
        audit["equity_download"]["auto_adjust_true_check"] = {
            "ticker":verify, "overlapping_observations":len(compared), "matches":equal,
            "max_absolute_difference":float(delta.max()) if len(delta) and np.isfinite(delta.max()) else None,
            "max_relative_difference":float(relative.max()) if len(relative) and np.isfinite(relative.max()) else None,
            "comparison_scope":"Separate Yahoo request may reflect vendor revisions; cached values are not overwritten."}
        if not equal:
            audit["review_reasons"].append("Explicit auto_adjust=True check disagrees; inspect price vintage.")
    except Exception as exc:
        audit["equity_download"]["auto_adjust_true_check"] = {"ticker":verify, "matches":None,"error":str(exc)}
        audit["review_reasons"].append("Could not independently check auto_adjust=True sample.")
    output = {}
    for field in fields:
        output[field] = pd.concat({t:f[field] for t,f in frames.items()},axis=1).sort_index().reindex(columns=tickers)
        output[field].index.name = "date"
    return output


def read_tri_csv(args, audit):
    path = Path(args.benchmark_tri_csv)
    raw = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    cols = {canonical_col(c): c for c in frame.columns}
    date_name = args.tri_date_col or cols.get("date")
    candidates = [cols[k] for k in ("totalreturnsindex", "totalreturnindex", "tri", "close", "indexvalue", "value") if k in cols]
    value_name = args.tri_value_col or (candidates[0] if len(candidates) == 1 else None)
    if date_name not in frame or value_name not in frame:
        raise ValueError("TRI CSV requires an unambiguous Date and TRI/Close/Index Value column; use --tri-date-col and --tri-value-col.")
    dates = frame[date_name].astype(str).str.strip()
    iso_mask = dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    parsed = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    parsed.loc[iso_mask] = pd.to_datetime(dates[iso_mask], format="%Y-%m-%d", errors="raise")
    parsed.loc[~iso_mask] = pd.to_datetime(dates[~iso_mask], format="mixed", dayfirst=True, errors="raise")
    values = pd.to_numeric(frame[value_name].astype(str).str.replace(",", "", regex=False), errors="raise")
    series = index_normalize(pd.Series(values.to_numpy(), index=pd.DatetimeIndex(parsed), name=BENCHMARK_COLUMN))
    audit["benchmark"] = {"source": str(path.resolve()), "sha256": sha256_bytes(raw),
                          "type": "user_supplied_NIFTY_500_TRI", "date_column": date_name,
                          "value_column": value_name,
                          "qualification": "TRI designation is based on the supplied file; verify against official index documentation."}
    return series, raw


def positive_prices(df):
    return df.where(np.isfinite(df) & df.gt(0))


def causal_fill(df):
    """Only past observed data can propagate; no backfill or cross-ticker fill."""
    return df.ffill(limit=FILL_LIMIT)


def missing_pct(frame):
    if frame.size == 0:
        return None
    return float(100.0 * frame.isna().to_numpy().sum() / frame.size)


def month_end_panel(df, start=START, cutoff=CUTOFF):
    # Select the final common observed exchange session, not each stock's
    # last non-NaN value (resample.last() defaults to skipping NaNs).
    month_labels = df.index.to_period("M").to_timestamp("M")
    keep = ~month_labels.duplicated(keep="last")
    result = df.loc[keep].copy()
    result.index = month_labels[keep]
    # Include only complete calendar months. An incomplete cutoff month is
    # intentionally excluded from the primary return panel.
    last_complete = cutoff if cutoff.is_month_end else cutoff - pd.offsets.MonthEnd(1)
    labels = pd.date_range(start=start + pd.offsets.MonthEnd(0), end=last_complete, freq="ME", name="date")
    return result.reindex(labels)


def flag_extremes(observed):
    adjacent = observed.pct_change(fill_method=None)
    daily = []
    for (date, ticker), ret in adjacent.stack(future_stack=True).dropna().loc[lambda s: s.abs().gt(EXTREME_THRESHOLD)].items():
        daily.append({"date": date_string(date), "ticker": ticker,
                      "return_decimal": float(ret)})
    # Distinct diagnostic: return from last actual quote across missing sessions.
    # These are not automatically classified as single-day returns.
    reopening = []
    positions = pd.Series(np.arange(len(observed)), index=observed.index)
    for ticker, col in observed.items():
        valid = col.dropna()
        ret = valid.pct_change(fill_method=None)
        pos = positions.loc[valid.index]
        gaps = pos.diff() - 1
        for date in ret.index[(ret.abs() > EXTREME_THRESHOLD) & (gaps > 0)]:
            reopening.append({"date": date_string(date), "ticker": ticker,
                              "missing_exchange_sessions": int(gaps.loc[date]),
                              "return_decimal": float(ret.loc[date])})
    return daily, reopening


def self_test():
    """Synthetic test fixture solely for software validation, not research data."""
    dates = pd.bdate_range("2020-01-01", periods=10)
    toy = pd.DataFrame({"X.NS": [100., np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 160., 250., 250.],
                        "Y.NS": [np.nan] * 9 + [100.]}, index=dates)
    clean = causal_fill(toy)
    assert clean.iloc[1:6, 0].eq(100.).all()
    assert pd.isna(clean.iloc[6, 0])
    assert clean.iloc[:9, 1].isna().all()
    changed = toy.copy()
    changed.iloc[7:, 0] = 321.
    pd.testing.assert_frame_equal(causal_fill(changed).iloc[:7], clean.iloc[:7])
    flags, gaps = flag_extremes(toy)
    assert len(flags) == 1 and flags[0]["date"] == date_string(dates[8])
    assert len(gaps) == 1 and gaps[0]["missing_exchange_sessions"] == 6
    # Month-end prices must not silently take a stale earlier nonmissing quote.
    mdates = pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-28", "2020-03-13"])
    mtoy = pd.DataFrame({"X.NS": [100., np.nan, 200., 210.],
                         BENCHMARK_COLUMN: [100., 101., 102., 103.]}, index=mdates)
    snap = month_end_panel(mtoy, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-13"))
    assert list(snap.index) == list(pd.to_datetime(["2020-01-31", "2020-02-29"]))
    assert pd.isna(snap.iloc[0, 0])
    assert snap["X.NS"].pct_change(fill_method=None).isna().all()
    assert parse_constituents(b"Company Name,Symbol\nExample,M&M\nTwo,ABC.NS\n") == ["ABC.NS", "M&M.NS"]
    # Both Yahoo column orientations.
    raw = pd.DataFrame([[1., 2.]], index=[pd.Timestamp("2020-01-01")],
                       columns=pd.MultiIndex.from_tuples([("Close", "X.NS"), ("Volume", "X.NS")]))
    assert extract_field(raw, "Close", ["X.NS"]).iloc[0, 0] == 1
    assert extract_field(raw.swaplevel(axis=1), "Volume", ["X.NS"]).iloc[0, 0] == 2
    import pyarrow  # noqa: F401
    with tempfile.TemporaryDirectory() as tmp:
        check = Path(tmp) / "test.parquet"
        snap.to_parquet(check, engine="pyarrow", index=True)
        pd.testing.assert_frame_equal(snap, pd.read_parquet(check, engine="pyarrow"), check_freq=False)
    print("PASS: causal fill, long-gap boundary, no future dependence, extreme flags, month-end selection, partial-month exclusion, parsing, field extraction and Parquet round-trip.")


def run_stage1(args):
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}. Choose a new --outdir to avoid mixing vintages.")

    audit = {
        "schema_version": 1,
        "stage": "01_fetch_and_clean",
        "status": "running",
        "started_at_utc": utc_now(),
        "requested_start_date": date_string(START),
        "requested_end_date_inclusive": date_string(CUTOFF),
        "yahoo_end_date_exclusive": date_string(END_EXCLUSIVE),
        "universe": args.universe.upper(),
        "requested_ticker_count": None,
        "ticker_count": None,
        "actual_daily_start_date": None,
        "actual_daily_end_date": None,
        "missing_value_percentage_adjusted_close_after_fill": None,
        "flagged_extreme_returns": None,
        "review_reasons": [],
        "yahoo_warnings": [],
        "methods": {
            "adjusted_price": "Yahoo Finance Adj Close, transformed using installed yfinance.utils.auto_adjust (identical to auto_adjust=True); no repair.",
            "volume": "Yahoo reported volume, never forward-filled.",
            "liquidity_proxy": "Yahoo Close with auto_adjust=False times observed volume; proxy, not exact exchange traded value. Split/share-volume conventions and rounding may differ.",
            "calendar": "Union of exchange-date rows with at least one observed adjusted equity close or observed benchmark value; no weekends synthesized.",
            "missing_prices": "Causal ffill(limit=5) in exchange sessions, first five missing sessions only. No backfill, no fill across longer remaining gaps.",
            "extreme_returns": "Flag absolute adjacent observed adjusted-close return strictly greater than 0.40; do not delete/repair. Report gap-spanning jumps separately.",
            "month_end": "Final common session of each complete calendar month labelled with ME. Preserve that session's NaN instead of skipping to an older security quote.",
            "monthly_return": "prices_m.pct_change(fill_method=None); no implicit return imputation.",
            "partial_cutoff_month": "Daily data kept through cutoff; incomplete December 2026 excluded from primary monthly panel.",
            "benchmark_column": BENCHMARK_COLUMN,
        },
        "outputs": {},
    }
    logger = logging.getLogger("yfinance")
    capture = YahooLogCapture(audit["yahoo_warnings"])
    logger.addHandler(capture)
    try:
        import pyarrow
        import requests
        import yfinance as yf

        audit["versions"] = {"python": platform.python_version(), "pandas": pd.__version__,
                             "numpy": np.__version__, "pyarrow": pyarrow.__version__,
                             "yfinance": yf.__version__, "requests": requests.__version__}
        # Benchmark first: fail early if Yahoo access is unavailable, instead of
        # making requests for hundreds of equities that cannot be used.
        if args.benchmark_tri_csv:
            benchmark, benchmark_bytes = read_tri_csv(args, audit)
        else:
            benchmark_bytes = None
            audit["benchmark"] = {"source": "Yahoo Finance", "ticker": BENCHMARK_SYMBOL,
                                  "type": "NIFTY_500_price_index_not_TRI",
                                  "qualification": "Price benchmark omits reinvested dividends; adjusted equity returns versus it are not total-return comparable."}
            benchmark_cache=Path(args.cache_dir)/("benchmark_CRSLDX_"+START.strftime("%Y%m%d")+"_"+CUTOFF.strftime("%Y%m%d")+"_yf"+yf.__version__+".parquet")
            benchmark=None
            if benchmark_cache.exists():
                try:
                    cached=index_normalize(pd.read_parquet(benchmark_cache)[BENCHMARK_COLUMN])
                    benchmark=positive_prices(pd.to_numeric(cached,errors="coerce")).dropna()
                    if benchmark.empty:
                        raise ValueError("No valid checkpoint observations")
                    audit["benchmark"]["retrieval_origin"]="resumable_checkpoint"
                    audit["benchmark"]["checkpoint_sha256"]=sha256_file(benchmark_cache)
                except Exception as exc:
                    benchmark=None
                    audit["benchmark"]["invalid_checkpoint"]=f"{type(exc).__name__}: {exc}"
            if benchmark is None:
                df = yf_download_fields(yf, [BENCHMARK_SYMBOL], ["Close"], True, args, audit)["Close"]
                benchmark = df[BENCHMARK_SYMBOL].rename(BENCHMARK_COLUMN)
                if benchmark.notna().any():
                    benchmark_cache.parent.mkdir(parents=True,exist_ok=True)
                    tmp=benchmark_cache.with_suffix(".tmp.parquet")
                    benchmark.dropna().to_frame(BENCHMARK_COLUMN).to_parquet(tmp)
                    os.replace(tmp,benchmark_cache)
                    audit["benchmark"]["checkpoint_sha256"]=sha256_file(benchmark_cache)
                audit["benchmark"]["retrieval_origin"]="live_yahoo"
        benchmark = positive_prices(benchmark).dropna()
        if benchmark.empty:
            raise RuntimeError("No valid benchmark observations returned. Check internet/Yahoo access, or supply a verified NIFTY 500 TRI CSV.")
        audit["benchmark"].update({"actual_start_date": date_string(benchmark.index.min()),
                                   "actual_end_date": date_string(benchmark.index.max()),
                                   "daily_observations": int(benchmark.size)})
        tickers, constituent_bytes = get_constituents(args, audit, requests)

        adjusted = fetch_equity_panel(yf, tickers, args, audit)
        unadjusted = adjusted["UnadjustedClose"]
        original_close = adjusted["Close"]
        original_volume = adjusted["Volume"]
        original_unadj = unadjusted
        observed_close = positive_prices(original_close)
        observed_unadj = positive_prices(original_unadj)
        observed_vol = original_volume.where(np.isfinite(original_volume) & original_volume.ge(0))
        if not observed_close.notna().any().any():
            raise RuntimeError("No valid equity prices returned.")

        exchange_dates = observed_close.dropna(how="all").index.union(benchmark.index).sort_values()
        exchange_dates.name = "date"
        observed_close = observed_close.reindex(index=exchange_dates, columns=tickers)
        volume = observed_vol.reindex(index=exchange_dates, columns=tickers)
        vendor_close = observed_unadj.reindex(index=exchange_dates, columns=tickers)
        benchmark = benchmark.reindex(exchange_dates)
        close = causal_fill(observed_close)
        traded_value_proxy = vendor_close * volume
        traded_value_proxy = traded_value_proxy.where(np.isfinite(traded_value_proxy) & traded_value_proxy.ge(0))
        prices_m = month_end_panel(close.join(benchmark.rename(BENCHMARK_COLUMN)))
        ret_m = prices_m.pct_change(fill_method=None)
        benchmark_m = prices_m[[BENCHMARK_COLUMN]]
        flagged, reopen = flag_extremes(observed_close)

        absent = [s for s in tickers if not observed_close[s].notna().any()]
        absent_vol = [s for s in tickers if not volume[s].notna().any()]
        absent_vendor = [s for s in tickers if not vendor_close[s].notna().any()]
        counts = {
            ticker: {
                "first_observed_price_date": date_string(observed_close[ticker].first_valid_index()),
                "last_observed_price_date": date_string(observed_close[ticker].last_valid_index()),
                "observed_adjusted_close_count": int(observed_close[ticker].count()),
                "forward_filled_close_count": int((close[ticker].notna() & observed_close[ticker].isna()).sum()),
                "volume_count": int(volume[ticker].count()),
                "unadjusted_close_count": int(vendor_close[ticker].count()),
            }
            for ticker in tickers
        }

        review = audit["review_reasons"]
        if absent or absent_vol or absent_vendor:
            review.append("One or more requested equity series are entirely missing a required data field; investigate mapping/download issues.")
        invalid_prices=int((original_close.notna() & positive_prices(original_close).isna()).to_numpy().sum())
        invalid_vendor=int((original_unadj.notna() & positive_prices(original_unadj).isna()).to_numpy().sum())
        invalid_vol=int((original_volume.notna() & original_volume.where(np.isfinite(original_volume) & original_volume.ge(0)).isna()).to_numpy().sum())
        if invalid_prices or invalid_vendor or invalid_vol:
            review.append("Invalid nonmissing prices or volumes were masked; investigate source validity.")
        if flagged or reopen:
            review.append("Extreme-return or gap-spanning flags require corporate-action and data-quality review.")
        if benchmark.isna().any():
            review.append("Benchmark lacks observations on one or more exchange sessions.")
        actual_start = observed_close.dropna(how="all").index.min()
        actual_end = observed_close.dropna(how="all").index.max()
        if actual_start.to_period("M") != START.to_period("M"):
            review.append("Observed equity data do not begin in the requested first month.")
        if actual_end != CUTOFF:
            review.append("Last observed equity date does not equal the requested cutoff; verify data vintage and exchange calendar.")
        if audit["benchmark"]["actual_end_date"] != date_string(CUTOFF):
            review.append("Last benchmark observation does not equal requested cutoff; verify exchange calendar/source coverage.")
        if pd.Timestamp(audit["benchmark"]["actual_start_date"]).to_period("M") != START.to_period("M"):
            review.append("Benchmark data do not begin in the requested first month.")
        if benchmark_m[BENCHMARK_COLUMN].isna().any() or len(benchmark_m) == 0:
            review.append("Benchmark has missing month-end values or no complete months.")

        audit.update({
            "ticker_count": len(tickers) - len(absent),
            "actual_daily_start_date": date_string(actual_start),
            "actual_daily_end_date": date_string(actual_end),
            "calendar_start_date": date_string(exchange_dates.min()),
            "calendar_end_date": date_string(exchange_dates.max()),
            "exchange_session_count_observed_union": len(exchange_dates),
            "missing_value_percentage_adjusted_close_before_fill": missing_pct(observed_close),
            "missing_value_percentage_adjusted_close_after_fill": missing_pct(close),
            "missing_value_percentage_volume": missing_pct(volume),
            "missing_value_percentage_unadjusted_close": missing_pct(vendor_close),
            "missing_value_percentage_traded_value_proxy": missing_pct(traded_value_proxy),
            "missing_value_percentage_monthly_stock_prices": missing_pct(prices_m[tickers]),
            "missing_value_percentage_monthly_stock_returns": missing_pct(ret_m[tickers]),
            "benchmark_missing_session_count": int(benchmark.isna().sum()),
            "forward_filled_price_cell_count": int((close.notna() & observed_close.isna()).to_numpy().sum()),
            "first_month_end_label": date_string(prices_m.index.min()),
            "last_month_end_label": date_string(prices_m.index.max()),
            "month_end_label_count": len(prices_m),
            "all_missing_price_tickers": absent,
            "all_missing_volume_tickers": absent_vol,
            "all_missing_unadjusted_close_tickers": absent_vendor,
            "invalid_adjusted_price_count": invalid_prices,
            "invalid_unadjusted_price_count": invalid_vendor,
            "invalid_volume_count": invalid_vol,
            "flagged_extreme_return_count": len(flagged),
            "flagged_extreme_returns": flagged,
            "gap_spanning_extreme_return_count": len(reopen),
            "gap_spanning_extreme_returns": reopen,
            "per_ticker_coverage": counts,
            "status": "review_required" if review else "complete",
        })
        frames = {
            "nse_close_daily.parquet": close,
            "nse_vol_daily.parquet": volume,
            "nse_close_observed_daily.parquet": observed_close,
            "nse_close_unadjusted_daily.parquet": vendor_close,
            "nse_traded_value_proxy_daily.parquet": traded_value_proxy,
            "benchmark_close_daily.parquet": benchmark.to_frame(BENCHMARK_COLUMN),
            "prices_m.parquet": prices_m,
            "ret_m.parquet": ret_m,
        }
        # Write to a private staging directory and verify all parquet files
        # round-trip before moving quantitative outputs into the run directory.
        with tempfile.TemporaryDirectory(dir=out, prefix=".stage1-") as temp:
            temp = Path(temp)
            for name, frame in frames.items():
                path = temp / name
                frame.to_parquet(path, engine="pyarrow", compression="snappy", index=True)
                pd.testing.assert_frame_equal(frame, pd.read_parquet(path, engine="pyarrow"), check_freq=False)
                audit["outputs"][name] = {"rows": len(frame), "columns": frame.shape[1], "sha256": sha256_file(path)}
            (temp / "constituents_snapshot.csv").write_bytes(constituent_bytes)
            audit["outputs"]["constituents_snapshot.csv"] = {"sha256": sha256_file(temp / "constituents_snapshot.csv")}
            if benchmark_bytes is not None:
                (temp / "benchmark_tri_source.csv").write_bytes(benchmark_bytes)
                audit["outputs"]["benchmark_tri_source.csv"] = {"sha256": sha256_file(temp / "benchmark_tri_source.csv")}
            audit["finished_at_utc"] = utc_now()
            json_write(temp / "data_audit.json", audit)
            for path in sorted(temp.iterdir()):
                if path.name != "data_audit.json":
                    os.replace(path, out / path.name)
            os.replace(temp / "data_audit.json", out / "data_audit.json")

        print(f"Stage 1 status: {audit['status']}; audit: {out / 'data_audit.json'}", flush=True)
        if review:
            print("Review data_audit.json before Stage 2. No observations were silently repaired.", flush=True)
            return 2
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        audit.update({"status": "failed", "finished_at_utc": utc_now(),
                      "error_type": type(exc).__name__, "error": str(exc),
                      "empirical_results_available": False})
        json_write(out / "data_audit.json", audit)
        print(f"Stage 1 FAILED; audit: {out / 'data_audit.json'}\n{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    finally:
        logger.removeHandler(capture)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=UNIVERSE_SIZE, default="nifty200")
    parser.add_argument("--constituents-csv", help="Official local constituent CSV; Symbol or Ticker column.")
    parser.add_argument("--constituents-as-of", type=lambda x: pd.Timestamp(x).strftime("%Y-%m-%d"),
                        help="Verified date of the supplied snapshot, if known.")
    parser.add_argument("--allow-universe-count-mismatch", action="store_true",
                        help="Permit a non-nominal constituent count, marked review_required.")
    parser.add_argument("--benchmark-tri-csv", help="Official NIFTY 500 TRI daily CSV (optional; preferred).")
    parser.add_argument("--tri-date-col", help="Explicit date column in benchmark CSV.")
    parser.add_argument("--tri-value-col", help="Explicit TRI level column in benchmark CSV.")
    parser.add_argument("--outdir", default="data", help="New/empty run directory (default: data).")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--pause-seconds", type=float, default=1.0)
    parser.add_argument("--cache-dir", default=".download_cache", help="Resumable per-ticker Yahoo checkpoints.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic software tests and exit.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.pause_seconds < 0 or args.workers < 1 or args.attempts < 1:
        parser.error("batch-size, workers, and attempts must be positive; pause-seconds must be nonnegative.")
    return args


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    return run_stage1(args)


if __name__ == "__main__":
    sys.exit(main())
