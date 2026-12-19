#!/usr/bin/env python3
"""Stage 2: lagged monthly momentum portfolios, cost sensitivity, audit and figures."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter

COSTS=(0,10,25,50,75,100)
PRIMARY_COST=25
SCALE=12
LIQUIDITY=50_000_000.0  # INR 5 crore per session, proxy
BENCHMARK="BENCHMARK"
STRATEGIES=("baseline","buffer","long_short","risk_adjusted","inverse_vol")
LABELS={"baseline":"Equal-weight top quintile","buffer":"Membership buffer",
        "long_short":"Winner minus loser (hypothetical)","risk_adjusted":"Volatility-scaled momentum",
        "inverse_vol":"Inverse-volatility top quintile","benchmark":"NIFTY 500 benchmark"}
PALETTE={"gross":"#174c76","net25":"#148575","net50":"#d58c37","buffer":"#784d9d","benchmark":"#6d7179"}

def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def write_json(path,payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def load_inputs(data):
    audit=json.loads((data/"data_audit.json").read_text())
    if audit["status"] not in {"complete","review_required"}:
        raise RuntimeError("Stage 1 did not complete.")
    required={"prices_m.parquet","ret_m.parquet","nse_traded_value_proxy_daily.parquet"}
    if not required.issubset(audit["outputs"]):
        raise RuntimeError("Stage 1 manifest omits required inputs: "+str(sorted(required-audit["outputs"].keys())))
    for name,meta in audit["outputs"].items():
        if sha(data/name)!=meta["sha256"]:
            raise RuntimeError("Input hash mismatch: "+name)
    prices=pd.read_parquet(data/"prices_m.parquet")
    ret=pd.read_parquet(data/"ret_m.parquet")
    tv=pd.read_parquet(data/"nse_traded_value_proxy_daily.parquet")
    if not prices.index.equals(ret.index) or list(prices.columns)!=list(ret.columns):
        raise ValueError("Return and price axes disagree.")
    pd.testing.assert_frame_equal(prices.pct_change(fill_method=None),ret,check_freq=False)
    expected=pd.date_range(prices.index.min(),prices.index.max(),freq="ME")
    if not prices.index.equals(expected):
        raise ValueError("Noncontiguous monthly panel.")
    if not prices.columns.is_unique or BENCHMARK not in prices or not prices.index.is_unique:
        raise ValueError("Invalid price panel axes.")
    if not tv.index.is_unique or not tv.index.is_monotonic_increasing:
        raise ValueError("Daily liquidity calendar must be sorted and unique.")
    if np.isinf(prices.to_numpy()).any() or np.isinf(ret.to_numpy()).any() or np.isinf(tv.to_numpy()).any():
        raise ValueError("Infinite observations in input panels.")
    if (prices<=0).any().any() or (tv<0).any().any():
        raise ValueError("Nonpositive prices or negative traded values.")
    cols=prices.columns.drop(BENCHMARK)
    if not tv.columns.equals(cols):
        raise ValueError("Liquidity and equity columns disagree.")
    return audit,prices,ret,tv

def snapshot(daily,months):
    labels=daily.index.to_period("M").to_timestamp("M")
    keep=~labels.duplicated(keep="last")
    m=daily.loc[keep].copy()
    m.index=labels[keep]
    return m.reindex(months)

def quintile_rank(row):
    # stable tie-break: alphabetical ticker, then descending signal
    vals=row.dropna().sort_index().sort_values(ascending=False,kind="mergesort")
    return list(vals.index)

def take_n(n,q):
    return min(n,max(1,math.ceil(n*q))) if n else 0

def equal_weight(row,names,sign=1.0):
    if names: row.loc[names]=sign/len(names)

def portfolio_targets(prices,ret,tv):
    stock=prices.drop(columns=BENCHMARK)
    stock_ret=ret.drop(columns=BENCHMARK)
    # The requested shift(1).pct_change(12): P[t-1]/P[t-13]-1.
    signal=stock.shift(1).pct_change(12,fill_method=None)
    vol=stock_ret.shift(1).rolling(12,min_periods=12).std(ddof=1)
    liq=snapshot(tv.rolling(60,min_periods=60).median(),stock.index)
    eligibility=liq.ge(LIQUIDITY)&stock.notna()&signal.notna()
    score=signal.where(eligibility)
    risk=(signal/vol.where(vol.gt(0))).where(eligibility)
    weights={k:pd.DataFrame(0.,index=stock.index,columns=stock.columns) for k in STRATEGIES}
    eligible_count=eligibility.sum(axis=1)
    buffer_members=set()
    for date,row in score.iterrows():
        ranked=quintile_rank(row)
        n=len(ranked)
        if n<5: # too few securities to form disjoint quintiles
            buffer_members=set()
            continue
        q=take_n(n,.20)
        long=ranked[:q]; short=ranked[-q:]
        assert not set(long)&set(short)
        equal_weight(weights["baseline"].loc[date],long)
        equal_weight(weights["long_short"].loc[date], long)
        equal_weight(weights["long_short"].loc[date], short, -1.)
        # Membership hysteresis. Existing names in top 25% explicitly hold.
        # Existing names in 25--40% neutral band retain membership; no new
        # names enter there. Exit if rank worse than top 40% or ineligible.
        buy=set(ranked[:take_n(n,.10)])
        hold=set(ranked[:take_n(n,.25)])
        neutral=set(ranked[take_n(n,.25):take_n(n,.40)])
        buffer_members=buy | (buffer_members&hold) | (buffer_members&neutral)
        equal_weight(weights["buffer"].loc[date],sorted(buffer_members))
        rrank=quintile_rank(risk.loc[date])
        if len(rrank)>=5:
            equal_weight(weights["risk_adjusted"].loc[date],rrank[:take_n(len(rrank),.20)])
        vlong=[t for t in long if pd.notna(vol.at[date,t]) and vol.at[date,t]>0]
        if len(vlong)==len(long):
            inv=1/vol.loc[date,vlong]
            weights["inverse_vol"].loc[date,vlong]=inv/inv.sum()
    return weights,eligible_count,liq,signal,vol

def evaluate_weights(target, ret):
    if not target.index.equals(ret.index) or not target.columns.equals(ret.columns):
        raise ValueError("Target and return axes must match exactly.")
    if not np.isfinite(target.to_numpy()).all():
        raise ValueError("Nonfinite target weights.")
    exec_w=target.shift(1).fillna(0.)
    # Weights selected at month-end t-1 only, realized returns end at t.
    pd.testing.assert_frame_equal(exec_w.iloc[1:],target.iloc[:-1].set_axis(exec_w.index[1:]),check_freq=False)
    absent=(exec_w.abs()>1e-12)&ret.isna()
    # Never renormalise on realized missingness, and never replace a missing
    # held return with zero. Zero-weight cells may contribute exactly zero.
    gross=(exec_w*ret.fillna(0.)).sum(axis=1).mask(absent.any(axis=1))
    # User-specified target-to-target turnover, not drift-adjusted turnover.
    prev=exec_w.shift(1).fillna(0.)
    turnover=(exec_w-prev).abs().sum(axis=1)/2
    return exec_w,gross,turnover,absent

def nw(excess,lags=3):
    x=np.asarray(excess,dtype=float)
    x=x[np.isfinite(x)]
    n=len(x)
    if n<2:return (np.nan,np.nan)
    z=x-x.mean()
    q=min(lags,n-1)
    lrv=np.dot(z,z)/n
    for j in range(1,q+1): lrv+=2*(1-j/(q+1))*np.dot(z[j:],z[:-j])/n
    if lrv<=0:return (np.nan,np.nan)
    t=x.mean()/math.sqrt(lrv/n)
    return t,2*norm.sf(abs(t))

def wealth(r):
    return (1+r).cumprod()
def drawdown(r):
    w=wealth(r)
    return w/w.cummax().clip(lower=1)-1

def metrics(r,b=None,turn=None,contiguous=True):
    x=r.dropna()
    if len(x)!=len(r) or len(x)<2:
        raise ValueError("Metrics require a complete sample of at least two observations.")
    arithmetic=float(x.mean())
    vol=float(x.std(ddof=1)); avol=vol*np.sqrt(SCALE)
    sharpe=arithmetic/vol*np.sqrt(SCALE) if vol>0 else np.nan
    downside=float(np.sqrt(np.mean(np.minimum(x,0)**2)))
    sortino=arithmetic/downside*np.sqrt(SCALE) if downside>0 else np.nan
    # Regime-selected months are not consecutive; do not supply a path CAGR
    # or max drawdown for a hypothetical compressed calendar.
    if contiguous and (x>-1).all():
        w=wealth(x)
        cagr=float(np.exp(np.log1p(x).sum()*SCALE/len(x))-1)
        mdd=float(drawdown(x).min())
        calmar=cagr/abs(mdd) if mdd<0 else np.nan
    else: cagr=mdd=calmar=np.nan
    t,p=nw(x-b.reindex(x.index)) if b is not None and contiguous else (np.nan,np.nan)
    return {"n_months":len(x),"cagr":cagr,"annualized_vol":avol,"sharpe":sharpe,"sortino":sortino,
            "max_drawdown":mdd,"calmar":calmar,"avg_monthly_turnover":float(turn.reindex(x.index).mean()) if turn is not None else np.nan,
            "nw_tstat_excess":t,"nw_pvalue_asymptotic":p,"mean_monthly_return":arithmetic,
            "annualized_arithmetic_mean":arithmetic*SCALE}

def net(gross,turnover,bps):
    return gross-(bps/10000.)*turnover

def sharpe(r):
    sd=float(r.std(ddof=1))
    return float(r.mean()/sd*np.sqrt(SCALE)) if sd>0 else np.nan

def breakeven(gross,turn,benchmark):
    """First non-negative cost where net Sharpe is no greater than target.
    If already below target, threshold is zero (not an equality root).
    Grid scan brackets roots; report explicit cap, no fabricated extrapolation.
    """
    out=[]
    for label,target in [("benchmark_sharpe",sharpe(benchmark)),("zero_sharpe",0.)]:
        initial=sharpe(gross)-target
        cap=10000.
        if not np.isfinite(initial): root=np.nan; state="undefined"
        elif initial<=0: root=0.; state="already_at_or_below_threshold"
        elif label=="zero_sharpe" and turn.mean()>0:
            root=float(10000*gross.mean()/turn.mean()); state="analytic_root"
        else:
            root=np.nan; state="no_crossing_up_to_cap"
            f=lambda c: sharpe(net(gross,turn,c))-target
            # 1 bp resolution through 100% per unit turnover; if crossing
            # between grid points, Brent obtains the numeric root.
            g=np.asarray(gross); tr=np.asarray(turn)
            gm,tm=g.mean(),tr.mean()
            gv,tv=np.var(g,ddof=1),np.var(tr,ddof=1)
            cv=np.cov(g,tr,ddof=1)[0,1]
            cs=np.arange(1,10001,dtype=float)/10000.
            vs=gv+cs**2*tv-2*cs*cv
            diff=np.where(vs>0,(gm-cs*tm)*np.sqrt(12/np.maximum(vs,1e-300))-target,np.nan)
            crossed=np.where(np.isfinite(diff)&(diff<=0))[0]
            if len(crossed):
                ix=int(crossed[0])
                root=float(brentq(f,float(ix),float(ix+1)))
                state="numeric_root"
        out.append({"target":label,"target_sharpe":target,"break_even_bps":root,"status":state,
                    "search_cap_bps":cap if label=="benchmark_sharpe" else np.nan})
    return out

def run_tests():
    idx=pd.date_range("2020-01-31",periods=4,freq="ME")
    target=pd.DataFrame([[0,0],[1,0],[0,1],[1,0]],index=idx,columns=["A","B"],dtype=float)
    ret=pd.DataFrame([[np.nan,np.nan],[.01,.02],[.10,.50],[.20,.30]],index=idx,columns=["A","B"])
    w,g,t,missing=evaluate_weights(target,ret)
    assert np.isclose(g.iloc[2],.10) and np.isclose(g.iloc[3],.30)
    assert np.isclose(t.iloc[2],.5) and np.isclose(t.iloc[3],1)
    assert not missing.any().any()
    bad=ret.copy();bad.iloc[2,0]=np.nan
    assert pd.isna(evaluate_weights(target,bad)[1].iloc[2])
    assert np.isclose(net(g,t,50).iloc[2],.0975)
    # prefix invariance: future changed returns cannot affect earlier targets.
    months=pd.date_range("2018-01-31",periods=25,freq="ME")
    cols=list("ABCDE")+[BENCHMARK]
    p=pd.DataFrame({c:(100+np.arange(25)*(i+1)) for i,c in enumerate(cols)},index=months,dtype=float)
    d=pd.bdate_range("2018-01-01",months[-1])
    tv=pd.DataFrame(LIQUIDITY*2,index=d,columns=cols[:-1])
    a=portfolio_targets(p,p.pct_change(fill_method=None),tv)[0]
    p2=p.copy();p2.iloc[20:,:]*=2
    b=portfolio_targets(p2,p2.pct_change(fill_method=None),tv)[0]
    for k in STRATEGIES: pd.testing.assert_frame_equal(a[k].iloc[:20],b[k].iloc[:20])
    print("PASS: lag, turnover, missing-held-return guard, cost debit, and target prefix-invariance.")

def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#e3e8ee",linewidth=.7,alpha=.85)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)

def figures(series,out):
    curves={"Gross momentum":(series["baseline_gross"],PALETTE["gross"]),
            "Momentum net 25 bps":(series["baseline_net25"],PALETTE["net25"]),
            "Momentum net 50 bps":(series["baseline_net50"],PALETTE["net50"]),
            "Buffer net 25 bps":(series["buffer_net25"],PALETTE["buffer"]),
            "Benchmark":(series["benchmark"],PALETTE["benchmark"])}
    fig,ax=plt.subplots(figsize=(9.2,4.8))
    start=series.index[0]-pd.offsets.MonthEnd(1)
    for name,(r,c) in curves.items():
        w=pd.concat([pd.Series([1.],index=[start]),wealth(r)])
        if (w<=0).any(): raise ValueError("Cannot plot logarithmic wealth: nonpositive NAV.")
        ax.plot(w.index,w,label=name,color=c,lw=1.65)
    ax.set_yscale("log");ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylabel("Cumulative wealth (initial = 1; log scale)")
    ax.set_title("Figure 1. Cumulative wealth after modeled transaction costs",loc="left",weight="bold",fontsize=12)
    ax.legend(loc="upper left",fontsize=8,frameon=False,ncol=2); style(ax)
    fig.tight_layout();fig.savefig(out/"fig1_cum_wealth.png",dpi=300,bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.2,4.5))
    for name,(r,c) in curves.items():
        ax.plot(r.index,drawdown(r),label=name,color=c,lw=1.3)
    ax.axhline(0,color="#8391a0",lw=.8);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Drawdown from running peak")
    ax.set_title("Figure 2. Underwater wealth: drawdowns",loc="left",weight="bold",fontsize=12)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=8,frameon=False,ncol=2);style(ax)
    fig.tight_layout();fig.savefig(out/"fig2_drawdown.png",dpi=300,bbox_inches="tight");plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir",type=Path,default=Path("data"))
    ap.add_argument("--out-dir",type=Path,default=Path("results"))
    ap.add_argument("--accept-reviewed-audit",action="store_true",help="Explicitly accept disclosed Stage 1 review flags for exploratory analysis.")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    run_tests()
    if args.self_test:return
    audit,prices,ret,tv=load_inputs(args.data_dir)
    if audit["status"]=="review_required" and not args.accept_reviewed_audit:
        raise RuntimeError("Review data_audit.json before running with --accept-reviewed-audit.")
    out=args.out_dir;out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise RuntimeError("Results directory must be new or empty to avoid mixed vintages.")
    targets,n,liq,mom,vol=portfolio_targets(prices,ret,tv)
    # Test exact lag and no use of future returns; independently verify
    # perturbing future source values leaves earlier weights unchanged.
    mid=len(prices)//2
    p2=prices.copy();p2.iloc[mid:]*=1.13
    tv2=tv.copy();tv2.loc[tv2.index>=prices.index[mid].to_period("M").start_time]*=.01
    test=portfolio_targets(p2,p2.pct_change(fill_method=None),tv2)[0]
    for k in STRATEGIES: pd.testing.assert_frame_equal(targets[k].iloc[:mid],test[k].iloc[:mid])
    rv=ret.drop(columns=BENCHMARK)
    execution={k:evaluate_weights(targets[k],rv) for k in STRATEGIES}
    active=pd.DataFrame({k:v[0].abs().sum(axis=1)>0 for k,v in execution.items()})
    ready=active.all(axis=1)&ret[BENCHMARK].notna()
    if not ready.any():raise RuntimeError("No common post-formation sample.")
    first=ready[ready].index[0]
    ix=prices.loc[first:].index
    if active.loc[active.index<first].any().any():
        raise RuntimeError("Strategies activate before the common start. Define and document a common launch/reset policy instead of omitting earlier positions and costs.")
    missing={}
    for k,(w,g,t,a) in execution.items():
        cells=a.loc[ix].stack(future_stack=True)
        missing[k]=[{"month":str(d.date()),"ticker":ticker} for d,ticker in cells[cells].index]
    missing_b=ret.loc[ix,BENCHMARK].isna()
    # Do not use missing-return filtering to fabricate an investable strategy.
    failures={k:v for k,v in missing.items() if v}
    if failures or missing_b.any():
        write_json(out/"backtest_missing_held_returns.json",{"held_missing":failures,"benchmark_missing_months":[str(d.date()) for d in missing_b[missing_b].index]})
        raise RuntimeError("Missing realized held or benchmark returns. See backtest_missing_held_returns.json; no metrics fabricated.")
    b=ret.loc[ix,BENCHMARK].rename("benchmark")
    series=pd.DataFrame({"benchmark":b},index=ix)
    table1=[{"strategy":"benchmark","cost_bps":0,**metrics(b)}]
    table2=[];roots=[]
    for k,(w,g,t,a) in execution.items():
        g=g.loc[ix];t=t.loc[ix]
        series[k+"_gross"]=g;series[k+"_turnover"]=t
        for c in COSTS:
            nr=net(g,t,c)
            series[f"{k}_net{c}"]=nr
            if c in (0,25,50):
                table1.append({"strategy":k,"cost_bps":c,**metrics(nr,b,t)})
            if k in ("baseline","buffer"):
                gm=metrics(g,b,t);nm=metrics(nr,b,t)
                table2.append({"strategy":k,"cost_bps":c,"gross_cagr":gm["cagr"],
                               "net_cagr":nm["cagr"],"gross_sharpe":gm["sharpe"],"net_sharpe":nm["sharpe"],
                               "gross_annualized_vol":gm["annualized_vol"],"net_annualized_vol":nm["annualized_vol"],
                               "avg_monthly_turnover":nm["avg_monthly_turnover"],
                               "mean_monthly_cost":float((t*c/10000).mean()),
                               "net_max_drawdown":nm["max_drawdown"],
                               "net_nw_tstat_excess":nm["nw_tstat_excess"]})
        roots.extend({"strategy":k,**v} for v in breakeven(g,t,b))
        w.to_parquet(out/f"weights_exec_{k}.parquet")
        targets[k].to_parquet(out/f"weights_target_{k}.parquet")
    pd.DataFrame(table1).to_csv(out/"table1_summary.csv",index=False,float_format="%.12g",lineterminator="\n")
    pd.DataFrame(table2).to_csv(out/"table2_cost_grid.csv",index=False,float_format="%.12g",lineterminator="\n")
    pd.DataFrame(roots).to_csv(out/"break_even.csv",index=False,float_format="%.12g",lineterminator="\n")
    series.to_parquet(out/"monthly_strategy_returns.parquet")
    n.rename("eligible_count").to_csv(out/"monthly_eligible_count.csv")
    figures(series,out)
    meta={"stage":"02_backtest","status":"complete","audit_status":audit["status"],
          "data_audit_sha256":sha(args.data_dir/"data_audit.json"),
          "sample_start":str(ix[0].date()),"sample_end":str(ix[-1].date()),"months":len(ix),
          "risk_free_rate_monthly":0.0,"nw_bartlett_lags":3,"cost_bps":list(COSTS),
          "liquidity_proxy_minimum_inr":LIQUIDITY,"liquidity_window_sessions":60,
          "minimum_cross_section":5,"volatility_lookback_months":12,
          "benchmark_type":audit["benchmark"]["type"],"ticker_count":audit["ticker_count"],
          "eligible_count_min_at_signal":int(n.shift(1).loc[ix].min()),"eligible_count_median_at_signal":float(n.shift(1).loc[ix].median()),
          "eligible_count_max_at_signal":int(n.shift(1).loc[ix].max()),
          "lag_and_prefix_invariance_verified":True,"missing_held_returns":missing,
          "turnover":"Half L1 change in executed targets; no drift correction, terminal liquidation, or borrow fee.",
          "buffer":"Buy top 10%; retain existing top 25% and neutral 25–40% band; exit worse than 40% or ineligible; equal target weights.",
          "subsample_method":"Common continuous sample from first date all variants form feasible positions; subsequent cash months retained.",
          "outputs":{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="backtest_audit.json"}}
    write_json(out/"backtest_audit.json",meta)
    print(json.dumps({k:meta[k] for k in ["status","sample_start","sample_end","months","ticker_count"]},indent=2))
    print(pd.DataFrame(table1)[["strategy","cost_bps","cagr","sharpe","avg_monthly_turnover"]].to_string(index=False))
if __name__=="__main__":main()
