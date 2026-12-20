#!/usr/bin/env python3
"""Independent numerical reconciliation of the frozen research run."""
from pathlib import Path
import argparse,hashlib,json,math,re
import numpy as np
import pandas as pd
from scipy.stats import norm
from PIL import Image
from pypdf import PdfReader

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir",type=Path,default=Path("data"))
parser.add_argument("--results-dir",type=Path,default=Path("results"))
parser.add_argument("--paper-dir",type=Path,default=Path("paper"))
args=parser.parse_args()
D=args.data_dir; R=args.results_dir; P=args.paper_dir
load=lambda p:json.loads(p.read_text(encoding="utf-8"))
A=load(D/"data_audit.json"); B=load(R/"backtest_audit.json"); C=load(R/"robustness_audit.json")
checks=[]
def check(cond,label):
    if not cond: raise AssertionError(label)
    checks.append(label)
def equal(a,b,label):
    check(np.allclose(a,b,rtol=1e-9,atol=1e-10,equal_nan=True),label)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for root,meta in [(D,A),(R,B),(R,C)]:
    for name,h in meta["outputs"].items():
        check(sha(root/name)==(h["sha256"] if isinstance(h,dict) else h),f"sha256: {name}")
check(sha(D/"data_audit.json")==B["data_audit_sha256"],"Stage 1 audit ancestry")
check(sha(R/"backtest_audit.json")==C["backtest_audit_sha256"],"Stage 2 audit ancestry")
p=pd.read_parquet(D/"prices_m.parquet"); rm=pd.read_parquet(D/"ret_m.parquet")
raw=pd.read_parquet(D/"nse_close_observed_daily.parquet"); cleaned=pd.read_parquet(D/"nse_close_daily.parquet")
equal(raw.ffill(limit=5),cleaned,"Causal five-session price fill")
equal(raw.isna().to_numpy().mean()*100,A["missing_value_percentage_adjusted_close_before_fill"],"Raw missingness")
equal(cleaned.isna().to_numpy().mean()*100,A["missing_value_percentage_adjusted_close_after_fill"],"Cleaned missingness")
check(raw.shape[1]==A["ticker_count"]==A["requested_ticker_count"],"Equity coverage")
check(str(raw.index.min().date())==A["actual_daily_start_date"] and str(raw.index.max().date())==A["actual_daily_end_date"],"Daily endpoint dates")
check(len(raw)==A["exchange_session_count_observed_union"],"Exchange-union dates")
daily=raw/raw.shift(1)-1
flags=daily.where(daily.abs()>.4).stack()
actual={(str(i.date()),t):v for (i,t),v in flags.items()}
reported={(v["date"],v["ticker"]):v["return_decimal"] for v in A["flagged_extreme_returns"]}
check(actual.keys()==reported.keys(),"Flagged daily return dates and tickers")
for key,val in actual.items():equal(val,reported[key],f"Extreme value {key}")
check(len(flags)==A["flagged_extreme_return_count"],"Flag count")
# Reconstruct month-end observations from the common daily calendar, not
# the potentially stale last nonmissing quote for an individual stock.
benchmark_daily=pd.read_parquet(D/"benchmark_close_daily.parquet")
vendor=pd.read_parquet(D/"nse_close_unadjusted_daily.parquet")
volume=pd.read_parquet(D/"nse_vol_daily.parquet")
tv=pd.read_parquet(D/"nse_traded_value_proxy_daily.parquet")
check(raw.index.equals(cleaned.index) and raw.columns.equals(cleaned.columns),"Daily adjusted axes")
check(tv.index.equals(raw.index) and tv.columns.equals(raw.columns),"Daily liquidity axes")
equal(vendor*volume,tv,"Traded-value proxy")
common=cleaned.join(benchmark_daily)
latest=common.groupby(common.index.to_period("M"),sort=True).tail(1)
latest.index=latest.index.to_period("M").to_timestamp("M")
equal(latest.reindex(p.index),p,"Independent monthly price sampling")
equal(p/p.shift(1)-1,rm,"Independent monthly return calculation")
s=pd.read_parquet(R/"monthly_strategy_returns.parquet")
benchmark=s.benchmark
check(len(s)==B["months"] and str(s.index[0].date())==B["sample_start"] and str(s.index[-1].date())==B["sample_end"],"Common sample dates and count")
check(s.index.equals(pd.date_range(s.index.min(),s.index.max(),freq="ME")),"Consecutive full months")
equal(benchmark,rm.loc[s.index,"BENCHMARK"],"Price benchmark returns")
strategies=["baseline","buffer","long_short","risk_adjusted","inverse_vol"]
# Independent formation check: derive the actual ranks using only history
# available at each month-end; compare every target, including the buffer.
saved={k:pd.read_parquet(R/f"weights_target_{k}.parquet") for k in strategies}
equities=p.columns.drop("BENCHMARK")
mom=p[equities].shift(1)/p[equities].shift(13)-1
members=set()
eligible_counts=[]
for i,date in enumerate(p.index):
    liq=tv.loc[:date].tail(60)
    median=liq.median().where(liq.count()==60)
    score=mom.loc[date].where((median>=B["liquidity_proxy_minimum_inr"])&p.loc[date,equities].notna())
    ranking=sorted(score.dropna().index,key=lambda name:(-score[name],name))
    eligible_counts.append(len(ranking))
    n=len(ranking); expected={k:pd.Series(0.,index=equities) for k in strategies}
    if n>=5:
        winners=ranking[:math.ceil(n/5)]; losers=ranking[-math.ceil(n/5):]
        expected["baseline"].loc[winners]=1/len(winners)
        expected["long_short"].loc[winners]=1/len(winners)
        expected["long_short"].loc[losers]=-1/len(losers)
        members=set(ranking[:math.ceil(n/10)]) | (members & set(ranking[:math.ceil(2*n/5)]))
        expected["buffer"].loc[sorted(members)]=1/len(members)
        hist=rm[equities].iloc[max(0,i-12):i]
        vol=hist.std(ddof=1).where((hist.count()==12)&(hist.std(ddof=1)>0))
        adj=(score/vol).dropna()
        ranked=sorted(adj.index,key=lambda name:(-adj[name],name))
        if len(ranked)>=5:
            win=ranked[:math.ceil(len(ranked)/5)]
            expected["risk_adjusted"].loc[win]=1/len(win)
        if vol.loc[winners].notna().all():
            inverse=1/vol.loc[winners]
            expected["inverse_vol"].loc[winners]=inverse/inverse.sum()
    else:
        members=set()
    for k in strategies:
        equal(saved[k].loc[date,equities],expected[k],f"{k}: independent formation {date.date()}")
eligible=pd.read_csv(R/"monthly_eligible_count.csv",index_col=0).iloc[:,0].to_numpy()
equal(eligible_counts,eligible,"Independent eligible counts")
for k in strategies:
    w=pd.read_parquet(R/f"weights_exec_{k}.parquet")
    t=saved[k]
    equal(w.iloc[1:].values,t.iloc[:-1].values,f"{k}: exact one-month execution lag")
    check(np.all(w.iloc[0].values==0),f"{k}: starts from cash")
    v=rm[w.columns].loc[s.index].values; e=w.loc[s.index].values
    check(not np.any(np.isnan(v)&(np.abs(e)>1e-12)),f"{k}: no missing held returns")
    g=np.sum(np.where(e==0,0,e*v),axis=1)
    u=np.abs(np.diff(np.vstack([np.zeros(w.shape[1]),w.values]),axis=0)).sum(axis=1)/2
    equal(g,s[k+"_gross"],f"{k}: return attribution")
    equal(pd.Series(u,index=w.index).loc[s.index],s[k+"_turnover"],f"{k}: one-way turnover")
    for bps in B["cost_bps"]:equal(g-s[k+"_turnover"]*bps/10000,s[f"{k}_net{bps}"],f"{k}: cost {bps} bps")

def metrics(x,b=None,u=None,cont=True):
    x=np.asarray(x); n=len(x); sd=np.std(x,ddof=1); mu=x.mean()
    ans=dict(n_months=n,annualized_vol=sd*math.sqrt(12),sharpe=mu/sd*math.sqrt(12),
      sortino=mu/math.sqrt(np.mean(np.clip(x,None,0)**2))*math.sqrt(12) if (x<0).any() else np.nan,mean_monthly_return=mu,
      annualized_arithmetic_mean=mu*12,avg_monthly_turnover=np.nan if u is None else np.mean(u))
    ans.update(cagr=np.nan,max_drawdown=np.nan,calmar=np.nan,nw_tstat_excess=np.nan,nw_pvalue_asymptotic=np.nan)
    if cont:
        wealth=np.r_[1,np.cumprod(1+x)]; cagr=wealth[-1]**(12/n)-1
        dd=np.min(wealth/np.maximum.accumulate(wealth)-1)
        ans.update(cagr=cagr,max_drawdown=dd,calmar=cagr/abs(dd))
        if b is not None:
            d=x-np.asarray(b); z=d-d.mean(); q=min(3,n-1)
            delta=np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])
            bartlett=np.clip(1-delta/(q+1),0,None)
            t=d.mean()/np.sqrt(z@bartlett@z/n**2)
            ans.update(nw_tstat_excess=t,nw_pvalue_asymptotic=2*norm.cdf(-abs(t)))
    return ans
def compare(row,calc,label):
    for key,value in calc.items():equal(row[key],value,f"{label}: {key}")
t1=pd.read_csv(R/"table1_summary.csv")
check(set(zip(t1.strategy,t1.cost_bps))=={("benchmark",0)}|{(k,c) for k in strategies for c in (0,25,50)} and len(t1)==16,"Table 1 complete unique rows")
for _,row in t1.iterrows():
    k=row.strategy; c=int(row.cost_bps)
    compare(row,metrics(benchmark) if k=="benchmark" else metrics(s[f"{k}_net{c}"],benchmark,s[k+"_turnover"]),f"Table 1 {k}/{c}")
t2=pd.read_csv(R/"table2_cost_grid.csv")
check(set(zip(t2.strategy,t2.cost_bps))=={(k,c) for k in ("baseline","buffer") for c in B["cost_bps"]} and len(t2)==12,"Table 2 complete unique rows")
for _,row in t2.iterrows():
    k=row.strategy; c=int(row.cost_bps); u=s[k+"_turnover"]
    g=metrics(s[k+"_gross"],benchmark,u); n=metrics(s[f"{k}_net{c}"],benchmark,u)
    compare(row,dict(gross_cagr=g["cagr"],net_cagr=n["cagr"],gross_sharpe=g["sharpe"],net_sharpe=n["sharpe"],gross_annualized_vol=g["annualized_vol"],net_annualized_vol=n["annualized_vol"],avg_monthly_turnover=u.mean(),mean_monthly_cost=u.mean()*c/10000,net_max_drawdown=n["max_drawdown"],net_nw_tstat_excess=n["nw_tstat_excess"]),f"Table 2 {k}/{c}")
t3=pd.read_csv(R/"table3_robustness.csv")
check(len(t3)==33 and not t3.duplicated(["test","sample","strategy"]).any(),"Table 3 complete unique rows")
check(C["benchmark_positive_months"]==int((benchmark>0).sum()) and C["benchmark_negative_months"]==int((benchmark<0).sum()) and C["benchmark_zero_months"]==int((benchmark==0).sum()),"Regime counts")
decay=pd.read_csv(R/"cost_decay_all_strategies.csv")
check(len(decay)==len(strategies)*len(B["cost_bps"]) and not decay.duplicated(["strategy","cost_bps"]).any(),"Complete cost-decay series")
for _,row in decay.iterrows():
    x=s[f"{row.strategy}_net{int(row.cost_bps)}"]
    equal(row.net_sharpe,x.mean()/x.std(ddof=1)*np.sqrt(12),f"Cost decay {row.strategy}/{row.cost_bps}")
events=pd.read_csv(R/"flagged_event_month_exposure.csv")
expected_events={(v["date"],v["ticker"],k) for v in A["flagged_extreme_returns"] for k in strategies if pd.Timestamp(v["date"]).to_period("M").to_timestamp("M") in s.index}
check(set(zip(events.date,events.ticker,events.strategy))==expected_events and len(events)==len(expected_events),"Complete event attribution")
for _,v in events.iterrows():
    date=pd.Timestamp(v.date).to_period("M").to_timestamp("M")
    e=pd.read_parquet(R/f"weights_exec_{v.strategy}.parquet").at[date,v.ticker]
    x=rm.at[date,v.ticker]
    check(str(date.date())==v.event_month,f"Event month {v.date}/{v.ticker}/{v.strategy}")
    equal(v.return_decimal,reported[(v.date,v.ticker)],"Event daily return")
    equal(v.executed_weight,e,"Event weight")
    equal(v.stock_monthly_return,x,"Event monthly return")
    equal(v.weight_times_month_return,0. if e==0 else e*x,"Event contribution")
for _,row in t3.iterrows():
    k=row.strategy; c=int(row.cost_bps); start,end=row["first_observation"],row["last_observation"]
    mask={"2016–2019":(s.index.year>=2016)&(s.index.year<=2019),"2020–2022":s.index.year.isin([2020,2021,2022]),"2023–2026":(s.index.year>=2023)&(s.index.year<=2026),"Benchmark up":benchmark>0,"Benchmark down":benchmark<0,"Full sample":np.ones(len(s),dtype=bool)}[row["sample"]]
    sub=s.loc[mask]; check(str(sub.index[0].date())==start and str(sub.index[-1].date())==end,f"Table 3 dates {row['sample']}/{k}")
    compare(row,metrics(sub.benchmark if k=="benchmark" else sub[f"{k}_net{c}"],None if k=="benchmark" else sub.benchmark,None if k=="benchmark" else sub[k+"_turnover"],row["test"]!="regime"),f"Table 3 {row['sample']}/{k}")
roots=pd.read_csv(R/"break_even.csv")
for _,row in roots.iterrows():
    k=row.strategy; c=row.break_even_bps; x=s[k+"_gross"]-s[k+"_turnover"]*c/10000
    val=x.mean()/x.std(ddof=1)*np.sqrt(12)
    if row.status=="already_at_or_below_threshold":check(c==0 and val<=row.target_sharpe,f"Root {k}/{row.target}: already below")
    else:equal(val,row.target_sharpe,f"Root {k}/{row.target}: Sharpe equality")
for name in ["fig1_cum_wealth.png","fig2_drawdown.png","fig3_cost_decay.png"]:
    with Image.open(R/name) as im:
        check(im.width>1800 and im.height>900 and all(abs(d-300)<.1 for d in im.info["dpi"]),f"300-DPI figure: {name}")
txt=(P/"momentum_paper.md").read_text(encoding="utf-8"); abstract=txt.split("## Abstract\n\n")[1].split("\n\nKeywords")[0]
check(200<=len(abstract.split())<=250,"Abstract 200–250 words")
for k in range(1,7):check(bool(re.search(rf"^## {k}\. ",txt,re.M)),f"Section {k}")
for k in range(1,4):
    check(len(re.findall(rf"\*\*Table {k}\.",txt))==1 and len(re.findall(rf"Table {k}\b",txt))>=2,f"Table {k} caption and in-text reference")
    check(len(re.findall(rf"^Figure {k}\.",txt,re.M))==1 and len(re.findall(rf"Figure {k}\b",txt))>=3,f"Figure {k} caption and in-text reference")
for k in range(1,7):check(r"\tag{"+str(k)+"}" in txt,f"Equation {k}")
for k in ["baseline","buffer"]:
    a=t1[(t1.strategy==k)&(t1.cost_bps==25)].iloc[0]
    for value in [f"{a.sharpe:.3f}",f"{100*a.avg_monthly_turnover:.2f}%"]:
        check(value in abstract,f"Abstract {k}: {value}")
    for c in roots.loc[roots.strategy==k,"break_even_bps"]:
        check(f"{c:.2f}" in abstract,f"Abstract threshold {k}: {c:.2f}")
check(f"{t1.loc[t1.strategy=='benchmark','sharpe'].iloc[0]:.3f}" in abstract,"Abstract benchmark Sharpe")
# Reconcile every displayed cell in each Markdown table with its frozen source.
tables=re.findall(r"^\*\*Table (\d)\..*?\*\*\n\n((?:\|[^\n]+\|\n)+)",txt,re.M)
check(len(tables)==3,"Three manuscript table blocks")
parse=lambda x:[[c.strip() for c in line.strip("|").split("|")] for line in x.strip().splitlines()][2:]
pct=lambda v:"—" if pd.isna(v) else f"{100*v:.2f}%"
num=lambda v:"—" if pd.isna(v) else f"{v:.3f}"
values=parse(tables[0][1])
check(len(values)==len(t1),"Manuscript Table 1 row count")
labels={"benchmark":"NIFTY 500 price","baseline":"Equal-weight momentum","buffer":"Buffer momentum","long_short":"Long-short (hyp.)","risk_adjusted":"Vol-scaled momentum","inverse_vol":"Inverse-vol weighted"}
for cells,(_,row) in zip(values,t1.iterrows()):
    expected=[str(int(row.cost_bps)),pct(row.cagr),pct(row.annualized_vol),num(row.sharpe),num(row.sortino),pct(row.max_drawdown),num(row.calmar),pct(row.avg_monthly_turnover),num(row.nw_tstat_excess)]
    check(cells[0]==labels[row.strategy] and cells[1:]==expected,f"Manuscript Table 1 row {cells[0]}/{cells[1]}")
values=parse(tables[1][1])
check(len(values)==len(B["cost_bps"]) and {int(c[0]) for c in values}==set(B["cost_bps"]),"Manuscript Table 2 complete scenarios")
for cells in values:
    c=int(cells[0]); expected=[]
    for k in ["baseline","buffer"]:
        row=t2[(t2.strategy==k)&(t2.cost_bps==c)].iloc[0]
        expected.extend([pct(row.gross_cagr),pct(row.net_cagr),num(row.gross_sharpe),num(row.net_sharpe)])
    check(cells[1:]==expected,f"Manuscript Table 2 cost {c}")
values=parse(tables[2][1])
check(len(values)==6 and {c[0] for c in values}==set(t3["sample"]),"Manuscript Table 3 complete slices")
for cells in values:
    label=cells[0]; rows=t3[t3["sample"]==label]
    expected=[str(rows.n_months.iloc[0])]
    for k in ["baseline","buffer","risk_adjusted","inverse_vol","long_short","benchmark"]:
        row=rows[rows.strategy==k];expected.append("—" if row.empty else num(row.sharpe.iloc[0]))
    check(cells[1:]==expected,f"Manuscript Table 3 {label}")
pdf=PdfReader(P/"momentum_paper.pdf")
check(len(pdf.pages)>0 and all(page.extract_text().strip() for page in pdf.pages),"Readable nonempty PDF pages")
build=json.loads((P/"paper_build_audit.json").read_text(encoding="utf-8"))
author=build["author"]
check(author=="Sparsh Kumar" and pdf.metadata.author==author,"PDF author metadata")
check(f"**Author:** {author}" in txt and author in pdf.pages[0].extract_text(),"Author title block in PDF and Markdown")
for key,label in [("author_email","Email"),("author_phone","Phone")]:
    value=build[key]
    check(not value or (f"{label}: {value}" in txt and f"{label}: {value}" in pdf.pages[0].extract_text()),f"{label} title block agrees with build metadata")
pdftext=" ".join(page.extract_text() for page in pdf.pages)
for k in range(1,4):
    check(f"Table {k}." in pdftext and f"Figure {k}." in pdftext,f"PDF caption pair {k}")
for k in ["survivorship","look-ahead","borrow","corporate-action","price benchmark"]:
    check(k in txt.lower(),f"Limitation disclosure: {k}")
report={"status":"numerical_reconciliation_passed","checks_passed":len(checks),"checks":checks,"pdf_pages":len(pdf.pages),"publication_status":"exploratory_not_unbiased","remaining":["Point-in-time constituents and delisting history","Total-return benchmark","Independent corporate-action and demerger reconciliation","Historical traded-value and cost schedule, drift-aware execution and borrow data"]}
(P/"red_team_audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
(P/"red_team_audit.md").write_text(f"""# Red-team audit

**Result:** {len(checks)} numerical and structural assertions pass; {len(pdf.pages)} PDF pages. Numerical reconciliation is not evidence that vendor data are economically correct.

1. **Abstract, tables and prose:** reconcile the headline Sharpe ratios, turnover, and break-even values with the exact CSVs. All displayed cells of Tables 1–3 match their source rows after stated rounding. All underlying metric rows independently recompute from frozen returns and weights, including the three-lag Bartlett HAC statistic. Event attribution, regime counts, cost-decay curves and table completeness are checked.
2. **Timing:** Independent liquidity screening, rankings, quintile and buffer membership, weighting, exact lag, zero initial weight, no missing held returns, cost debits, and continuous common sample pass. Do not describe the study as free from all look-ahead: replace contemporary membership with historical point-in-time constituents and incorporate delistings before claiming an unbiased factor test.
3. **Benchmark:** replace the price-only benchmark with official NIFTY 500 TRI and rerun all three stages before comparative total-return claims.
4. **Corporate actions:** reconcile every flagged observation against authoritative exchange/company data; reconstruct demerged entitlements and validate the suspected adjustment-date discontinuity. Retain the stated exploratory disclaimer until these are resolved.
5. **Costs:** the round-trip scenario grid uses target-to-target half-L1 turnover, not realized trade notional. Replace the liquidity proxy with independently observed traded value, incorporate drift-aware turnover, historical tariffs, spread/impact, and borrow/financing if claiming implementability. Thresholds outside the scenario grid are model roots only.
6. **Presentation:** all three tables and figures have numbered captions and in-text references; six equations are numbered. Abstract meets the 200–250-word limit. All plots carry 300-DPI metadata. Manually confirm the IIMA working-paper revision date and author affiliations before submission.
7. **Remaining publication limitations:** zero risk-free rate, no out-of-sample test, no multifactor alpha, and unadjusted multiple comparisons. The draft is unpublished, exploratory, and not a verified unbiased trading result.
""",encoding="utf-8")
print(f"PASS: {len(checks)} independent checks; {len(pdf.pages)} PDF pages.")
