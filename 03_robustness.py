#!/usr/bin/env python3
"""Stage 3: subperiods, conditional regimes, weighting and cost-decay checks."""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spec=importlib.util.spec_from_file_location("momentum_backtest",Path(__file__).with_name("02_backtest.py"))
bt=importlib.util.module_from_spec(spec);spec.loader.exec_module(bt)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,default=Path("results"))
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    args=p.parse_args();out=args.out_dir
    audit=json.loads((out/"backtest_audit.json").read_text())
    if audit["status"]!="complete":raise RuntimeError("Stage 2 incomplete.")
    for name,h in audit["outputs"].items():
        if bt.sha(out/name)!=h:raise RuntimeError("Stage 2 output hash mismatch: "+name)
    # Validate the entire ancestry before computing or writing Stage 3.
    stage1,_,rm,_=bt.load_inputs(args.data_dir)
    if bt.sha(args.data_dir/"data_audit.json")!=audit["data_audit_sha256"]:
        raise RuntimeError("Stage 1 audit vintage mismatch.")
    required={"monthly_strategy_returns.parquet", *[f"weights_exec_{k}.parquet" for k in bt.STRATEGIES]}
    if not required.issubset(audit["outputs"]):
        raise RuntimeError("Stage 2 manifest omits required inputs.")
    r=pd.read_parquet(out/"monthly_strategy_returns.parquet")
    if len(r)!=audit["months"] or not r.index.equals(pd.date_range(audit["sample_start"],audit["sample_end"],freq="ME")):
        raise ValueError("Stage 2 realised sample disagrees with its audit.")
    if r.isna().any().any():raise ValueError("Missing observations in Stage 2 series.")
    b=r["benchmark"]
    primary=bt.PRIMARY_COST
    slices=[
      ("subperiod","2016–2019",(r.index.year>=2016)&(r.index.year<=2019)),
      ("subperiod","2020–2022",r.index.year.isin([2020,2021,2022])),
      ("subperiod","2023–2026",(r.index.year>=2023)&(r.index.year<=2026)),
      ("regime","Benchmark up",b>0),("regime","Benchmark down",b<0),
      ("weighting","Full sample",np.ones(len(r),dtype=bool)),
    ]
    rows=[]
    for family,label,mask in slices:
        ix=r.index[np.asarray(mask)]
        if len(ix)<2:
            raise RuntimeError("Too few observations for robustness slice: "+label)
        contiguous=(family!="regime")
        strategies=list(bt.STRATEGIES)+["benchmark"] if family!="weighting" else ["baseline","inverse_vol","benchmark"]
        for k in strategies:
            col="benchmark" if k=="benchmark" else f"{k}_net{primary}"
            x=r.loc[ix,col]
            turns=None if k=="benchmark" else r.loc[ix,k+"_turnover"]
            rr=bt.metrics(x,None if k=="benchmark" else b.loc[ix],turns,contiguous)
            rows.append({"test":family,"sample":label,"strategy":k,
                        "cost_bps":0 if k=="benchmark" else primary,
                        "first_observation":str(ix[0].date()),"last_observation":str(ix[-1].date()),
                        **rr})
    pd.DataFrame(rows).to_csv(out/"table3_robustness.csv",index=False,float_format="%.12g",lineterminator="\n")
    fig,ax=plt.subplots(figsize=(8.7,4.8))
    cols={"baseline":"#174c76","buffer":"#784d9d","long_short":"#d58c37",
          "risk_adjusted":"#148575","inverse_vol":"#ac4d61"}
    decay=[]
    for k in bt.STRATEGIES:
        vals=[bt.sharpe(r[f"{k}_net{c}"]) for c in bt.COSTS]
        ax.plot(bt.COSTS,vals,marker="o",ms=4.2,lw=1.55,color=cols[k],label=bt.LABELS[k])
        decay.extend({"strategy":k,"cost_bps":c,"net_sharpe":v} for c,v in zip(bt.COSTS,vals))
    bench=bt.sharpe(b)
    ax.axhline(bench,color="#656b73",ls="--",lw=1.3,label="Benchmark Sharpe")
    ax.axhline(0,color="#a3aab3",lw=.8)
    ax.set_xlabel("Round-trip transaction cost (bps per unit one-way turnover)")
    ax.set_ylabel("Annualized net Sharpe (zero risk-free rate)")
    ax.set_xticks(bt.COSTS)
    ax.set_title("Figure 3. Net Sharpe decay across transaction costs",loc="left",weight="bold",fontsize=12)
    ax.legend(loc="best",fontsize=7.5,frameon=False,ncol=2);bt.style(ax)
    fig.tight_layout();fig.savefig(out/"fig3_cost_decay.png",dpi=300,bbox_inches="tight");plt.close(fig)
    pd.DataFrame(decay).to_csv(out/"cost_decay_all_strategies.csv",index=False,float_format="%.12g",lineterminator="\n")
    # Ex post attribution only, not a trading rule or retrospectively screened universe.
    executed={k:pd.read_parquet(out/f"weights_exec_{k}.parquet") for k in bt.STRATEGIES}
    rows_event=[]
    for evt in stage1["flagged_extreme_returns"]:
        d=pd.Timestamp(evt["date"]); month=d.to_period("M").to_timestamp("M"); ticker=evt["ticker"]
        if month not in r.index:continue
        for k in bt.STRATEGIES:
            w=executed[k].at[month,ticker]
            rr=rm.at[month,ticker]
            rows_event.append({**evt,"event_month":str(month.date()),"strategy":k,
                               "executed_weight":w,"stock_monthly_return":rr,"weight_times_month_return":0.0 if w==0 and pd.isna(rr) else w*rr})
    pd.DataFrame(rows_event,columns=["date","ticker","return_decimal","event_month","strategy","executed_weight","stock_monthly_return","weight_times_month_return"]).to_csv(out/"flagged_event_month_exposure.csv",index=False,float_format="%.12g",lineterminator="\n")
    payload={"stage":"03_robustness","status":"complete","primary_cost_bps":primary,
      "benchmark_positive_months":int((b>0).sum()),"benchmark_negative_months":int((b<0).sum()),
      "benchmark_zero_months":int((b==0).sum()),
      "regime_metrics":"Regime classification is ex post for conditional description only; not a market timing strategy. Conditional annualization scales selected months by 12; path-dependent CAGR/drawdown/Calmar/HAC are omitted for nonconsecutive months.",
      "backtest_audit_sha256":bt.sha(out/"backtest_audit.json"),
      "outputs":{name:bt.sha(out/name) for name in ["table3_robustness.csv","fig3_cost_decay.png","cost_decay_all_strategies.csv","flagged_event_month_exposure.csv"]}}
    bt.write_json(out/"robustness_audit.json",payload)
    print(pd.DataFrame(rows)[["test","sample","strategy","n_months","sharpe","avg_monthly_turnover"]].to_string(index=False))
if __name__=="__main__":main()
