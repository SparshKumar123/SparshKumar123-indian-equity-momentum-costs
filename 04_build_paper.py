#!/usr/bin/env python3
"""Build the manuscript in Markdown and PDF from the frozen research outputs.

No empirical number in the manuscript is handwritten; all numerical result
sentences and tables are formatted directly from audited output files.
"""
from __future__ import annotations
import argparse, hashlib, html, io, json, os, re
from pathlib import Path
import pandas as pd
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, KeepTogether)
from PIL import Image as PILImage
import matplotlib
matplotlib.use("Agg")
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties

TITLE="Testing a Momentum Factor on Indian Equities After Transaction Costs"
AUTHOR="Sparsh Kumar"
DISPLAY={"benchmark":"NIFTY 500 price","baseline":"Equal-weight momentum","buffer":"Buffer momentum",
         "long_short":"Long-short (hyp.)","risk_adjusted":"Vol-scaled momentum","inverse_vol":"Inverse-vol weighted"}
PAPER_DATE="19 December 2026"
# Qualitative event descriptions, benchmark type, sample prose and conclusions
# are specific to the reviewed data vintage; do not silently use this template
# for another universe or TRI input.
FROZEN_DATA_AUDIT_SHA256="8ff6ec3bb397d380f75c7d9692395e79e8dab92a0d870d9a21cbff4525c9d273"

FROZEN_RESULT_SHA256={
    "table1_summary.csv":"bab418e948f5dda6d7cf4d1b230f5e957d8c99eb01387824f09055f4a2cfb5ca",
    "table2_cost_grid.csv":"3380b1eeb8433417268dce55ef1d08f63c8e4c4d67f4cdc353ff188aee264b12",
    "table3_robustness.csv":"f089327c3b46f9a407165cd47c9adef3effa25bd9f3a7862f0594bed8a1e4dca",
    "break_even.csv":"37386948d644a43b6564c6dedac99aea6f075c5c6d1b7ae13dd0d8cc71de4b00",
    "flagged_event_month_exposure.csv":"9a8a662d91b9949ce002d70fa03b76c4f88f3db8549b2287f79077e88796a11c"
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(x): return "—" if pd.isna(x) else f"{100*x:.2f}%"
def num(x,n=3): return "—" if pd.isna(x) else f"{x:.{n}f}"
def whole(x): return f"{int(x):,}"
def bps(x): return num(x,2)
def fmtdate(s): return pd.Timestamp(s).strftime("%b %Y")
def texesc(x): return str(x).replace("|","\\|")
def p(s):return ("p",s)
def hd(s):return ("h",s)
def sub(s):return ("sub",s)
def note(s):return ("note",s)
def eq(n,s):return ("eq",n,s)
def tbl(caption,headers,rows,foot,widths):return ("table",caption,headers,rows,foot,widths)
def fig(name,caption):return ("figure",name,caption)
PAGE=("page",)

def load(data,results):
    aud=json.loads((data/"data_audit.json").read_text())
    back=json.loads((results/"backtest_audit.json").read_text())
    rob=json.loads((results/"robustness_audit.json").read_text())
    if sha(data/"data_audit.json")!=FROZEN_DATA_AUDIT_SHA256:
        raise RuntimeError("This is a frozen-edition manuscript template. A different acquisition or TRI requires a new review and updated prose.")
    if back["status"]!="complete" or rob["status"]!="complete":
        raise RuntimeError("Stage 2 or Stage 3 is incomplete.")
    if back["data_audit_sha256"]!=sha(data/"data_audit.json") or rob["backtest_audit_sha256"]!=sha(results/"backtest_audit.json"):
        raise RuntimeError("Audit ancestry mismatch.")
    for root,manifest in [(data,aud),(results,back),(results,rob)]:
        for name,entry in manifest["outputs"].items():
            expected=entry["sha256"] if isinstance(entry,dict) else entry
            if sha(root/name)!=expected:
                raise RuntimeError("File hash mismatch: "+name)
    required_back={"table1_summary.csv","table2_cost_grid.csv","break_even.csv","fig1_cum_wealth.png","fig2_drawdown.png"}
    required_rob={"table3_robustness.csv","flagged_event_month_exposure.csv","fig3_cost_decay.png"}
    if not required_back.issubset(back["outputs"]) or not required_rob.issubset(rob["outputs"]):
        raise RuntimeError("Manuscript input manifest is incomplete.")
    for name,expected in FROZEN_RESULT_SHA256.items():
        if sha(results/name)!=expected:
            raise RuntimeError("Frozen-edition result differs: "+name+". Review and revise the manuscript before building a new edition.")
    table1=pd.read_csv(results/"table1_summary.csv")
    table2=pd.read_csv(results/"table2_cost_grid.csv")
    table3=pd.read_csv(results/"table3_robustness.csv")
    roots=pd.read_csv(results/"break_even.csv")
    events=pd.read_csv(results/"flagged_event_month_exposure.csv")
    def row(s,c=25):return table1[(table1.strategy==s)&(table1.cost_bps==c)].iloc[0]
    def root(s,t):return roots[(roots.strategy==s)&(roots.target==t)].iloc[0].break_even_bps
    def rr(sample,s):return table3[(table3["sample"]==sample)&(table3.strategy==s)].iloc[0]
    facts={"audit":aud,"back":back,"rob":rob,"t1":table1,"t2":table2,"t3":table3,"roots":roots,
        "events":events,"row":row,"root":root,"rr":rr}
    return facts

def technical(f):
    """Build the data, methodology and results sections from CSV/JSON outputs."""
    a,b,r=f["audit"],f["back"],f["rob"];t1,t2,t3=f["t1"],f["t2"],f["t3"]
    row,root,rr=f["row"],f["root"],f["rr"]
    x,y,z=row("baseline"),row("buffer"),row("benchmark",0)
    low=row("long_short");risk=row("risk_adjusted");inv=row("inverse_vol")
    reduction=1-y.avg_monthly_turnover/x.avg_monthly_turnover
    dmin,dmax=a["actual_daily_start_date"],a["actual_daily_end_date"]
    s3=[
    hd("3. Data and cost model"),
    p(f"We download daily Yahoo Finance equity history for a frozen NIFTY 200 constituent snapshot. The acquisition requests {a['requested_start_date']} through {a['requested_end_date_inclusive']} inclusive, and receives observations from {dmin} through {dmax}. All {whole(a['ticker_count'])} of {whole(a['requested_ticker_count'])} requested symbols have valid adjusted prices, vendor closes and volume. To avoid downloading each ticker twice, the script retrieves raw and adjusted fields in one request and applies yfinance's installed auto-adjust transformation; an independent explicit auto_adjust=True request for {a['equity_download']['auto_adjust_true_check']['ticker']} agrees on {whole(a['equity_download']['auto_adjust_true_check']['overlapping_observations'])} overlapping observations."),
    p(f"Across {whole(a['exchange_session_count_observed_union'])} observed exchange dates, adjusted-close missingness is {a['missing_value_percentage_adjusted_close_before_fill']:.2f}% before cleaning and {a['missing_value_percentage_adjusted_close_after_fill']:.2f}% after causal forward fill. The missingness denominator includes pre-listing or unavailable history. We carry prices forward for at most five observed sessions and never backfill volume. We preserve longer remaining gaps, flag adjacent observed daily returns above 40% in absolute value, and retain {whole(a['flagged_extreme_return_count'])} flagged observations without automatic repair. We inspect corporate-action context in the supplementary data-quality review."),
    p(f"We use the final common exchange session of each complete calendar month, label it month-end, and compute simple percentage-change returns without implicit filling. December 2026 is incomplete and excluded. The default benchmark is the NIFTY 500 price index (^CRSLDX), not the total-return index: {whole(a['benchmark_missing_session_count'])} daily benchmark observations are absent on the union calendar, but all month-end levels are available. Its exclusion of dividends favours comparison with dividend-adjusted equity series; it is not a matched total-return hurdle (NSE Indices, Total Return Index)."),
    p("For liquidity, we require a 60-session median of vendor close times reported volume of at least INR 50 million (5 crore), using 60 valid observations. This approximates traded value; vendor closes may already reflect split conventions and are not independently verified cash-market turnover. The universe is retrospective and does not include historical index exits or delistings."),
    p("The round-trip cost grid is 0, 10, 25, 50, 75 and 100 basis points (bps) per unit one-way turnover. It represents stylised brokerage, securities transaction tax, exchange charges, stamp duty, GST and spread/slippage together, not a historically calibrated tariff schedule. It excludes financing, borrow fees, nonlinear market impact and terminal liquidation."),
    ]
    s4=[
    hd("4. Methodology"),
    p("Index i denotes a security and t a calendar month-end. P is the vendor-adjusted closing price; V and C are observed volume and vendor close without dividend adjustment. Rank only eligible names with valid momentum and current month-end price. The liquidity rule uses data through formation month t:"),
    eq(1,r"L_{i,t}=\mathrm{median}_{d\in\mathcal{D}_{60,t}}\left(C_{i,d}V_{i,d}\right),\quad L_{i,t}\geq 50{,}000{,}000"),
    p("Our specified 12-1 momentum convention measures twelve months from t-13 through t-1, skipping the formation month's latest return. This is exactly prices.shift(1).pct_change(12), and differs from conventions using t-12 as the denominator."),
    eq(2,r"M_{i,t}=\frac{P_{i,t-1}}{P_{i,t-13}}-1"),
    p("Rank descending by M, resolve ties alphabetically, and equally weight the top ceil(20% of eligible names). Require at least five names. The hypothetical long-short factor holds the top and bottom quintiles at +100% and −100% of capital respectively (200% gross exposure). Its borrowing and financing are not modelled. Scale momentum by the sample standard deviation of twelve monthly returns ending at t-1 for the risk-adjusted rank; the inverse-volatility variant uses the baseline names and weights proportional to reciprocal volatility."),
    p("Let Q(q,t) be the top ceil(q × eligible count) names at t and H(t) the held membership. The buffer buys from the top 10%, retains held names inside the top 25%, retains existing names without new entries in the neutral 25–40% band, and exits names below the top 40% or otherwise ineligible. It equal-weights the resulting membership; it does not freeze existing weights."),
    eq(3,r"\mathcal{H}_t=\mathcal{Q}_{.10,t}\cup\left(\mathcal{H}_{t-1}\cap\mathcal{Q}_{.25,t}\right)\cup\left[\mathcal{H}_{t-1}\cap(\mathcal{Q}_{.40,t}\setminus\mathcal{Q}_{.25,t})\right]"),
    p("Targets formed at t-1 become the executed weights for the return ending at t. The program verifies exact lag alignment (w_exec = w_target.shift(1)) and prefix invariance after perturbing future data. Information available after the formation date cannot alter its weights, conditional on the fixed retrospective universe. The assumed month-end execution price still abstracts from closing-auction timing and slippage."),
    eq(4,r"w^{\mathrm{exec}}_{i,t}=w^{\mathrm{target}}_{i,t-1},\qquad R^{\mathrm{gross}}_t=\sum_i w^{\mathrm{exec}}_{i,t}r_{i,t}"),
    eq(5,r"T_t=\frac{1}{2}\sum_i\left|w^{\mathrm{exec}}_{i,t}-w^{\mathrm{exec}}_{i,t-1}\right|"),
    eq(6,r"R^{\mathrm{net}}_t(c)=R^{\mathrm{gross}}_t-\frac{c}{10{,}000}T_t"),
    p("Turnover is half the target-to-target absolute change, including entry from zero exposure. It does not account for weight drift between rebalances. We use zero monthly risk-free return; annualised Sharpe is mean monthly return divided by sample standard deviation times sqrt(12), Sortino uses downside root-mean-square versus zero, CAGR compounds monthly returns, max drawdown includes initial wealth of one, and Calmar divides CAGR by absolute maximum drawdown. Newey-West excess-return t-statistics use Bartlett weights with three lags; they test mean excess versus the benchmark, not factor alpha (Newey and West, 1987)."),
    ]
    # All table rows use the executed output, not pasted figures.
    rows1=[]
    for _,q in t1.iterrows():
        rows1.append([DISPLAY[q.strategy],str(int(q.cost_bps)),pct(q.cagr),pct(q.annualized_vol),
            num(q.sharpe),num(q.sortino),pct(q.max_drawdown),num(q.calmar),
            pct(q.avg_monthly_turnover),num(q.nw_tstat_excess)])
    rows2=[]
    for c in sorted(t2.cost_bps.unique()):
        g=t2[(t2.strategy=="baseline")&(t2.cost_bps==c)].iloc[0]
        h=t2[(t2.strategy=="buffer")&(t2.cost_bps==c)].iloc[0]
        rows2.append([str(int(c)),pct(g.gross_cagr),pct(g.net_cagr),num(g.gross_sharpe),num(g.net_sharpe),
                      pct(h.gross_cagr),pct(h.net_cagr),num(h.gross_sharpe),num(h.net_sharpe)])
    groups=[("subperiod","2016–2019"),("subperiod","2020–2022"),("subperiod","2023–2026"),
            ("regime","Benchmark up"),("regime","Benchmark down"),("weighting","Full sample")]
    rows3=[]
    for fam,label in groups:
        q=t3[(t3.test==fam)&(t3["sample"]==label)]
        vals=[]
        for st in ["baseline","buffer","risk_adjusted","inverse_vol","long_short","benchmark"]:
            j=q[q.strategy==st]
            vals.append(num(j.sharpe.iloc[0]) if len(j) else "—")
        rows3.append([label,str(int(q.n_months.iloc[0])),*vals])
    events=f["events"]
    def event(t,d,s):
        q=events[(events.ticker==t)&(events.date==d)&(events.strategy==s)]
        assert len(q)==1
        return q.weight_times_month_return.iloc[0]
    g100=t2[(t2.strategy=="baseline")&(t2.cost_bps==100)].iloc[0]
    h100=t2[(t2.strategy=="buffer")&(t2.cost_bps==100)].iloc[0]
    s5=[
    hd("5. Results and discussion"),
    sub("5.1 Full-sample performance"),
    p(f"The common realised sample comprises {whole(b['months'])} consecutive monthly returns, from {fmtdate(b['sample_start'])} through {fmtdate(b['sample_end'])}, after formation warm-up. The preceding formation-month eligible count ranges from {whole(b['eligible_count_min_at_signal'])} to {whole(b['eligible_count_max_at_signal'])} with median {whole(b['eligible_count_median_at_signal'])}. The audit confirms no missing realised benchmark or held-security return for any variant. We do not renormalise against realised missingness."),
    p(f"Table 1 reports the full-sample statistics. At 25 bps, baseline momentum earns a modelled CAGR of {pct(x.cagr)} and Sharpe {num(x.sharpe)}, versus benchmark {pct(z.cagr)} and {num(z.sharpe)}. Its Newey-West t-statistic for mean excess return is {num(x.nw_tstat_excess)}. The buffer produces CAGR {pct(y.cagr)}, Sharpe {num(y.sharpe)}, and monthly turnover {pct(y.avg_monthly_turnover)}, versus baseline turnover {pct(x.avg_monthly_turnover)}. This is a relative turnover reduction of {pct(reduction)} under the specified proxy."),
    tbl("Table 1. Full-sample portfolio statistics: March 2016–November 2026",
        ["Portfolio","Cost\nbps","CAGR","Ann. vol","Sharpe","Sortino","Max DD","Calmar","Turn/mo","NW t"],
        rows1,"Percentages are annualised where noted; turnover is monthly. NW t tests mean return minus the NIFTY 500 price benchmark; zero risk-free rate. Dash = not applicable. Long-short is hypothetical.",[113,33,49,45,41,42,48,42,46,39]),
    p(f"The volatility-scaled and inverse-volatility variants have 25-bps Sharpe ratios of {num(risk.sharpe)} and {num(inv.sharpe)}. The long-short factor posts Sharpe {num(low.sharpe)} and turnover {pct(low.avg_monthly_turnover)}; its benchmark comparison is descriptive given its different net exposure. These outcomes do not establish implementable alpha, because current-constituent selection, a price-only benchmark and corporate-action defects can bias the comparison."),
    PAGE,sub("5.2 Cost sensitivity and wealth"),
    p(f"Table 2 shows cost decay. At 100 bps, the baseline and buffer modelled net Sharpe ratios remain {num(g100.net_sharpe)} and {num(h100.net_sharpe)}, respectively. The buffer's gross Sharpe is slightly below the baseline's, but the lower turnover changes the ordering once costs are positive on the specified grid."),
    tbl("Table 2. Gross and net performance across round-trip cost assumptions",
        ["Cost bps","Base gross\nCAGR","Base net\nCAGR","Base gross\nSharpe","Base net\nSharpe",
         "Buffer gross\nCAGR","Buffer net\nCAGR","Buffer gross\nSharpe","Buffer net\nSharpe"],
        rows2,"Both strategies use the same benchmark, dates and cost definition. At zero cost, gross and net coincide. Full-precision statistics and turnover appear in table2_cost_grid.csv.",[44,57,57,56,56,57,57,56,56]),
    p(f"The first non-negative cost at which the baseline's net Sharpe is no greater than benchmark Sharpe is {bps(root('baseline','benchmark_sharpe'))} bps; the corresponding buffer threshold is {bps(root('buffer','benchmark_sharpe'))} bps. The zero-Sharpe thresholds are {bps(root('baseline','zero_sharpe'))} and {bps(root('buffer','zero_sharpe'))} bps. These roots extend beyond the observed scenario grid and are algebraic extrapolations of a constant linear-cost model, not realistic capacity estimates."),
    p("Figure 1 compares gross and cost-adjusted compounded wealth to the benchmark. The graph uses a logarithmic y-axis and initial wealth of one, which keeps proportional changes comparable across time."),
    fig("fig1_cum_wealth.png","Figure 1. Log-scale cumulative wealth for baseline gross, baseline net at 25/50 bps, buffer net at 25 bps, and the price-index benchmark. Monthly returns; initial wealth = 1."),
    PAGE,sub("5.3 Drawdown and cost decay"),
    p(f"Figure 2 shows the underwater paths. At 25 bps, baseline and buffer maximum drawdowns are {pct(x.max_drawdown)} and {pct(y.max_drawdown)}, compared with benchmark {pct(z.max_drawdown)}. Higher compound return does not eliminate large losses."),
    fig("fig2_drawdown.png","Figure 2. Month-end drawdown relative to the running peak, including initial wealth. Costs match Figure 1."),
    p("Figure 3 plots net Sharpe for all variants across the full cost grid. The winner-minus-loser strategy lies below the benchmark hurdle even without explicit transaction costs; borrow and financing costs would require additional analysis."),
    fig("fig3_cost_decay.png","Figure 3. Annualised net Sharpe as a function of round-trip bps per unit one-way turnover. The dashed line is the NIFTY 500 price-index Sharpe."),
    PAGE,sub("5.4 Subperiod and regime robustness"),
    p(f"Table 3 divides the common sample into three calendar subperiods and benchmark-sign regimes. At 25 bps, the baseline's Sharpe is {num(rr('2016–2019','baseline').sharpe)} in 2016–2019, {num(rr('2020–2022','baseline').sharpe)} in 2020–2022, and {num(rr('2023–2026','baseline').sharpe)} in 2023–2026. Positive results in each window do not identify a causal premium."),
    tbl("Table 3. Net Sharpe robustness at 25 bps by period, market regime and weighting",
        ["Sample","Months","Baseline","Buffer","Vol-scaled","Inv. vol","Long-short","Benchmark"],
        rows3,"Up/down means strictly positive/negative benchmark return. Conditional-month Sharpe scales the selected months by sqrt(12); no path-dependent metrics or HAC t-statistics are computed on nonconsecutive regime months. The full-sample weighting check isolates baseline and inverse-volatility portfolios.",[109,45,58,57,58,55,58,59]),
    p(f"The benchmark is positive in {whole(r['benchmark_positive_months'])} months and negative in {whole(r['benchmark_negative_months'])} months. Baseline conditional Sharpe is {num(rr('Benchmark up','baseline').sharpe)} in positive months and {num(rr('Benchmark down','baseline').sharpe)} in negative months; benchmark values are {num(rr('Benchmark up','benchmark').sharpe)} and {num(rr('Benchmark down','benchmark').sharpe)}. These are contemporaneous descriptive conditions, not an ex-ante market-timing rule. Inverse-volatility weighting does not improve full-sample Sharpe relative to the equal-weight baseline."),
    sub("5.5 Corporate-action and source-data qualification"),
    p(f"The {whole(a["flagged_extreme_return_count"])} flagged daily moves include genuine market-event volatility (PNB, YESBANK and INDUSINDBK), a restructuring/relisting (PATANJALI), a suspected adjustment-date error (MOTILALOFS), and demergers (TMPV and VEDL). We retain vendor values; the separate event review identifies the source and unresolved economic-return treatment for each. The baseline's executed exposure to MOTILALOFS in the flagged month contributes {pct(event('MOTILALOFS.NS','2024-01-01','baseline'))} to the portfolio's gross monthly return; its VEDL exposure in the demerger month contributes {pct(event('VEDL.NS','2026-04-30','baseline'))}. The buffer's VEDL exposure contributes {pct(event('VEDL.NS','2026-04-30','buffer'))}. These are whole-month weighted contributions, not the isolated daily event effect."),
    p("These diagnostics establish that vendor discontinuities reach reported returns. We do not substitute fabricated spin-off valuations, retrospectively remove problem names, or claim fully validated total shareholder returns. The evidence is exploratory pending security-level corporate-action reconciliation and a point-in-time membership panel."),
    ]
    return s3,s4,s5

def framing(f):
    """Build the abstract, introduction, related work, conclusion and references."""
    a,b=f["audit"],f["back"];row,root=f["row"],f["root"];x,y,z=row("baseline"),row("buffer"),row("benchmark",0)
    abstract=(f"We test whether cross-sectional equity momentum survives a transparent transaction-cost model in India. "
    f"We acquire daily Yahoo Finance adjusted closes and volume for {whole(a['ticker_count'])} securities in a frozen contemporary NIFTY 200 constituent snapshot from {a['requested_start_date']} through {a['requested_end_date_inclusive']}, screen on a trailing sixty-session traded-value proxy, and form monthly lagged winner portfolios. "
    f"The common realised sample covers {whole(b['months'])} months from {fmtdate(b['sample_start'])} to {fmtdate(b['sample_end'])}. "
    f"At a modelled round-trip cost of 25 basis points per unit one-way turnover, the equal-weight top quintile generates annualised net Sharpe {num(x.sharpe)} and average monthly turnover {pct(x.avg_monthly_turnover)}; the turnover-buffer rule generates Sharpe {num(y.sharpe)} and turnover {pct(y.avg_monthly_turnover)}. "
    f"The NIFTY 500 price benchmark has Sharpe {num(z.sharpe)}. "
    f"Benchmark-Sharpe break-even costs are {bps(root('baseline','benchmark_sharpe'))} and {bps(root('buffer','benchmark_sharpe'))} basis points for the baseline and buffer respectively; zero-Sharpe thresholds are {bps(root('baseline','zero_sharpe'))} and {bps(root('buffer','zero_sharpe'))}. "
    "Subperiod, conditional market-regime, and volatility-weighting checks compare the same realised sample framework. "
    "A causal weight lag and future-data perturbation tests verify temporal alignment conditional on the supplied universe. "
    "However, current-constituent selection creates survivorship and retrospective membership bias; the benchmark omits dividends; and unresolved corporate-action discontinuities affect some realised positions. "
    "The results therefore describe an exploratory, vendor-data backtest, not an unbiased estimate of investable excess returns. "
    "The cost thresholds are model roots rather than market capacity estimates, and the hypothetical long-short portfolio excludes borrow costs.")
    count=len(re.findall(r"\S+",abstract))
    assert 200<=count<=250, f"Abstract word count {count}"
    intro=[
      hd("1. Introduction"),
      p("Cross-sectional momentum ranks equities by their historical performance and holds recent winners, optionally shorting recent losers. Its practical appeal depends not only on gross returns, but also on trading frequency, liquidity, market frictions and the quality of the underlying historical data."),
      p("We investigate whether a transparent monthly momentum rule retains positive risk-adjusted returns after uniform trading costs in a liquid Indian large- and mid-cap equity universe. We compare an equal-weight top-quintile portfolio, a membership-buffer variant, a volatility-scaled rank, inverse-volatility weighting and a hypothetical winner-minus-loser factor. Our contribution is procedural: a fully auditable panel, dated signal formation, explicit turnover debits, a cost grid and numerical break-even thresholds."),
      p("We distinguish a modelled return difference from a feasible trading profit. The research uses a fixed contemporary universe, a price benchmark and vendor-adjusted closes with unresolved corporate-action issues, so the results cannot support an unbiased economic-performance claim. We report these limitations alongside the results rather than treating them as incidental caveats."),
    ]
    related=[
      hd("2. Related work"),
      p("Jegadeesh and Titman (1993) document cross-sectional return continuation through winner-minus-loser portfolios. Carhart (1997) incorporates a momentum factor into mutual fund performance attribution. Daniel and Moskowitz (2016) show that momentum can experience sharp reversals in stressed markets, motivating explicit drawdown and regime checks. Lesmond, Schill and Zhou (2004) question the economic profitability of conventional momentum when trading frictions are accounted for."),
      p("Indian evidence motivates the liquidity and implementation focus. Maheshwari and Dhankar (2017) examine winner and loser portfolios and control for size, value and illiquidity. Chui et al. (2023) study momentum and reversals conditional on liquidity in Indian equities. Agarwalla, Jacob and Varma (2013, revised working paper) construct Indian equity factors and explicitly address missing firms and survival bias. We extend this discussion with a contemporary, transparent transaction-cost grid and a turnover-buffer implementation rather than claiming a new discovery of the factor."),
    ]
    conclusion=[
     hd("6. Conclusion and limitations"),
     p(f"In the observed vendor-data sample, long-only momentum retains positive modelled Sharpe at every specified cost, and the membership buffer reduces target-to-target turnover while preserving strong modelled risk-adjusted performance. At 25 bps, the baseline and buffer Sharpe ratios are {num(x.sharpe)} and {num(y.sharpe)}. The hypothetical long-short strategy is weaker against the price benchmark. The results support further investigation of turnover-aware design, not a recommendation to invest."),
     p("The principal limitation is retrospective NIFTY 200 membership. Delisted and departed firms are absent, and present membership conveys future information. The weight lag prevents contemporaneous return selection conditional on the snapshot, but does not eliminate this universe-level look-ahead. A matched NIFTY 500 TRI, point-in-time constituents and delisting returns, independent corporate-action histories including demerged entitlements, and actual historical NSE traded-value and cost data are necessary for a defensible investable test."),
     p("The liquidity proxy uses vendor close times volume, quote availability can be incomplete, and trade-at-close timing and weight drift are simplified. Costs omit crowding, nonlinear impact, financing and borrow. The SEBI short-selling framework (2024) prohibits naked short selling and requires settlement obligations to be met; we do not model eligible borrow, lending availability, margin or execution. Zero risk-free Sharpe and unadjusted multiple comparisons limit interpretation. No out-of-sample or multifactor alpha claim is made."),
    ]
    refs=[
     "Agarwalla, S. K., Jacob, J., and Varma, J. R. (2013; revised working paper). Four Factor Model in Indian Equities Market. IIM Ahmedabad, W.P. 2013-09-05. https://www.iima.ac.in/publication/four-factor-model-indian-equities-market. Verify revision-date metadata manually before submission.",
     "Carhart, M. M. (1997). On Persistence in Mutual Fund Performance. Journal of Finance, 52(1), 57–82. https://doi.org/10.1111/j.1540-6261.1997.tb03808.x",
     "Chui, A., Ranganathan, K., Rohit, A., and Veeraraghavan, M. (2023). Momentum, reversals and liquidity: Indian evidence. Pacific-Basin Finance Journal, 82, 102193. https://doi.org/10.1016/j.pacfin.2023.102193",
     "Daniel, K., and Moskowitz, T. J. (2016). Momentum crashes. Journal of Financial Economics, 122(2), 221–247. https://doi.org/10.1016/j.jfineco.2015.12.002",
     "Jegadeesh, N., and Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency. Journal of Finance, 48(1), 65–91. https://doi.org/10.1111/j.1540-6261.1993.tb04702.x",
     "Lesmond, D. A., Schill, M. J., and Zhou, C. (2004). The illusory nature of momentum profits. Journal of Financial Economics, 71(2), 349–380. https://doi.org/10.1016/S0304-405X(03)00206-X",
     "Maheshwari, S., and Dhankar, R. S. (2017). Momentum anomaly: evidence from the Indian stock market. Journal of Advances in Management Research, 14(1), 3–22. https://doi.org/10.1108/JAMR-11-2015-0081",
     "Newey, W. K., and West, K. D. (1987). A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica, 55(3), 703–708. https://doi.org/10.2307/1913610",
     "NSE Indices. NIFTY 200 index and constituent list. https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-200",
     "NSE Indices. Total Return Index. https://www.niftyindices.com/resources/index-concepts/total-return-index",
     "SEBI (2024). Framework for Short Selling. Circular SEBI/HO/MRD/MRD-PoD-3/P/CIR/2024/1, 5 January. https://www.sebi.gov.in/legal/circulars/jan-2024/framework-for-short-selling_80448.html",
     "Yahoo Finance / yfinance. NIFTY 500 (^CRSLDX) and NSE equity histories; yfinance download specification. https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html",
    ]
    return abstract,count,intro,related,conclusion,refs

def markdown(blocks,path,results,contact):
    lines=[f"# {TITLE}","",f"**Author:** {AUTHOR}",""]
    if contact:
        lines.extend([contact,""])
    lines.extend([f"Unpublished research manuscript | {PAPER_DATE}",""])
    for x in blocks:
        kind=x[0]
        if kind=="page":continue
        if kind in ("h","sub"):lines.extend(["## "+x[1] if kind=="h" else "### "+x[1],""])
        elif kind in ("p","note","ref"):lines.extend([x[1],""])
        elif kind=="eq":lines.extend([r"\["+x[2]+r"\tag{"+str(x[1])+r"}\]",""])
        elif kind=="table":
            _,c,heads,rows,foot,_=x
            lines.extend(["**"+c+"**","","| "+" | ".join(v.replace("\n"," ") for v in heads)+" |",
                          "| "+" | ".join(["---"]*len(heads))+" |"])
            lines.extend("| "+" | ".join(texesc(v) for v in r)+" |" for r in rows)
            lines.extend(["","*"+foot+"*",""])
        elif kind=="figure":lines.extend([f"![{x[2]}]({Path(os.path.relpath(results/x[1],path.parent)).as_posix()})","",x[2],""])
    path.write_text("\n".join(lines),encoding="utf-8",newline="\n")

def pdf_build(blocks,results,path,contact):
    # Academic typography, consistent one-column paper with editable Markdown source.
    # Matplotlib ships these fonts on Windows, macOS and Linux. This avoids
    # requiring a distribution-specific /usr/share/fonts pathname.
    fontroot=Path(matplotlib.get_data_path())/"fonts"/"ttf"
    for name,fn in [("PaperSerif","DejaVuSerif.ttf"),("PaperBold","DejaVuSerif-Bold.ttf"),
                    ("PaperItalic","DejaVuSerif-Italic.ttf"),("PaperSans","DejaVuSans.ttf"),("PaperSansBold","DejaVuSans-Bold.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(fontroot/fn)))
    ink=colors.HexColor("#202831"); navy=colors.HexColor("#15344c"); grey=colors.HexColor("#5c6a74")
    W,H=A4;M=43;usable=W-2*M
    styles={
      "title":ParagraphStyle("title",fontName="PaperBold",fontSize=21,leading=26,textColor=navy,spaceAfter=8),
      "author":ParagraphStyle("author",fontName="PaperSansBold",fontSize=12,leading=15,textColor=navy,spaceAfter=4),
      "contact":ParagraphStyle("contact",fontName="PaperSans",fontSize=9,leading=12,textColor=ink,spaceAfter=5),
      "meta":ParagraphStyle("meta",fontName="PaperSans",fontSize=9,leading=12,textColor=grey,spaceAfter=12),
      "h":ParagraphStyle("h",fontName="PaperBold",fontSize=14,leading=18,textColor=navy,spaceBefore=8,spaceAfter=8,keepWithNext=True),
      "sub":ParagraphStyle("sub",fontName="PaperSansBold",fontSize=11,leading=14,textColor=navy,spaceBefore=8,spaceAfter=5,keepWithNext=True),
      "p":ParagraphStyle("p",fontName="PaperSerif",fontSize=10,leading=14.3,textColor=ink,spaceAfter=7),
      "note":ParagraphStyle("note",fontName="PaperSerif",fontSize=8.25,leading=11,textColor=grey,spaceAfter=8),
      "caption":ParagraphStyle("cap",fontName="PaperSansBold",fontSize=9.6,leading=12,textColor=navy,spaceBefore=7,spaceAfter=6,keepWithNext=True),
      "figurecaption":ParagraphStyle("figcap",fontName="PaperSerif",fontSize=8.8,leading=11.5,textColor=ink,spaceBefore=3,spaceAfter=8),
      "ref":ParagraphStyle("ref",fontName="PaperSerif",fontSize=8.15,leading=11.2,textColor=ink,spaceAfter=5),
      "thead":ParagraphStyle("thead",fontName="PaperSansBold",fontSize=7.1,leading=9,alignment=TA_CENTER,textColor=colors.white),
      "tcell":ParagraphStyle("tcell",fontName="PaperSans",fontSize=7.7,leading=10,textColor=ink,alignment=TA_CENTER),
      "tleft":ParagraphStyle("tleft",fontName="PaperSans",fontSize=7.7,leading=10,textColor=ink),
      "eqnum":ParagraphStyle("eqnum",fontName="PaperSerif",fontSize=10,leading=12,alignment=TA_CENTER,textColor=ink),
    }
    def para(s,sty):return Paragraph(html.escape(s).replace("\n","<br/>"),styles[sty])
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=M,leftMargin=M,topMargin=50,bottomMargin=45,
                      title=TITLE,subject="Exploratory empirical momentum backtest",author=AUTHOR)
    story=[para(TITLE,"title"),para(AUTHOR,"author")]
    if contact:
        story.append(para(contact,"contact"))
    story.append(para("Unpublished empirical research manuscript  |  "+PAPER_DATE,"meta"))
    # Keep equation image buffers or paths alive until build completes.
    buffers=[]
    for x in blocks:
        kind=x[0]
        if kind=="page":
            story.append(PageBreak());continue
        if kind in ("h","sub","p","note","ref"):
            story.append(para(x[1],kind))
        elif kind=="eq":
            buf=io.BytesIO()
            math_to_image("$"+x[2]+"$",buf,prop=FontProperties(size=13),dpi=300,format="png",color="#17232d")
            buf.seek(0); buffers.append(buf)
            iw,ih=PILImage.open(buf).size;buf.seek(0)
            wid=min(usable-44,iw*72/300); ht=wid*ih/iw
            t=Table([[Image(buf,width=wid,height=ht),para("("+str(x[1])+")","eqnum")]],
                    colWidths=[usable-28,28],hAlign="CENTER")
            t.setStyle(TableStyle([("ALIGN",(0,0),(0,0),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                                   ("TOPPADDING",(0,0),(-1,-1),2),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
            story.append(t)
        elif kind=="table":
            _,ca,heads,rows,foot,widths=x
            scale=usable/sum(widths)
            contents=[[para(h,"thead") for h in heads]]
            contents.extend([[para(str(v),"tleft" if i==0 else "tcell") for i,v in enumerate(rr)] for rr in rows])
            t=Table(contents,colWidths=[w*scale for w in widths],repeatRows=1,hAlign="LEFT")
            t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),
              ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f7")]),
              ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),3),
              ("RIGHTPADDING",(0,0),(-1,-1),3),("TOPPADDING",(0,0),(-1,-1),4),
              ("BOTTOMPADDING",(0,0),(-1,-1),4),("LINEBELOW",(0,-1),(-1,-1),.65,navy)]))
            story.extend([para(ca,"caption"),t,Spacer(1,4),para(foot,"note")])
        elif kind=="figure":
            _,name,ca=x;fp=results/name
            with PILImage.open(fp) as im:iw,ih=im.size
            width=usable-5; height=width*ih/iw
            # Figures 2 and 3 share a page. Keep their detail readable.
            maxh=235 if name in ("fig2_drawdown.png","fig3_cost_decay.png") else 270
            if height>maxh:width*=maxh/height;height=maxh
            drawing=Image(str(fp),width=width,height=height,hAlign="CENTER")
            story.append(KeepTogether([drawing,para(ca,"figurecaption")]))
    def chrome(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor("#d3dce2"));canvas.line(M,H-34,W-M,H-34)
        canvas.setFillColor(grey);canvas.setFont("PaperSans",7.3)
        canvas.drawString(M,H-26,"MOMENTUM ON INDIAN EQUITIES  |  UNPUBLISHED RESEARCH")
        canvas.line(M,32,W-M,32);canvas.drawString(M,20,"Exploratory backtest · retrospective universe · price benchmark")
        canvas.drawRightString(W-M,20,str(doc.page));canvas.restoreState()
    doc.build(story,onFirstPage=chrome,onLaterPages=chrome)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data-dir",type=Path,default=Path("data"));ap.add_argument("--results-dir",type=Path,default=Path("results"))
    ap.add_argument("--paper-dir",type=Path,default=Path("paper"))
    ap.add_argument("--author-email",default=os.getenv("MOMENTUM_AUTHOR_EMAIL",""),help="Optional correspondence email (or MOMENTUM_AUTHOR_EMAIL)")
    ap.add_argument("--author-phone",default=os.getenv("MOMENTUM_AUTHOR_PHONE",""),help="Optional correspondence phone (or MOMENTUM_AUTHOR_PHONE)")
    ap.add_argument("--save-draft-sections", action="store_true", help="Also export intermediate section drafts.")
    args=ap.parse_args()
    email,phone=args.author_email.strip(),args.author_phone.strip()
    if email and not re.fullmatch(r"[^\s@<>|]+@[^\s@<>|]+\.[^\s@<>|]+",email):
        ap.error("Invalid author email")
    if phone and not re.fullmatch(r"\+?[0-9 ()-]{7,24}",phone):
        ap.error("Invalid author phone")
    contact=" | ".join(v for v in (f"Email: {email}" if email else "",f"Phone: {phone}" if phone else "") if v)
    f=load(args.data_dir,args.results_dir)
    args.paper_dir.mkdir(exist_ok=True,parents=True)
    s3,s4,s5=technical(f)
    abstract,count,intro,related,conclusion,refs=framing(f)
    blocks=[hd("Abstract"),p(abstract),note("Keywords: cross-sectional momentum; transaction costs; Indian equities; turnover; survivorship bias."),*intro,
      PAGE,*related,*s3,PAGE,*s4,PAGE,*s5,PAGE,*conclusion,
      hd("References"),*[("ref",ref) for ref in refs],
      note("Corporate-action event sources and exact flagged returns are supplied in data_quality_review.csv. All numerical tables originate in the executed CSV outputs. Check benchmark TRI availability and venue-specific formatting before external submission.")]
    md=args.paper_dir/"momentum_paper.md";pdf=args.paper_dir/"momentum_paper.pdf"
    markdown(blocks,md,args.results_dir,contact);pdf_build(blocks,args.results_dir,pdf,contact)
    if args.save_draft_sections:
        markdown([*s3,*s4,*s5],args.paper_dir/"pass1_core_sections.md",args.results_dir,contact)
        markdown([hd("Abstract"),p(abstract),*intro,*related,*conclusion,hd("References"),*[("ref",x) for x in refs]],args.paper_dir/"pass2_framing.md",args.results_dir,contact)
    (args.paper_dir/"paper_build_audit.json").write_text(json.dumps({"abstract_word_count":count,
       "tables":[1,2,3],"figures":[1,2,3],"numbered_equations":[1,2,3,4,5,6],
       "source_files":["data/data_audit.json","results/table1_summary.csv","results/table2_cost_grid.csv","results/table3_robustness.csv","results/break_even.csv","results/flagged_event_month_exposure.csv"],
       "author":AUTHOR,"author_email":email,"author_phone":phone,"status":"built"},indent=2)+"\n")
    print(f"Built {pdf} and {md}; abstract word count = {count}")
if __name__=="__main__":main()
