#!/usr/bin/env python3
"""lab6_learn.py - does CONTINUOUS LEARNING find tradable intraday patterns? Walk-forward replay on the logged 1h setups (data/cands.parquet),
day-flat exit (stop, 2R target, or forced flat 21:40 UTC), net of cost. Each week the learner sees ONLY trades that closed before that week,
scores every cell, and trades the cells it currently believes in during the coming week. -> report7.txt"""
import numpy as np, pandas as pd
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
df = pd.read_parquet("data/cands.parquet"); df = df[(df.tf == "1h") & (df.arch != "RANDOM")].copy()
df["r"] = df.Rflat2 - df.costR; df["wk"] = df.t // 604800; df["hr"] = (df.t % 86400) // 3600
df["sess"] = np.select([df.hr < 7, df.hr < 12, df.hr < 17], ["asia", "london", "ny"], "late")
df["tr"] = np.where((df.bits & 3) == 3, "with", np.where((df.bits & 3) == 0, "against", "mixed")); df["cheap"] = (df.bits.values >> 5) & 1
weeks = np.sort(df.wk.unique()); P(f"1h intraday setups: {len(df)} over {len(weeks)} weeks, 62 instruments, 5 pattern families. Baseline (take everything): avg {df.r.mean():+.3f}R, win {100*(df.r>0).mean():.1f}%")
def walk(keys, name, k=40, nmin=30, thr=0.0, window=None, warm=26):
    """shrunk mean = sum(r) / (n + k): a cell must show enough positive evidence to overcome a zero prior. window = weeks of memory (None = all)."""
    g = df.groupby(keys + ["wk"]).r.agg(["sum", "count"]).reset_index()
    piv_s = g.pivot_table(index="wk", columns=keys, values="sum", fill_value=0.0).reindex(weeks, fill_value=0.0)
    piv_n = g.pivot_table(index="wk", columns=keys, values="count", fill_value=0.0).reindex(weeks, fill_value=0.0)
    cs = piv_s.cumsum().shift(1).fillna(0); cn = piv_n.cumsum().shift(1).fillna(0)
    if window: cs = cs - cs.shift(window).fillna(0); cn = cn - cn.shift(window).fillna(0)
    sel = ((cs / (cn + k)) > thr) & (cn >= nmin); sel.iloc[:warm] = False
    R = (piv_s * sel).sum(axis=1); N = (piv_n * sel).sum(axis=1); base_s = piv_s.iloc[warm:].sum().sum(); base_n = piv_n.iloc[warm:].sum().sum()
    r, n = R.iloc[warm:], N.iloc[warm:]; t = r.sum() / (r.std(ddof=1) * np.sqrt(len(r))) if r.std() > 0 else np.nan
    half = len(r) // 2
    P(f"{name:<52}{piv_s.shape[1]:>6}{sel.iloc[warm:].sum(axis=1).mean():>8.1f}{int(n.sum()):>8}{n.sum()/len(r):>7.1f}{(r.sum()/n.sum() if n.sum() else np.nan):>+9.3f}{t:>+6.1f}"
      f"{(r.iloc[:half].sum()/max(n.iloc[:half].sum(),1)):>+9.3f}{(r.iloc[half:].sum()/max(n.iloc[half:].sum(),1)):>+9.3f}{base_s/base_n:>+9.3f}")
P(f"\n{'what the learner tracks (cell)':<52}{'cells':>6}{'active':>8}{'trades':>8}{'/week':>7}{'avg R':>9}{'t':>6}{'1st half':>9}{'2nd half':>9}{'take-all':>9}")
walk(["arch"], "pattern family")
walk(["arch", "sess"], "pattern x session")
walk(["arch", "tr"], "pattern x D+4H trend agreement")
walk(["arch", "sym"], "pattern x instrument")
walk(["arch", "sym", "side"], "pattern x instrument x side")
walk(["arch", "sym", "sess"], "pattern x instrument x session")
walk(["arch", "sess", "tr", "cheap"], "pattern x session x trend x cheap-stop")
walk(["arch", "sym"], "pattern x instrument, 26-week memory", window=26)
walk(["arch", "sym"], "pattern x instrument, 13-week memory", window=13, nmin=15, k=20)
walk(["arch", "sym", "sess"], "pattern x instrument x session, 26-week memory", window=26, nmin=15, k=20)
walk(["arch", "sym"], "pattern x instrument, strict (needs > +0.05R)", thr=0.05)
# persistence check: does a cell's past result predict its future result at all?
g = df.groupby(["arch", "sym", "sess"]); mid = np.median(weeks); a = df[df.wk < mid].groupby(["arch", "sym", "sess"]).r.agg(["mean", "count"]); b = df[df.wk >= mid].groupby(["arch", "sym", "sess"]).r.agg(["mean", "count"])
j = a.join(b, lsuffix="1", rsuffix="2").dropna(); j = j[(j.count1 >= 30) & (j.count2 >= 30)]
P(f"\npersistence: correlation between a cell's avg R in the first half and in the second half ({len(j)} pattern x instrument x session cells with 30+ trades each): {j.mean1.corr(j.mean2):+.3f}")
top = j[j.mean1 >= j.mean1.quantile(0.9)]; bot = j[j.mean1 <= j.mean1.quantile(0.1)]
P(f"  best 10% of cells in the first half averaged {top.mean1.mean():+.3f}R then {top.mean2.mean():+.3f}R in the second half; worst 10% averaged {bot.mean1.mean():+.3f}R then {bot.mean2.mean():+.3f}R")
open("report7.txt", "w").write("\n".join(out))
