#!/usr/bin/env python3
"""Diagnose the FundingPips trade log: where does the money go?  usage: tradelog_diag.py <xlsx>"""
import sys, pandas as pd, numpy as np
df = pd.read_excel(sys.argv[1], sheet_name="Trades")
df.columns = [c.strip() for c in df.columns]
c = df[df.Status == "Closed"].copy()
for k in ("Entry price", "SL", "TP", "Close price"): c[k] = pd.to_numeric(c[k], errors="coerce")
sgn = np.where(c.Side == "Buy", 1, -1)
c["risk_px"] = (c["Entry price"] - c.SL) * sgn
c["R"] = (c["Close price"] - c["Entry price"]) * sgn / c.risk_px          # realised R from prices
c["planR"] = (c.TP - c["Entry price"]) * sgn / c.risk_px                  # planned R:R
c["net"] = c["Net P/L $"]; c["win"] = c.net > 0
c["hold_h"] = (pd.to_datetime(c["Close date/time PT"]) - pd.to_datetime(c["Open date/time PT"])).dt.total_seconds() / 3600
pd.set_option("display.width", 200)
def blk(name, g):
    w = g[g.R > 0].R; l = g[g.R <= 0].R; n = g.R.notna().sum()
    print(f"{name:28s} n={len(g):2d} win%={g.win.mean()*100:5.1f} net$={g.net.sum():8.2f} avgR={g.R.mean():+.2f} avgWinR={w.mean() if len(w) else float('nan'):+.2f} avgLossR={l.mean() if len(l) else float('nan'):+.2f} planR(med)={g.planR.median():.2f} hold_h(med)={g.hold_h.median():.1f}")
print("== OVERALL (closed)"); blk("all", c); blk("all excl. AUDJPY no-stop", c[c.SL.notna()])
w = c[c.R > 0].R.mean(); l = -c[c.R <= 0].R.mean(); p = (c.R > 0).mean()
print(f"breakeven win rate needed at avgWin {w:.2f}R / avgLoss {l:.2f}R = {l/(w+l)*100:.1f}%  (actual {p*100:.1f}%)")
print(f"if every trade had been left to SL or its planned TP, breakeven win rate at median plan {c.planR.median():.2f}R = {1/(1+c.planR.median())*100:.1f}%")
print("\n== BY EXIT TYPE"); [blk(k, g) for k, g in c.groupby("Exit type")]
print("\n== BY ACCOUNT"); [blk(str(k), g) for k, g in c.groupby("Account")]
print("\n== BY SESSION"); [blk(k, g) for k, g in c.groupby("Session")]
print("\n== BY SIDE"); [blk(k, g) for k, g in c.groupby("Side")]
t = c["Entry reason"].str.lower()
tag = np.select([t.str.contains("reason not recorded"), t.str.contains("line lane"), t.str.contains("v55"), t.str.contains("v12 15m"), t.str.contains("off-rule|override|not a full qualifier|log-only|ever ordered|ever's own|enter on master|add to|add-on"),
                 t.str.contains("v2\\.|idx_quiet|v23")], ["unrecorded", "line lane", "v55 discretionary scan", "v12 15m sell", "override/off-rule/add-on", "scanner-qualified"], "other")
c["tag"] = tag
print("\n== BY ENTRY SOURCE"); [blk(k, g) for k, g in c.groupby("tag")]
c["late"] = t.str.contains("late|slipped|chase")
print("\n== LATE/CHASED FILL"); [blk("late" if k else "on plan", g) for k, g in c.groupby("late")]
m = c[c["Exit type"] == "Manual close"]
print(f"\nmanual closes: {len(m)}; winners closed at avg {m[m.R>0].R.mean():.2f}R vs planned {m[m.R>0].planR.mean():.2f}R; losers closed at avg {m[m.R<=0].R.mean():.2f}R")
print(f"captured fraction of planned R on ALL winners: {(c[c.R>0].R / c[c.R>0].planR).median()*100:.0f}% (median)")
print(f"risk$ at stop: median {c['Risk $ at stop (est.)'].median():.0f}, max {c['Risk $ at stop (est.)'].max():.0f}; trades over $60 risk: {(c['Risk $ at stop (est.)']>60).sum()}")
print(f"largest single loss {c.net.min():.2f} = {c.net.min()/c.net.sum()*100:.0f}% of total net {c.net.sum():.2f}; net excluding it {c.net.sum()-c.net.min():.2f}")
print(f"commission total {c['Commission $'].sum():.2f} = {abs(c['Commission $'].sum())/c['Risk $ at stop (est.)'].sum()*100:.1f}% of total risk taken")
print("\n", c[["Account","Symbol","Side","Session","Exit type","tag","R","planR","net","hold_h"]].round(2).to_string())
