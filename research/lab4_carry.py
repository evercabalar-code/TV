#!/usr/bin/env python3
"""lab4_carry.py - CARRY (interest-rate differential) on all 28 FX pairs. Rates: BIS central-bank policy rates (rates/policy_rates.csv), lagged 1 day.
Each position is sized to the same volatility. 'price' = price move only; 'total' = price + interest earned at the full policy-rate differential
(a retail/prop swap pays less than this). Costs charged on every position change. Fixed rules, nothing tuned. -> report5.txt"""
import numpy as np, pandas as pd
from dl_yahoo import FX
from lab import cost_px, load
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
R = pd.read_csv("rates/policy_rates.csv", index_col=0, parse_dates=True)
D = {}
for s in FX:
    d = load(s, "1d"); D[s] = pd.Series(d.c.values, index=pd.to_datetime(d.t, unit="s").dt.normalize()).groupby(level=0).last()
C = pd.DataFrame(D).dropna(how="all").ffill(limit=3); C = C[C.index >= "2004-01-01"]
ret = C.pct_change(); vol = ret.rolling(60).std().shift(1)
rt = R.reindex(C.index, method="ffill").shift(1)
diff = pd.DataFrame({s: rt[s[:3]] - rt[s[3:]] for s in FX})                     # % per year, base minus quote
costf = pd.Series({s: cost_px(s) for s in FX}) / C                               # round-trip cost as a fraction of price
PER = [("TRAIN 2004-15", C.index < "2016"), ("VALID 2016-20", (C.index >= "2016") & (C.index < "2021")), ("TEST 2021-26", C.index >= "2021")]
def run(name, pos):
    """pos: target position per pair in {-1,0,+1} decided at the close (uses data up to that close); earns the NEXT day's return."""
    w = pos.shift(1) / vol / 100                                                 # 1% daily-vol units per pair
    price = (w * ret).sum(axis=1); intr = (w * diff / 100 / 252).sum(axis=1); cost = (w.diff().abs() * costf / 2).sum(axis=1)
    n = (pos.shift(1) != 0).sum(axis=1).replace(0, np.nan); price, intr, cost = price / n, intr / n, cost / n
    s = f"{name:<52}"; keep = True
    for nm, m in PER:
        p = (price - cost)[m].dropna(); t = (price + intr - cost)[m].dropna(); sh = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan
        s += f" | {sh(p):+5.2f} {sh(t):+5.2f} {(pos[m] != 0).sum(axis=1).mean():4.1f}"
        if nm != PER[2][0] and not sh(p) > 0: keep = False
    P(("KEEP " if keep else "     ") + s)
P("CARRY on all 28 pairs, daily, net of costs. Per period: Sharpe on PRICE ONLY, Sharpe on price + full interest, avg pairs held")
P(f"{'':5}{'rule':<52} | {'TRAIN  price total  n':>16} | {'VALID':>16} | {'TEST':>16}")
sg = np.sign(diff)
run("every pair, toward the higher-yielding currency", sg.where(diff.abs() > 0.25, 0))
run("only pairs with a differential above 1%", sg.where(diff.abs() > 1.0, 0))
run("only pairs with a differential above 2%", sg.where(diff.abs() > 2.0, 0))
mom = np.sign(C / C.shift(60) - 1); run("differential > 1% AND 60-day trend agrees", sg.where((diff.abs() > 1.0) & (mom == sg), 0))
run("differential > 1% AND 60-day trend DISAGREES", sg.where((diff.abs() > 1.0) & (mom == -sg), 0))
r5 = np.sign(C / C.shift(5) - 1); run("differential > 1% AND last 5 days went against carry (dip)", sg.where((diff.abs() > 1.0) & (r5 == -sg), 0))
ch = diff - diff.shift(60); run("toward the currency whose rate advantage GREW in 60 days", np.sign(ch).where(ch.abs() > 0.2, 0))
run("60-day trend only (no carry) - control", mom.where(diff.notna(), 0))
# cross-sectional: 2 highest-yield vs 2 lowest-yield currencies (classic carry basket), using only the pairs between them
rk = rt.rank(axis=1); hi = rk >= 7; lo = rk <= 2
xs = pd.DataFrame({s: np.where(hi[s[:3]] & lo[s[3:]], 1, np.where(lo[s[:3]] & hi[s[3:]], -1, 0)) for s in FX}, index=C.index)
run("basket: 2 highest-yield vs 2 lowest-yield currencies", xs)

P("\nINTRADAY carry direction (what an account that is flat by 1:45 PM PT can capture): 1h data, 2024-26, in units of the average daily range")
from lab3 import T, report, tr, hdr
P(hdr)
for a, b in ((3, 16), (8, 16), (18, 3)):
    def f(s):
        pv, day, atr = T[s]; dd = diff[s].reindex(pd.to_datetime(atr.index), method="ffill").values
        side = pd.Series(np.where(np.abs(dd) > 1.0, np.sign(dd), 0), index=atr.index)
        return tr(s, side, pv["o"][a], pv["o"][b] if b > a else pv["o"][b].shift(-1))
    report(f"differential > 1%: hold {a:02d}:00 -> {b:02d}:00 NY toward the high yielder", pd.DataFrame({s: f(s) for s in FX}))
open("report5.txt", "w").write("\n".join(out))
