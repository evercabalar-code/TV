#!/usr/bin/env python3
"""pbbox_report.py - builds report_pbbox.txt from data/pbbox_trades.parquet, data/pbbox_funnel.json, data/pbbox_extra.parquet."""
import json, numpy as np, pandas as pd

EX = ["T1", "T2", "T3", "X20"]
PN = {"W": ["<2016", "2016-20", "2021-26", "ALL"], "D": ["<2016", "2016-20", "2021-26", "ALL"],
      "4H": ["<2025-07", "25-07..26-02", "2026-03+", "ALL"], "1H": ["<2025-07", "25-07..26-02", "2026-03+", "ALL"]}

def tstat(x, wk):
    n = len(x)
    if n < 3: return float("nan")
    m = x.mean(); g = pd.Series(x - m).groupby(wk).sum().values; se = np.sqrt((g ** 2).sum()) / n
    return m / se if se > 0 else float("nan")

def cell(g, ex):
    x = g[ex].values; wk = g.t.values // 604800; f = g["F_" + ex].values; r = g["R_" + ex].values
    return dict(n=len(x), win=100 * (x > 0).mean(), avg=x.mean(), t=tstat(x, wk), med=np.median(x), favg=f.mean(), ravg=r.mean(),
                tdf=tstat(x - f, wk), tdr=tstat(x - r, wk))

HDR = "%-3s %-3s %-2s %-3s %-3s %-12s | %5s %5s %8s %6s %7s | %8s %8s | %7s %7s" % ("TF", "cls", "en", "stp", "exit", "period", "n", "win%", "avgR", "t", "medR",
                                                                                    "FLIPavg", "RANDavg", "t(-FLP)", "t(-RND)")
def table(d, out, tfs):
    verdict = []
    for TF in tfs:
        for cls in ("FX", "FUT"):
            out.append(""); out.append(HDR)
            for ent in sorted(d.ent.unique(), reverse=True):
                for stp in ("S0", "S20"):
                    g0 = d[(d.TF == TF) & (d.cls == cls) & (d.ent == ent) & (d.stop == stp)]
                    for ex in EX:
                        cs = []
                        for p in range(4):
                            g = g0 if p == 3 else g0[g0.per == p]
                            if len(g) == 0:
                                out.append("%-3s %-3s %-2s %-3s %-3s %-12s | %5d" % (TF, cls, ent, stp, ex, PN[TF][p], 0)); cs.append(None); continue
                            k = cell(g, ex); cs.append(k)
                            out.append("%-3s %-3s %-2s %-3s %-3s %-12s | %5d %5.1f %+8.3f %+6.2f %+7.2f | %+8.3f %+8.3f | %+7.2f %+7.2f"
                                       % (TF, cls, ent, stp, ex, PN[TF][p], k["n"], k["win"], k["avg"], k["t"], k["med"], k["favg"], k["ravg"], k["tdf"], k["tdr"]))
                        verdict.append((TF, cls, ent, stp, ex, cs))
    return verdict

def verdict_text(verdict, out, label):
    tot = len(verdict); full = [v for v in verdict if all(c is not None for c in v[5][:3])]
    beat = [v for v in full if all(c["avg"] > c["favg"] and c["avg"] > c["ravg"] for c in v[5][:3])]
    pos = [v for v in beat if all(c["avg"] > 0 for c in v[5][:3])]
    out.append(""); out.append("VERDICT %s: %d variant cells (TF x class x entry x stop x exit); %d have trades in all 3 periods." % (label, tot, len(full)))
    out.append("  beats BOTH controls (avgR > FLIP and > RAND) in all 3 periods: %d cells" % len(beat))
    for v in beat:
        out.append("     %-3s %-3s %-2s %-3s %-3s  " % v[:5] + "  ".join("[n=%d real %+.3f flip %+.3f rand %+.3f t %+.2f]" % (c["n"], c["avg"], c["favg"], c["ravg"], c["t"]) for c in v[5][:3]))
    out.append("  ...and is also net positive (avgR > 0) in all 3 periods: %d cells" % len(pos))
    for v in pos:
        out.append("     %-3s %-3s %-2s %-3s %-3s  min n per period %d, t per period %s, all-period avgR %+.3f t %+.2f"
                   % (v[:5] + (min(c["n"] for c in v[5][:3]), "/".join("%+.2f" % c["t"] for c in v[5][:3]), v[5][3]["avg"], v[5][3]["t"])))
    sig = [v for v in pos if all(c["t"] > 2 for c in v[5][:3])]
    out.append("  ...and has t > 2 in each of the 3 periods: %d cells" % len(sig))
    return beat, pos

if __name__ == "__main__":
    d = pd.read_parquet("data/pbbox_trades.parquet"); x = pd.read_parquet("data/pbbox_extra.parquet"); fun = json.load(open("data/pbbox_funnel.json"))
    out = []
    out.append("report_pbbox.txt - Points Boxes v55 box -> BOS -> first-return entry, ported to Python (pbbox_port.py) and replayed (pbbox_replay.py)")
    out.append("=" * 150)
    out.append(open("pbbox_replay.py").read().split('"""')[1])
    out.append("""
READ THIS FIRST
 * Data = Yahoo Finance.  FX daily closes from 2010 on are broken at the source (close = the bar's open); repaired as c[i] = o[i+1] (see
   fx_daily_fix in pbbox_port.py).  Futures are unadjusted front-month series (roll gaps are in the bars; PL, PA, CC, SI and pre-2008 metals /
   meats have many flat h=l settlement-only bars).  FX daily candles roll at London midnight and 4H candles sit on the 00/04/08 UTC grid, not
   TradingView's 17:00 New York grid, so individual boxes will not match a TradingView chart one for one.
 * A box is the wick of ONE swing candle (the first point), so the far-side stop (S0) is small.  On 1H about 20% of S0 trades have a cost
   above 0.5R and a few have a stop of almost nothing (fill at a gap open next to the far side), which blows up the plain average
   (one 6B_F 1H trade alone is -5034R).  The S0 averages on 1H/4H are reported as they came out; use medR and the S20 rows to see through it.
 * FLIP on L (limit) entries is biased DOWN by the conservative entry-candle rule (its stop sits on the side price just came from and is
   counted as hit whenever the entry candle's range covers it).  It is a fair control only on C (close) entries.  RAND is fair on both.
 * t = mean / standard error with trades clustered by calendar week of entry (all instruments pooled).  t(-FLP), t(-RND) = same t for the
   per-trade difference real minus control.  win% = share of trades with net R > 0.  medR = median net R.
 * 128 box-entry cells are shown.  With that many, a few will beat both controls in all three periods by luck alone.
""")
    # ---------------- funnel
    F = pd.DataFrame(fun).T.fillna(0); F["TF"] = [k.split("|")[1] for k in F.index]; F["cls"] = ["FUT" if k.split("|")[0].endswith("_F") else "FX" for k in F.index]
    cols = ["bars", "points", "zones", "boxes", "bos", "bos_nodev", "setups", "away", "ent1", "ent2", "silent_entries", "alerts", "alerts_e1", "alerts_e2", "stale_alerts", "skip_gap_past_box", "skip_close_past_stop"]
    S = F.groupby(["TF", "cls"])[cols].sum().astype(int).reindex([(a, b) for a in ("W", "D", "4H", "1H") for b in ("FX", "FUT")])
    out.append("FUNNEL (summed over instruments; counts of events, engine defaults swingN=2 needPts=2 maxCross=2 maxAge=300 structOn needDev)")
    out.append("  bars=box-timeframe candles | points=swing highs+lows | zones=points that opened a new area | boxes=areas that got a 2nd point (qualified)")
    out.append("  bos=boxes closed through with structure (state 0 -> 1/2/4) | bos_nodev=BOS without the other side taken first (needDev fails -> no setup)")
    out.append("  setups=BOS with needDev | away=setups that got the full candle not touching the box | ent1/ent2=engine entries on any setup zone")
    out.append("  silent_entries=entries on a setup zone that is not the newest-BOS one (pack() reports only that one -> no alert)")
    out.append("  alerts=alertcondition fires (alerts_e1 + alerts_e2 + stale) | stale_alerts=fires because the shown setup switched back to an older zone")
    out.append("  with an old entry time (no new touch; not traded here) | skip_*=alerts not traded under the L / C entry rule")
    out.append(S.to_string())
    r = S.copy()
    out.append(""); out.append("  as rates: boxes/points %s | setups/bos %s | alerts(real)/setups %s | real alerts per instrument-year (W,D) or per instrument-month (4H,1H):" % (
        (S.boxes / S.points).round(3).to_dict(), (S.setups / S.bos).round(3).to_dict(), ((S.alerts_e1 + S.alerts_e2) / S.setups).round(2).to_dict()))
    den = {"W": 52.0, "D": 252.0, "4H": 6 * 21.0, "1H": 24 * 21.0}
    out.append("  %s" % {k: round((S.alerts_e1[k] + S.alerts_e2[k]) / (S.bars[k] / den[k[0]]), 2) for k in S.index})
    c0 = d[(d.ent == "L") & (d.stop == "S0")]
    out.append(""); out.append("S0 stop size, L entries: median cost in R / share of trades with cost > 0.5R / > 1R, by TF and class")
    out.append(c0.groupby(["TF", "cls"]).cost_R.agg(n="size", median_cost_R="median", over_half_R=lambda s: (s > 0.5).mean(), over_1R=lambda s: (s > 1).mean()).round(3).to_string())
    # ---------------- main tables
    out.append(""); out.append("=" * 150); out.append("BOX ENTRIES (entry 1 and entry 2 together), all 16 variants x 3 periods + ALL")
    v = table(d, out, ["W", "D", "4H", "1H"]); beat, pos = verdict_text(v, out, "box entries")
    out.append(""); out.append("=" * 150); out.append("BOX ENTRIES split by entry number, all periods together")
    out.append("%-3s %-3s %-2s %-3s %-3s %-7s | %5s %5s %8s %6s %7s | %8s %8s" % ("TF", "cls", "en", "stp", "exit", "entry#", "n", "win%", "avgR", "t", "medR", "FLIPavg", "RANDavg"))
    for TF in ("W", "D", "4H", "1H"):
        for cls in ("FX", "FUT"):
            for ent in ("L", "C"):
                for stp in ("S0", "S20"):
                    for ex in EX:
                        for en in (1, 2):
                            g = d[(d.TF == TF) & (d.cls == cls) & (d.ent == ent) & (d.stop == stp) & (d.entno == en)]
                            if len(g) == 0: continue
                            k = cell(g, ex)
                            out.append("%-3s %-3s %-2s %-3s %-3s %-7s | %5d %5.1f %+8.3f %+6.2f %+7.2f | %+8.3f %+8.3f" % (TF, cls, ent, stp, ex, "entry %d" % en, k["n"], k["win"], k["avg"], k["t"], k["med"], k["favg"], k["ravg"]))
    out.append(""); out.append("=" * 150)
    out.append("DIAGNOSTIC (not a variant, not used in the verdict): L entries kept only when the first-touch candle traded at least 1 spread THROUGH the edge.")
    out.append("A resting limit is only sure to fill when price trades through it; a bare touch is the classic limit-backtest bias (the touch-and-turn")
    out.append("winners fill on paper and often not live).  'all' = every L trade, 'thru' = traded through by >= 1 spread.  avgR net, by period (p1 p2 p3 ALL).")
    out.append("%-3s %-3s %-3s %-3s | %6s %7s %7s %7s %7s | %6s %7s %7s %7s %7s | %8s" % ("TF", "cls", "stp", "exit", "n all", "p1", "p2", "p3", "ALL", "n thru", "p1", "p2", "p3", "ALL", "RAND ALL"))
    for TF in ("W", "D", "4H", "1H"):
        for cls in ("FX", "FUT"):
            for stp in ("S0", "S20"):
                g = d[(d.TF == TF) & (d.cls == cls) & (d.ent == "L") & (d.stop == stp)]; g2 = g[g.pen >= 1]
                for ex in EX:
                    f = lambda q: tuple([q[q.per == p][ex].mean() for p in range(3)] + [q[ex].mean()])
                    out.append("%-3s %-3s %-3s %-3s | %6d %+7.3f %+7.3f %+7.3f %+7.3f | %6d %+7.3f %+7.3f %+7.3f %+7.3f | %+8.3f" % ((TF, cls, stp, ex, len(g)) + f(g) + (len(g2),) + f(g2) + (g["R_" + ex].mean(),)))
    import subprocess
    out.append(""); out.append("=" * 150); out.append("HAND CHECK: last 2 EURUSD Daily alerts with their candles (pbbox_port.py EURUSD D 2); each step was verified by hand against the Pine rules")
    out.append(subprocess.run(["python3", "pbbox_port.py", "EURUSD", "D", "2"], capture_output=True, text=True).stdout)
    for name in ("SWEEP", "P123"):
        out.append(""); out.append("=" * 150)
        if name == "SWEEP": out.append(open("pbbox_extra.py").read().split('"""')[1])
        out.append("%s  (entry at the close of the signal candle = C; replayed on the signal's own candles)" % name)
        vv = table(x[x.set == name], out, ["D", "4H", "1H"]); verdict_text(vv, out, name)
    open("report_pbbox.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out[:0])); print(len(out), "lines")
