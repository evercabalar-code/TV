#!/usr/bin/env python3
"""pb90v_dayflat.py - reviewer's extra cuts for QUALIFIED trades, net at 2x spread, by year and asset class.
Trade sets:
  PORT       data/pb90_trades.parquet exactly as the port wrote it (includes the scanner-only 8H books).
  CORRECTED  the port's code re-run on prices rounded to clean decimals (removes Yahoo float32 noise that decides the XAU 2H
             'no-entry-past' test), and WITHOUT the 8H books (they are not in the Pine code).
Exit variants (own exit loop, stop checked before target, gap through the stop fills at the open, costs = 2 x spread / stop distance):
  a. AS-IS       run to stop or target (end of data -> last close)
  b1. DAY-FLAT   as a, but a trade still open is closed at the close of the 1H bar 13:00-14:00 America/Los_Angeles (= 17:00 New York)
                 - the first such close at or after the end of the trade's first bar. If that bar is missing (holiday / half day) the
                 last bar before it is used. (Alt reading also printed: close of the bar ENDING 13:00 PT.)
  b2. DAY-FLAT + NO ENTRY AFTER 10:00 PT   as b1, and trades entered later than 10:00 and before 14:00 Los Angeles time are dropped.
                 An entry at exactly 14:00 PT (17:00 NY: the 2H/4H books' first fill of the forex day, and 1H signals on the bar that
                 closes at 17:00 NY) is after the daily force-close and is treated as the next session's trade.
"""
import os, sys
import numpy as np, pandas as pd
import pb90_port as PP, pb90_replay as PR
from pb90v_indep import bars

LA = "America/Los_Angeles"
METAL = ["XAUUSD", "XAGUSD"]; INDEX = ["NAS100", "US30"]
DEC = dict(GC_F=1, SI_F=3, NQ_F=2, YM_F=0)
OUT = []
def pr(*a):
    s = " ".join(str(x) for x in a); OUT.append(s); print(s); sys.stdout.flush()
def cls(s): return "metals" if s in METAL else "indices" if s in INDEX else "FX"
def dec(src): return DEC.get(src, 3 if src.endswith("JPY") else 5)


def ct(x, wk):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return float("nan")
    m = x.mean(); g = pd.Series(x - m).groupby(np.asarray(wk)).sum().values; G = len(g)
    if G < 2: return float("nan")
    se = np.sqrt((g ** 2).sum() * G / (G - 1)) / n
    return m / se if se > 0 else float("nan")

def stat(d, col):
    if len(d) == 0: return f"{0:>6}{'':>31}"
    x = d[col].values; wk = (d.t.values - 4 * 86400) // (7 * 86400)          # Monday-based UTC weeks of the entry
    return f"{len(d):>6}{100 * (x > 0).mean():>7.1f}{x.mean():>8.3f}{x.sum():>9.1f}{ct(x, wk):>7.2f}"
SH = f"{'n':>6}{'win%':>7}{'avgR':>8}{'totR':>9}{'t_wk':>7}"


def flat_times(t_close):
    """for each bar close time (UTC s) -> the first 14:00 Los Angeles instant at or after it (UTC s)."""
    ts = pd.to_datetime(pd.Series(t_close), unit="s", utc=True).dt.tz_convert(LA)
    d0 = ts.dt.normalize() + pd.Timedelta(hours=14)
    f = d0.where(d0 >= ts, d0 + pd.Timedelta(days=1))
    # (DST: normalize() + 14h is wall-clock safe except on the two switch Sundays, when no qualifying market bar closes at 14:00 anyway)
    f = f.dt.tz_convert("UTC")
    return ((f - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).values.astype(np.int64)


def run(Q, rounded, flat_shift=0):
    """returns Q with columns A_R2 (as-is), A_exit_t, F_R2 (day-flat), F_code (0 stop, 1 target, 2 end, 3 forced flat), F_exit_t."""
    Q = Q.copy(); res = {k: np.full(len(Q), np.nan) for k in ("A_R2", "A_exit_t", "F_R2", "F_code", "F_exit_t", "A_code")}
    for s, g in Q.groupby("sym"):
        src = PP.SRC.get(s, s); d = bars(s)
        if rounded:
            for k in "ohlc": d[k] = d[k].round(dec(src))
        t = d.t.values.astype(np.int64); o, h, l, c = (d[k].values for k in "ohlc"); N = len(c)
        tc = t + 3600; FT = flat_times(tc) - flat_shift          # flat instant for a trade whose first bar is j
        if flat_shift:                                           # alt reading: flat at 13:00 PT; first such instant at/after the bar close
            FT = np.where(FT >= tc, FT, FT + 86400)
        pos = {int(x): k for k, x in enumerate(t)}
        for ix, r in zip(g.index, g.itertuples()):
            start = pos[int(r.t) - 3600] + 1 if r.book == "1h" else pos[int(r.t)]
            if start >= N: continue
            F = FT[start]; loc = Q.index.get_loc(ix); a_done = False; f_done = False
            for j in range(start, N):
                if r.side > 0: gap = o[j] <= r.stp; hs = l[j] <= r.stp; ht = h[j] >= r.tgt
                else: gap = o[j] >= r.stp; hs = h[j] >= r.stp; ht = l[j] <= r.tgt
                px = None
                if gap: px, cd = o[j], 0
                elif hs: px, cd = r.stp, 0
                elif ht: px, cd = r.tgt, 1
                if px is not None:
                    R = (r.side * (px - r.ent) - 2 * r.spread) / r.risk
                    res["A_R2"][loc] = R; res["A_exit_t"][loc] = tc[j]; res["A_code"][loc] = cd; a_done = True
                    if not f_done: res["F_R2"][loc] = R; res["F_code"][loc] = cd; res["F_exit_t"][loc] = tc[j]; f_done = True
                    break
                if not f_done and (tc[j] >= F or j + 1 >= N or tc[j + 1] > F):
                    res["F_R2"][loc] = (r.side * (c[j] - r.ent) - 2 * r.spread) / r.risk; res["F_code"][loc] = 3; res["F_exit_t"][loc] = tc[j]; f_done = True
            if not a_done:
                res["A_R2"][loc] = (r.side * (c[-1] - r.ent) - 2 * r.spread) / r.risk; res["A_exit_t"][loc] = tc[-1]; res["A_code"][loc] = 2
    for k, v in res.items(): Q[k] = v
    la = pd.to_datetime(Q.t, unit="s", utc=True).dt.tz_convert(LA)
    Q["la_min"] = (la.dt.hour * 60 + la.dt.minute).values
    Q["late"] = (Q.la_min > 600) & (Q.la_min < 840)
    Q["cls"] = Q.sym.map(cls); Q["year"] = pd.to_datetime(Q.t, unit="s", utc=True).dt.year
    Q["hold_h"] = (Q.A_exit_t - Q.t) / 3600.0
    return Q


def tables(Q, title):
    pr(""); pr(title); pr("-" * len(title))
    groups = [("ALL", Q)] + [(str(y), Q[Q.year == y]) for y in (2024, 2025, 2026)] + [(c_, Q[Q.cls == c_]) for c_ in ("FX", "metals", "indices")]
    pr(f"{'':<10}|{'a. AS-IS':^37}|{'b1. DAY-FLAT':^37}|{'b2. DAY-FLAT, no entry after 10:00 PT':^37}")
    pr(f"{'':<10}|{SH}|{SH}|{SH}")
    for nm, d in groups:
        pr(f"{nm:<10}|{stat(d, 'A_R2')}|{stat(d, 'F_R2')}|{stat(d[~d.late], 'F_R2')}")
    pr("year x class, total R at 2x (n):  a / b1 / b2")
    for y in (2024, 2025, 2026):
        row = f"  {y}  "
        for c_ in ("FX", "metals", "indices"):
            d = Q[(Q.year == y) & (Q.cls == c_)]; e = d[~d.late]
            row += f"{c_}: {d.A_R2.sum():+.1f} ({len(d)}) / {d.F_R2.sum():+.1f} / {e.F_R2.sum():+.1f} ({len(e)})   "
        pr(row)
    pr("c. holding time of AS-IS trades (hours from entry to exit, calendar time incl. weekends) and share cut by the day-flat rule")
    pr(f"{'':<10}{'n':>6}{'median h':>10}{'90th pct h':>12}{'cut by day-flat %':>19}{'  of the cut trades: as-is avg R -> day-flat avg R':<50}")
    for nm, d in groups:
        cut = d[d.F_code == 3]
        pr(f"{nm:<10}{len(d):>6}{d.hold_h.median():>10.1f}{d.hold_h.quantile(.9):>12.1f}{100 * len(cut) / max(1, len(d)):>19.1f}      {cut.A_R2.mean():+.3f} -> {cut.F_R2.mean():+.3f}")
    pr(f"entries exactly at 14:00 PT (17:00 NY; treated as next session): {int((Q.la_min == 840).sum())}; entries dropped by the 10:00 PT rule: {int(Q.late.sum())}")
    w = Q[Q.A_code == 1]; lo = Q[Q.A_code == 0]
    pr(f"as-is winners (target hit): median hold {w.hold_h.median():.1f} h; as-is stops: median hold {lo.hold_h.median():.1f} h  -> the day-flat rule cuts {100 * (w.F_code == 3).mean():.0f}% of winners and {100 * (lo.F_code == 3).mean():.0f}% of losers")


def corrected_trades():
    orig = PP.load_tv
    def load_round(src, tf):
        d = orig(src, tf).copy()
        for k in "ohlc": d[k] = d[k].round(dec(src))
        return d
    PP.load_tv = load_round
    try: df = PR.replay()
    finally: PP.load_tv = orig
    return df


def main():
    P = pd.read_parquet("data/pb90_trades.parquet"); QP = P[P.sim_ok & P.qual]
    C = corrected_trades(); C.to_parquet("data/pb90v_trades_corrected.parquet")
    QC = C[C.sim_ok & C.qual & ~C.book.isin(["8H"])]
    pr("PB90 - REVIEWER'S HEADLINE BEFORE / AFTER AND DAY-FLAT CUTS (qualified trades)")
    pr("=" * 118)
    pr(f"{'':<58}{'n':>6}{'TP%':>7}{'R@1x':>9}{'R@2x':>9}{'avg2x':>8}{'R@3x':>9}{'t_wk 2x':>9}")
    def hl(nm, d):
        wk = (d.t.values - 4 * 86400) // (7 * 86400)
        pr(f"{nm:<58}{len(d):>6}{100 * (d.res == 1).mean():>7.1f}{d.R1.sum():>9.1f}{d.R2.sum():>9.1f}{d.R2.mean():>8.3f}{d.R3.sum():>9.1f}{ct(d.R2.values, wk):>9.2f}")
    hl("port as published (with scanner-only 8H books)", QP)
    hl("  step 1: 8H books removed (not in the Pine)", QP[QP.book != "8H"])
    Cq = C[C.sim_ok & C.qual]
    hl("  step 2: clean-decimal prices, 8H kept", Cq)
    hl("CORRECTED = both (Pine books only, clean prices)", QC)
    for y in (2024, 2025, 2026): hl(f"  corrected {y}", QC[QC.year == y])
    hl("  corrected 2025-26", QC[QC.year >= 2025])
    for c_ in ("FX", "metals", "indices"): hl(f"  corrected {c_}", QC[QC.sym.map(cls) == c_])
    for b in ("1h", "2H", "4H"): hl(f"  corrected book {b}", QC[QC.book == b])
    hl("  corrected, one open trade per symbol+book", PR.one_at_a_time(QC))

    RC = run(QC, True)
    chk = np.abs(RC.A_R2 - RC.R2) > 1e-9
    pr(f"\ncheck: my as-is exits vs the port engine on the corrected set: {int(chk.sum())} of {len(RC)} trades differ (total {RC.A_R2.sum():+.2f} vs {RC.R2.sum():+.2f})")
    tables(RC, "CORRECTED SET (Pine books only, clean prices) - net at 2x spread")
    RC.to_parquet("data/pb90v_dayflat_corrected.parquet")
    RC13 = run(QC, True, flat_shift=3600)
    pr(f"\nalt reading of the flat time (close of the bar ENDING 13:00 PT, 45 min before the force-close): day-flat {stat(RC13, 'F_R2')} | + no entry after 10:00 {stat(RC13[(RC13.la_min <= 600) | (RC13.la_min >= 780)], 'F_R2')}")
    RP = run(QP, False)
    tables(RP, "PORT SET AS PUBLISHED (includes 8H books, raw Yahoo prices) - net at 2x spread")
    open("data/pb90v_dayflat_out.txt", "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
