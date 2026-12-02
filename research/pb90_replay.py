#!/usr/bin/env python3
"""pb90_replay.py - bar-by-bar replay of every signal from pb90_port.py on the Yahoo 1H history, plus controls. Writes report_pb90.txt.
Fill rules: 1H path enters at the confirm bar's close and is checked from the next bar; HTF books enter at the open of the first 1H bar of the
new HTF bar and are checked from that bar. Inside a bar the stop is checked before the target; an open beyond the stop fills at the open;
a target is never filled better than its price. The Pine defines NO other exit (no trail, no time stop), so trades run to stop or target;
trades still open on the last bar are closed at the last close and counted. R = (signed move - k x spread) / |entry - stop|, k = 1, 2, 3."""
import sys, numpy as np, pandas as pd
from numba import njit
from pb90_port import signals, SYMS, SPREAD, Sym

@njit(cache=True)
def sim(o, h, l, c, start, side, ent, stp, tgt):
    N = len(c)
    for j in range(start, N):
        if side > 0:
            if o[j] <= stp: return j, o[j], 0
            if l[j] <= stp: return j, stp, 0
            if h[j] >= tgt: return j, tgt, 1
        else:
            if o[j] >= stp: return j, o[j], 0
            if h[j] >= stp: return j, stp, 0
            if l[j] <= tgt: return j, tgt, 1
    return N - 1, c[N - 1], 2

def replay(tf="1h", tie=0, vol_mode="block", syms=SYMS, keep=None):
    out = []
    for s in syms:
        try: S, rows = signals(s, tf, tie, vol_mode)
        except FileNotFoundError: continue
        if keep is not None: keep[s] = S
        sp = SPREAD[s]
        for r in rows:
            r["spread"] = sp; r["nbars"] = S.N; r["span_days"] = (S.t[-1] - S.t[0]) / 86400
            if not r["okside"] or r["fill"] >= S.N or np.isnan(r["tgt"]):
                r.update(sim_ok=False); out.append(r); continue
            j, px, res = sim(S.o, S.h, S.l, S.c, r["fill"], r["side"], r["ent"], r["stp"], r["tgt"])
            mv = r["side"] * (px - r["ent"])
            r.update(sim_ok=True, exit_i=j, exit_px=px, res=res, bars=j - r["fill"] + 1, exit_t=int(S.t[j] + S.dur), gross=mv / r["risk"],
                     R1=(mv - sp) / r["risk"], R2=(mv - 2 * sp) / r["risk"], R3=(mv - 3 * sp) / r["risk"])
            # mirrored trade (direction flipped, same distances) for the control
            j2, px2, res2 = sim(S.o, S.h, S.l, S.c, r["fill"], -r["side"], r["ent"], 2 * r["ent"] - r["stp"], 2 * r["ent"] - r["tgt"])
            r["F2"] = (-r["side"] * (px2 - r["ent"]) - 2 * sp) / r["risk"]
            # alt fill: next bar's open instead of the confirm bar's close (1H path only; same stop and target prices)
            if r["fill"] == r["i"] + 1:
                e2 = S.o[r["fill"]]; rk = r["side"] * (e2 - r["stp"])
                if rk > 0 and r["side"] * (r["tgt"] - e2) > 0:
                    j3, px3, _ = sim(S.o, S.h, S.l, S.c, r["fill"], r["side"], e2, r["stp"], r["tgt"]); r["N2"] = (r["side"] * (px3 - e2) - 2 * sp) / rk
            else: r["N2"] = r["R2"]
            out.append(r)
    df = pd.DataFrame(out)
    df["year"] = pd.to_datetime(df.t, unit="s", utc=True).dt.year
    return df

def one_at_a_time(df):
    """keep a signal only if no earlier kept trade of the same symbol+book is still open (the scanner's held-symbol idea; NOT in the Pine)."""
    keep = np.zeros(len(df), bool); last = {}
    for n, (idx, r) in enumerate(df.sort_values("t").iterrows()):
        k = (r.sym, r.book)
        if last.get(k, -1) <= r.t: keep[df.index.get_loc(idx)] = True; last[k] = r.exit_t
    return df[keep]

def line(d, label, days=None):
    n = len(d)
    if n == 0: return f"{label:<34}{0:>6}"
    s = f"{label:<34}{n:>6}{100 * (d.res == 1).mean():>7.1f}{100 * (d.R2 > 0).mean():>7.1f}"
    for k in ("R1", "R2", "R3"): s += f"{d[k].sum():>10.1f}{d[k].mean():>8.3f}"
    if days: s += f"{n / days:>8.2f}"
    return s
HDR = f"{'':<34}{'n':>6}{'TP%':>7}{'win%':>7}{'R@1x':>10}{'avg':>8}{'R@2x':>10}{'avg':>8}{'R@3x':>10}{'avg':>8}{'tr/day':>8}"

def tdays(t0, t1):
    return max(1, int(np.busday_count(pd.Timestamp(t0, unit="s").date(), pd.Timestamp(t1, unit="s").date())))

def random_control(df, S_by, reps=200, seed=7):
    """random entry bar on the same symbol, coin-flip side, same stop distance (price) and same target multiple; 2x cost. Returns avg R per rep."""
    rng = np.random.default_rng(seed); res = np.zeros(reps); tp = np.zeros(reps)
    grp = [(S_by[s], g.risk.values, g.room.values, SPREAD[s]) for s, g in df.groupby("sym")]
    for r in range(reps):
        tot = 0.0; n = 0; w = 0
        for S, risk, room, sp in grp:
            ii = rng.integers(50, S.N - 2, len(risk)); sd = rng.choice(np.array([-1, 1]), len(risk))
            for i, sgn, rk, rm in zip(ii, sd, risk, room):
                e = S.c[i]; j, px, rs = sim(S.o, S.h, S.l, S.c, i + 1, sgn, e, e - sgn * rk, e + sgn * rm * rk)
                tot += (sgn * (px - e) - 2 * sp) / rk; n += 1; w += rs == 1
        res[r] = tot / n; tp[r] = w / n
    return res, tp

def boot(x, reps=4000, seed=3):
    rng = np.random.default_rng(seed); x = np.asarray(x); m = rng.choice(x, (reps, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])

def block_boot_weeks(d, col="R2", reps=4000, seed=5):
    """trades of one week are not independent (overlapping, correlated pairs): resample whole weeks."""
    wk = (d.t // (7 * 86400)).values; g = d.groupby(wk)[col].agg(["sum", "count"]); rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(g), (reps, len(g))); m = g["sum"].values[ix].sum(1) / np.maximum(1, g["count"].values[ix].sum(1))
    return np.percentile(m, [2.5, 97.5])

def main():
    P = []; pr = lambda *a: P.append(" ".join(str(x) for x in a))
    S_by = {}
    df = replay(keep=S_by)
    df.to_parquet("data/pb90_trades.parquet")
    T = df[df.sim_ok].copy(); Q = T[T.qual]; B = T[~T.qual]
    t0 = min(S.t[0] for S in S_by.values()); t1 = max(S.t[-1] for S in S_by.values())
    fx0 = S_by["EURUSD"].t[0]; fu0 = S_by["XAUUSD"].t[0]
    pr("POINTS BOXES v90 live layer (live_scan v23.2 mirror) - independent replay on Yahoo 1H data")
    pr("=" * 118)
    pr(f"Data: Yahoo 1H. 28 FX pairs from {pd.Timestamp(fx0, unit='s').date()}, futures GC/SI/NQ/YM (for XAUUSD/XAGUSD/NAS100/US30) from {pd.Timestamp(fu0, unit='s').date()},")
    pr(f"      both to {pd.Timestamp(t1, unit='s').date()} (about 2.8 years FX, 2.4 years futures). Not Dukascopy. Yahoo FX prices are quantised to about 1 pip.")
    pr("Port: research/pb90_port.py (signals + rules), research/pb90_replay.py (this replay), research/pb90_check.py (hand checks).")
    pr("Spread: the script's own, backed out of its 'floor = N x spread' comments (EURUSD 1.0 pip, GBPUSD 1.3, USDJPY 1.2, XAUUSD 0.30, NAS100 3.45 pt ...);")
    pr("        US30 3.0 pt is an assumption (no constant in the script). Cost = k x spread per trade, k = 1, 2, 3. R = result / |entry - stop|.")
    pr("TP% = share of trades that reached the target. win% = share with R > 0 at 2x. Year = year of the entry. tr/day = trades per weekday.")
    pr(f"Signals labelled: {len(df)}; replayable: {len(T)}; not replayable: {len(df) - len(T)} (stop on the wrong side of the entry or signal on the last bar).")
    pr(f"Trades still open at the end of data (closed at last price): qualified {int((Q.res == 2).sum())}, blocked {int((B.res == 2).sum())}.")
    pr("")
    pr("1. HEADLINE - every signal the script labels, replayed (overlapping signals all taken, as the script labels them)")
    pr(HDR)
    for nm, d in (("QUALIFIED", Q), ("BLOCKED / log-only", B)):
        pr(line(d, nm + " all", tdays(t0, t1)))
        for y in (2024, 2025, 2026):
            dy = d[d.year == y]; a = max(t0, pd.Timestamp(f"{y}-01-01").timestamp()); b = min(t1, pd.Timestamp(f"{y + 1}-01-01").timestamp())
            pr(line(dy, f"  {nm.split()[0].lower()} {y}", tdays(a, b)))
        d56 = d[d.year >= 2025]; pr(line(d56, f"  {nm.split()[0].lower()} 2025-26", tdays(pd.Timestamp('2025-01-01').timestamp(), t1)))
    pr("")
    ci = boot(Q.R2.values); cw = block_boot_weeks(Q)
    pr(f"Qualified, 2x: mean {Q.R2.mean():+.3f}R, sd {Q.R2.std():.2f}R, t = {Q.R2.mean() / (Q.R2.std() / np.sqrt(len(Q))):+.2f}; 95% bootstrap interval of the mean:")
    pr(f"  trades resampled one by one [{ci[0]:+.3f}, {ci[1]:+.3f}]; whole weeks resampled (honest, trades overlap) [{cw[0]:+.3f}, {cw[1]:+.3f}]")
    pr(f"Qualified median bars held {Q.bars.median():.0f} (1H bars), 90th pct {Q.bars.quantile(.9):.0f}, max {Q.bars.max():.0f}. Median stop {((Q.risk / Q.spread).median()):.0f} x spread.")
    top = Q.sort_values("R2", ascending=False); pr(f"Qualified total at 2x {Q.R2.sum():+.1f}R; without the 10 best trades {top.R2.iloc[10:].sum():+.1f}R; without the 10 worst {top.R2.iloc[:-10].sum():+.1f}R.")
    pr("")
    pr("2. QUALIFIED BY BOOK")
    pr(HDR)
    for bk, d in Q.groupby("book"): pr(line(d, "book " + bk, tdays(t0, t1)))
    pr("")
    pr("3. PER SYMBOL (qualified | blocked), 2x spread")
    pr(f"{'symbol':<9}{'spread':>9} | {'n':>5}{'TP%':>7}{'R@1x':>9}{'R@2x':>9}{'avg2x':>8}{'R@3x':>9} | {'n':>5}{'TP%':>7}{'R@2x':>9}{'avg2x':>8}   top block reason")
    for s in SYMS:
        q = Q[Q.sym == s]; b = B[B.sym == s]
        if len(q) + len(b) == 0: continue
        a = f"{len(q):>5}{100 * (q.res == 1).mean():>7.1f}{q.R1.sum():>9.1f}{q.R2.sum():>9.1f}{q.R2.mean():>8.3f}{q.R3.sum():>9.1f}" if len(q) else f"{0:>5}{'':>42}"
        bb = f"{len(b):>5}{100 * (b.res == 1).mean():>7.1f}{b.R2.sum():>9.1f}{b.R2.mean():>8.3f}" if len(b) else f"{0:>5}"
        w = b.why.value_counts(); pr(f"{s:<9}{SPREAD[s]:>9.5g} | {a} | {bb}   {w.index[0] + ' ' + str(w.iloc[0]) if len(w) else ''}")
    pr("")
    pr("4. BLOCKED SIGNALS BY FIRST BLOCK REASON (replayed as if taken), 2x spread")
    pr(f"{'reason':<34}{'n':>6}{'TP%':>7}{'R@2x':>10}{'avg':>8}")
    for w, d in sorted(B.groupby("why"), key=lambda x: -len(x[1])): pr(f"{w:<34}{len(d):>6}{100 * (d.res == 1).mean():>7.1f}{d.R2.sum():>10.1f}{d.R2.mean():>8.3f}")
    bad = df[~df.sim_ok]; pr(f"(not replayable: {len(bad)}, of which labelled QUALIFIED: {int(bad.qual.sum())})")
    pr("")
    pr("5. CONTROLS (2x spread) - what the same stops and targets score with no directional information")
    rf = np.random.default_rng(11); x = Q.R2.values; f = Q.F2.values
    fl = np.array([np.where(rf.random(len(x)) < 0.5, x, f).mean() for _ in range(2000)])
    pr(f"  qualified as traded:                    n={len(Q)}  avg {x.mean():+.3f}R  total {x.sum():+.1f}R  TP% {100 * (Q.res == 1).mean():.1f}")
    pr(f"  same entries, every direction flipped:  n={len(Q)}  avg {f.mean():+.3f}R  total {f.sum():+.1f}R   (stop and target mirrored around the entry)")
    pr(f"  same entries, coin-flip direction x2000: avg {fl.mean():+.3f}R, sd of the average {fl.std():.3f}; the real book sits at the {100 * (fl < x.mean()).mean():.0f}th percentile")
    rc, rtp = random_control(Q, S_by)
    pr(f"  random entry bars, coin-flip side, same stop distance and target multiple, x200: avg {rc.mean():+.3f}R, sd {rc.std():.3f}, TP% {100 * rtp.mean():.1f};")
    pr(f"     the real book sits at the {100 * (rc < x.mean()).mean():.0f}th percentile of these 200 no-edge runs (range {rc.min():+.3f} .. {rc.max():+.3f})")
    xb = B.R2.values; fb = B.F2.values
    pr(f"  blocked as signalled: avg {xb.mean():+.3f}R; blocked flipped: avg {fb.mean():+.3f}R")
    allx = T.R2.values; allf = T.F2.values
    pr(f"  ALL P3 signals (no rules): n={len(T)} avg {allx.mean():+.3f}R; flipped avg {allf.mean():+.3f}R   -> the raw pattern, before any of the per-symbol rules")
    pr("")
    pr("6. COMPARISON WITH THE HEADER CLAIM (v78 gate, 2x spread, Dukascopy, 2025-26: n=2064, 32.1% winners, +438.61R, 4.136 trades/day)")
    q56 = Q[Q.year >= 2025]; d56 = tdays(pd.Timestamp("2025-01-01").timestamp(), t1); c56 = block_boot_weeks(q56)
    pr(f"{'':<28}{'trades':>8}{'tr/day':>8}{'TP%':>7}{'avg R @2x':>11}{'total R':>10}")
    pr(f"{'header v78, 2025-26':<28}{2064:>8}{4.136:>8.2f}{32.1:>7.1f}{438.61 / 2064:>+11.3f}{438.61:>+10.1f}")
    pr(f"{'this replay (v90), 2025-26':<28}{len(q56):>8}{len(q56) / d56:>8.2f}{100 * (q56.res == 1).mean():>7.1f}{q56.R2.mean():>+11.3f}{q56.R2.sum():>+10.1f}   95% interval of avg (weeks resampled) [{c56[0]:+.3f}, {c56[1]:+.3f}]")
    pr(f"{'this replay (v90), all':<28}{len(Q):>8}{len(Q) / tdays(t0, t1):>8.2f}{100 * (Q.res == 1).mean():>7.1f}{Q.R2.mean():>+11.3f}{Q.R2.sum():>+10.1f}   95% interval of avg (weeks resampled) [{cw[0]:+.3f}, {cw[1]:+.3f}]")
    pr("  Header at 1x/3x is not stated for v78. This replay 2025-26: " + ", ".join(f"{k[1]}x {q56[k].mean():+.3f}R" for k in ("R1", "R2", "R3")))
    pr("  Not like for like: v90 has cut many books since v78 (11 1H books + CHF buys are log-only now), the header book may include rules")
    pr("  that only the Python scanner has, and the header is Dukascopy spot while this is Yahoo (futures for gold / silver / indices).")
    pr("")
    pr("7. SENSITIVITY (qualified, 2x spread) - readings that were ambiguous, shown both ways")
    o1 = one_at_a_time(Q); pr(line(Q, "as labelled (overlaps kept)", tdays(t0, t1))); pr(line(o1, "one open trade per symbol+book", tdays(t0, t1)))
    n2 = Q.dropna(subset=["N2"]); pr(f"{'fill at next bar open (1H path)':<34}{len(n2):>6}{'':>14}{'':>18}{n2.N2.sum():>10.1f}{n2.N2.mean():>8.3f}   (same stop / target prices, R on the new risk)")
    for nm, kw in (("pivot ties strict both sides", dict(tie=1)), ("NAS 8H: low-vol REQUIRED", dict(vol_mode="require"))):
        d2 = replay(**kw); d2 = d2[d2.sim_ok & d2.qual]; pr(line(d2, nm, tdays(t0, t1)))
    nx = Q[~Q.sym.isin(["XAUUSD", "XAGUSD", "NAS100", "US30"])]; pr(line(nx, "FX only (no futures proxies)", tdays(t0, t1)))
    ix = Q[Q.sym.isin(["NAS100", "US30"])]; pr(line(ix, "indices only (NQ / YM futures)", tdays(t0, t1)))
    mx = Q[Q.sym.isin(["XAUUSD", "XAGUSD"])]; pr(line(mx, "metals only (GC / SI futures)", tdays(t0, t1)))
    pr(line(mx[mx.side > 0], "  metals buys", tdays(t0, t1))); pr(line(mx[mx.side < 0], "  metals sells", tdays(t0, t1)))
    xi = Q[~Q.sym.isin(["NAS100", "US30"])]; cx = block_boot_weeks(xi); pr(line(xi, "all except indices", tdays(t0, t1)))
    pr(f"    all except indices: 95% interval of the 2x average (weeks resampled) [{cx[0]:+.3f}, {cx[1]:+.3f}]; flipped-direction control {xi.F2.mean():+.3f}R")
    pr(f"    FX only: flipped {nx.F2.mean():+.3f}R | metals: flipped {mx.F2.mean():+.3f}R, blocked metal signals as signalled {B[B.sym.isin(['XAUUSD', 'XAGUSD'])].R2.mean():+.3f}R | indices: flipped {ix.F2.mean():+.3f}R")
    pr("    (these splits were looked at AFTER seeing the result; they describe where the R came from, they are not a test)")
    pr("")
    pr("7b. APPENDIX - the same code on 15m / 30m charts, last 60 trading days only (tiny sample, not part of the headline)")
    pr(HDR)
    for tf in ("30m", "15m"):
        try:
            dl = replay(tf); dl = dl[dl.sim_ok]
            pr(line(dl[dl.qual], f"{tf} qualified", 60)); pr(line(dl[~dl.qual], f"{tf} blocked", 60))
        except Exception as e: pr(f"{tf}: failed {e!r}")
    pr("")
    P.append(NOTES)
    open("report_pb90.txt", "w").write("\n".join(P) + "\n"); print("\n".join(P))

NOTES = """8. WHAT WAS PORTED, WHAT WAS ASSUMED, AND WHAT IS WRONG IN THE PINE ITSELF
Ported 1:1 from the Pine text (lines 1481-2086): the P3 swing detector (2 bars each side), the 1H path (entry = confirm bar close, stop = swing 3,
  targets, room minimums, no-entry-past line with the script's rounding, every BLOCK / log-only rule in order, MINSTOP bypass), the 2H and 4H books.
Assumptions (every one):
  a. Exit: the Pine draws entry / stop / target and nothing else. Trades run to stop or target with no time limit and no trail.
  b. Spread = the script's floors divided by the N in its own comments; US30 3.0 pt assumed; cost charged once per trade as k x spread.
  c. ta.pivothigh / pivotlow tie rule: right side strictly lower, left side lower-or-equal (TradingView does not publish it). Shown both ways in 7.
  d. 2H / 4H / 8H and daily bars are built from 1H on a 17:00 New York grid (what an OANDA chart does). Daily EMA50 / ATR are seeded from the 1H
     history only, so the first ~3 months of daily-based rules (XAU prior day, AUDUSD, EURJPY 8H) are less reliable or blank.
  e. 8H books (NAS100, EURJPY) are NOT in the Pine code. Ported from two header sentences only: entry next 8H open, stop p3, floor, fixed 6R / 5R.
     'ATR14 pct500 < 0.40' read as a block (as the XAU gate code is written); 'trade side of daily EMA50 or flat' read as close >= / <= EMA50.
  f. Yahoo futures GC / SI / NQ / YM stand in for XAUUSD / XAGUSD / NAS100 / US30; price floors (3.0, 6.0, 0.45, 34.5) applied to futures prices as is.
  g. Prescan input left at 'any' (its default). EXECUTE_MODE has no effect in v90.
  h. A gap through the target is filled at the target, not better.
  i. Yahoo's stub bar at Friday 17:00 New York (not on a TradingView FX chart) is dropped; otherwise it becomes a fake one-bar 'prior day' every Monday.
     lab.py's bad-tick filter (bar range > 25x the rolling median) is kept.
Could NOT be ported (not in the Pine; the header says they live only in the Python scanner): per-currency / account-aware cap, held-symbol rule,
  'add allowlist', live room re-check, the Jimmy prescan file, anything the scanner does with live positions. Section 7 shows a one-trade-per-
  symbol+book version as a rough stand-in for 'held symbol'. So the header numbers and this replay are not the same book.
Problems found in the Pine logic itself:
  1. Duplicate signals. 'birth' is re-tested on every bar that confirms ANY pivot, even when the swing list did not change, so the same 1-2-3 is
     labelled again (same stop) whenever another same-side pivot prints. The replay takes them all, as the script labels them (see section 7).
  2. HTF books repaint between history and live. On history request.security(lookahead_off) hands the 1H chart the 4H/2H bar that just CLOSED, and
     the script labels the first 1H bar of the next HTF bar with entry = that bar's open. In real time the same call returns the still-forming HTF
     bar, so at the moment the alert can fire (close of that first 1H bar) the 'birth' is computed from a 1-hour-old unfinished HTF bar - a
     different signal from the one shown on history. Also the label only appears at the CLOSE of the 1H bar whose OPEN is the entry price: a chart
     user is one hour late against the price shown (fill optimism on the chart; the scanner may fill at the open by itself).
  3. Entry = close of the confirm bar with zero slippage, and after a Friday close the real fill is Sunday's open. Section 7 shows next-open fills.
  4. MINSTOP bypass hole: for GBPCAD / GBPNZD / XAGUSD a signal whose price has already gone THROUGH the stop (room n/a) is un-blocked by the bypass
     when the 'stop distance' is big, and then nothing re-blocks it, so the script can print QUAL with the stop on the wrong side of the entry.
     It did not happen in this data (0 cases); it is a latent bug, not a source of error in these numbers.
  5. XAU 2H: room minimum 2.0R with a 2R fallback target makes the rounded no-entry-past line equal the entry; rounding to 2 dp then blocks or
     passes these signals by float noise.
  6. No look-ahead found in the 1H path: pivots are used 2 bars late, daily values use [1] with lookahead_on (the safe form), 4H values are closed bars.
On the gate procedure: every version v66..v78 was accepted because it beat the previous version on the SAME three windows (2019-22, 2023-24,
  2025-26). After 13+ rounds of that, plus per-symbol floors, room minimums, weekday and hour rules and book cuts all chosen on those windows,
  none of the three windows is out of sample any more - '2025-26' is as fitted as the others. Total R rose from about +400R to +1307R across the
  gates with no new data, which is what selection on the test set looks like. The header numbers are an upper bound on in-sample fit, not an
  estimate of live edge. The only untouched evidence is data the rules never saw: a different feed (this replay) or trades after 2026-12-01.
Sample limits: about 2.8 years of 1H (2.4 for futures), one data vendor, Yahoo FX quotes are indicative mid prices quantised to ~1 pip (pivots and
  small stops are noisier than on Dukascopy ticks), and overlapping trades in correlated pairs make the effective sample much smaller than n."""

if __name__ == "__main__":
    main()
