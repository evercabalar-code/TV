#!/usr/bin/env python3
"""pb90v_audit.py - reviewer's audit of the pb90 replay engine. Does not modify pb90_*.py; it imports them and, for the look-ahead and
sensitivity tests, swaps their data loader / detector at run time (monkeypatch) only.
  A. independent re-simulation of every trade in data/pb90_trades.parquet (own bar loader, own loop) -> exit bar / price / R compared
  B. look-ahead: truncation test (signals computed on data cut at bar T must equal the full-history signals up to T)
  C. dropped data: (1) stub bars put back into the exit path only, (2) stub bars kept everywhere, (3) lab.py bad-tick filter count
  D. ordering / gap bounds: target-before-stop inside a bar (optimistic bound), fill at next open, Friday-close entries
  E. duplicates / overlaps
  F. pivot tie rule, third reading
  G. spread constants and cost sensitivity
"""
import os, sys, time
import numpy as np, pandas as pd
import pb90_port as PP
import pb90_replay as PR
from pb90v_indep import bars, pivots

OUT = []
def pr(*a):
    s = " ".join(str(x) for x in a); OUT.append(s); print(s); sys.stdout.flush()

METAL = ["XAUUSD", "XAGUSD"]; INDEX = ["NAS100", "US30"]
def cls(s): return "metals" if s in METAL else "indices" if s in INDEX else "FX"

def ct(x, wk):
    """mean, week-clustered t-stat (cluster-robust SE with G/(G-1) correction)."""
    x = np.asarray(x, float); n = len(x)
    if n < 2: return float("nan")
    m = x.mean(); g = pd.Series(x - m).groupby(np.asarray(wk)).sum().values; G = len(g)
    if G < 2: return float("nan")
    se = np.sqrt((g ** 2).sum() * G / (G - 1)) / n
    return m / se if se > 0 else float("nan")

def stat(d, col="R2"):
    if len(d) == 0: return f"{0:>6}"
    x = d[col].values; wk = (d.t.values // (7 * 86400))
    return f"{len(d):>6}{100 * (x > 0).mean():>7.1f}{x.mean():>8.3f}{x.sum():>9.1f}{ct(x, wk):>7.2f}"
SH = f"{'n':>6}{'win%':>7}{'avgR':>8}{'totR':>9}{'t_wk':>7}"


def my_sim(o, h, l, c, start, side, stp, tgt, tp_first=False):
    """own exit loop. Returns (bar, price, code) code 0 stop, 1 target, 2 end of data."""
    for j in range(start, len(c)):
        if side > 0:
            gap = o[j] <= stp; hit_s = l[j] <= stp; hit_t = h[j] >= tgt
        else:
            gap = o[j] >= stp; hit_s = h[j] >= stp; hit_t = l[j] <= tgt
        if gap: return j, o[j], 0
        if tp_first and hit_t: return j, tgt, 1
        if hit_s: return j, stp, 0
        if hit_t: return j, tgt, 1
    return len(c) - 1, c[-1], 2


def resim(T, drop_stub=True, tp_first=False, next_open_if=None):
    """re-simulate port trades on my own bars. Returns arrays (exit_t, exit_px, code, R2)."""
    ex_t = np.full(len(T), np.nan); ex_p = ex_t.copy(); code = ex_t.copy(); R2 = ex_t.copy()
    for s, g in T.groupby("sym"):
        d = bars(s, drop_stub); t = d.t.values; o, h, l, c = (d[k].values for k in "ohlc")
        pos = {int(x): k for k, x in enumerate(t)}
        for ix, r in zip(g.index, g.itertuples()):
            if r.book == "1h":
                k = pos[int(r.t) - 3600]; start = k + 1
                if not drop_stub:                       # entry bar found in the un-dropped series
                    pass
            else:
                start = pos[int(r.t)]
            if start >= len(c): continue
            ent = r.ent
            j, px, cd = my_sim(o, h, l, c, start, r.side, r.stp, r.tgt, tp_first)
            loc = T.index.get_loc(ix)
            ex_t[loc] = t[j] + 3600; ex_p[loc] = px; code[loc] = cd; R2[loc] = (r.side * (px - ent) - 2 * r.spread) / r.risk
    return ex_t, ex_p, code, R2


def truncation_test(syms, cuts=(0.35, 0.6, 0.85)):
    """signals from history cut at bar T must be identical to the full-history signals whose signal / fill bar is < T - 1."""
    orig = PP.load_tv; bad = 0; n = 0
    cols = ["book", "i", "side", "ent", "stp", "tgt", "qual", "why_all"]
    for s in syms:
        _, full = PP.signals(s); F = pd.DataFrame(full)
        N = len(orig(PP.SRC.get(s, s), "1h"))
        for cf in cuts:
            Tn = int(N * cf)
            PP.load_tv = lambda src, tf, _T=Tn: orig(src, tf).iloc[:_T].reset_index(drop=True)
            try: _, part = PP.signals(s)
            finally: PP.load_tv = orig
            Pd = pd.DataFrame(part)
            a = F[F.fill < Tn][cols].reset_index(drop=True); b = Pd[Pd.fill < Tn][cols].reset_index(drop=True)
            same = len(a) == len(b) and all((a[c_].fillna(-9e9) == b[c_].fillna(-9e9)).all() if a[c_].dtype != float else np.allclose(a[c_].fillna(-9e9), b[c_].fillna(-9e9), rtol=0, atol=1e-12) for c_ in cols)
            n += len(a); bad += 0 if same else 1
            if not same:
                m = a.merge(b, on=["book", "i", "side"], how="outer", suffixes=("_f", "_c"), indicator=True)
                dif = m[(m._merge != "both") | (m.qual_f != m.qual_c) | ((m.tgt_f - m.tgt_c).abs() > 1e-12) | ((m.stp_f - m.stp_c).abs() > 1e-12)]
                pr(f"   LOOK-AHEAD? {s} cut {cf}: {len(dif)} rows differ; first: {dif.head(3).to_dict('records')}")
    return n, bad


def replay_with(**patch):
    """run the port's replay with pieces swapped; returns qualified, simulated trades."""
    saved = {k: getattr(PP, k) for k in patch}
    for k, v in patch.items(): setattr(PP, k, v)
    try: df = PR.replay()
    finally:
        for k, v in saved.items(): setattr(PP, k, v)
    return df[df.sim_ok & df.qual]


def p3_detect_tieC(h, l, n, tie):
    """port-compatible detector signature, pivots with the mirror tie rule (left strict, right beyond-or-equal)."""
    N = len(h); birth = np.zeros(N, bool); dr = np.zeros(N, np.int64); p3 = np.full(N, np.nan)
    ph, pl = pivots(list(h), list(l), n, "C"); ty = []; pp = []
    for i in range(N):
        new = False
        for p, t in ((ph[i], 1), (pl[i], -1)):
            if p != p: continue
            new = True
            if ty and ty[-1] == t:
                if (t == 1 and p > pp[-1]) or (t == -1 and p < pp[-1]): pp[-1] = p
            else:
                ty.append(t); pp.append(p)
                if len(ty) > 8: ty.pop(0); pp.pop(0)
        if new and len(ty) >= 5:
            k = len(ty) - 3; t0 = ty[k]; q1 = pp[k]; q3 = pp[k + 2]; q0 = pp[k - 2]
            if (q1 > q0 if t0 == 1 else q1 < q0) and ty[k + 1] == -t0 and ty[k + 2] == t0 and (q3 < q1 if t0 == 1 else q3 > q1):
                birth[i] = True; dr[i] = -t0; p3[i] = q3
    return birth, dr, p3


def load_keep_stub(src, tf):
    return PP.load(src, tf)


def main():
    t0 = time.time()
    D = pd.read_parquet("data/pb90_trades.parquet")
    T = D[D.sim_ok].copy(); Q = T[T.qual].copy()
    pr("PB90 REPLAY AUDIT (reviewer)"); pr("=" * 100)
    pr(f"port trades file: {len(D)} signals, {len(T)} simulated, {len(Q)} qualified; qualified 2x total {Q.R2.sum():+.1f}R avg {Q.R2.mean():+.4f}")

    pr("\nA. INDEPENDENT RE-SIMULATION of all simulated trades (own loader + own loop, same fill rules)")
    et, ep, cd, r2 = resim(T)
    ok = ~np.isnan(et)
    pr(f"   trades re-simulated {int(ok.sum())} / {len(T)}; exit time differs {int((np.abs(et - T.exit_t.values) > 0)[ok].sum())}; exit price differs {int((np.abs(ep - T.exit_px.values) > 1e-9)[ok].sum())}; "
       f"result code differs {int((cd != T.res.values)[ok].sum())}; |R2 diff| > 1e-9: {int((np.abs(r2 - T.R2.values) > 1e-9)[ok].sum())}")
    qm = T.qual.values
    pr(f"   qualified total 2x: port {T.R2.values[qm].sum():+.2f}R, mine {np.nansum(r2[qm]):+.2f}R")
    # cost arithmetic by hand
    x = Q.iloc[0]; pr(f"   cost check on one trade ({x.sym} {x.book}): side*(exit-entry) = {x.side * (x.exit_px - x.ent):.5f}, spread {x.spread}, risk {x.risk:.5f} -> "
                      f"(move - 2*spread)/risk = {(x.side * (x.exit_px - x.ent) - 2 * x.spread) / x.risk:+.4f}; port R2 {x.R2:+.4f}; R1-R2 = spread/risk: {np.allclose(Q.R1 - Q.R2, Q.spread / Q.risk)}")
    pr(f"   entry on the right side of the stop for every simulated trade: {bool((T.side * (T.ent - T.stp) > 0).all())}; target on the profit side: {bool((T.side * (T.tgt - T.ent) > 0).all())}")
    pr(f"   same-bar ambiguity: qualified trades whose exit bar touched BOTH stop and target: see D.")

    pr("\nB. LOOK-AHEAD - truncation test on the port's own signal code (1H path + 2H/4H/8H books + every block rule)")
    n, bad = truncation_test(["EURUSD", "GBPUSD", "AUDUSD", "XAUUSD", "XAGUSD", "NAS100", "US30", "AUDJPY", "GBPCAD", "EURJPY", "EURNZD", "GBPNZD"])
    pr(f"   12 symbols x 3 cut points: {n} signal rows compared, cut-vs-full mismatching runs: {bad}  (0 = no signal, level, target or verdict uses a later bar)")
    pr(f"   (elapsed {time.time() - t0:.0f}s)")

    pr("\nC. DROPPED DATA")
    nb = 0; ns = 0; rows = []
    for s in PP.SYMS:
        src = PP.SRC.get(s, s); raw = pd.read_parquet(f"data/1h/{src}.parquet"); raw["t"] = raw.t // 3600 * 3600; raw = raw.drop_duplicates("t")
        lab = PP.load(src, "1h"); tv = PP.load_tv(src, "1h"); nb += len(raw) - len(lab); ns += len(lab) - len(tv)
        st = lab[~lab.t.isin(tv.t)]; rows.append(((st.h - st.l) / st.c).values)
    rr = np.concatenate(rows)
    pr(f"   lab.py bad-tick filter removes {nb} bars over all 32 symbols; the weekend/stub rule removes {ns} bars.")
    pr(f"   removed stub bars: median range {1e4 * np.median(rr):.2f} bp of price, 90th pct {1e4 * np.percentile(rr, 90):.2f} bp, max {1e4 * rr.max():.1f} bp; zero-range share {100 * (rr == 0).mean():.0f}%")
    et2, ep2, cd2, r22 = resim(Q, drop_stub=False)
    ch = np.abs(r22 - Q.R2.values) > 1e-9
    pr(f"   (1) stub bars put back in the EXIT path only (same signals): {int(ch.sum())} of {len(Q)} qualified trades change; total 2x {Q.R2.sum():+.1f}R -> {np.nansum(r22):+.1f}R")
    Qs = replay_with(load_tv=load_keep_stub)
    pr(f"   (2) stub bars kept EVERYWHERE (signals, prior-day levels, daily ATR, exits): qualified {SH}")
    pr(f"       port as is            {stat(Q)}")
    pr(f"       stub bars kept        {stat(Qs)}")
    k0 = set(zip(Q.sym, Q.book, Q.t, Q.side)); k1 = set(zip(Qs.sym, Qs.book, Qs.t, Qs.side))
    pr(f"       same qualified signals: {len(k0 & k1)}; only without stubs {len(k0 - k1)}; only with stubs {len(k1 - k0)}")

    pr("\nD. ORDERING AND GAPS (qualified, 2x)")
    both = 0
    for s, g in Q.groupby("sym"):
        d = bars(s); pos = {int(x): k for k, x in enumerate(d.t.values)}
        for r in g.itertuples():
            j = pos.get(int(r.exit_t) - 3600)
            if j is None or r.res == 2: continue
            hs = d.l.values[j] <= r.stp if r.side > 0 else d.h.values[j] >= r.stp
            ht = d.h.values[j] >= r.tgt if r.side > 0 else d.l.values[j] <= r.tgt
            both += bool(hs and ht)
    _, _, cdo, r2o = resim(Q, tp_first=True)
    pr(f"   exit bars that touch both stop and target: {both} of {len(Q)}. Port books all as stops (pessimistic).")
    pr(f"   bound, target-first inside the bar: total {np.nansum(r2o):+.1f}R (port, stop-first: {Q.R2.sum():+.1f}R)")
    gp = Q[(Q.res == 0) & (np.abs(Q.exit_px - Q.stp) > 1e-12)]
    pr(f"   stops filled at a gap open (worse than the stop price): {len(gp)}; their average gross R {gp.gross.mean():+.2f} (a plain stop is -1.00)")
    la = pd.to_datetime(Q.t, unit="s", utc=True).dt.tz_convert("America/New_York")
    fri = Q[(Q.book == "1h") & (la.dt.dayofweek == 4).values & (la.dt.hour == 17).values]
    pr(f"   1H-path entries booked at the Friday 17:00 NY close (not fillable until Sunday): {len(fri)}; R2 as booked {fri.R2.sum():+.1f}, at next open {fri.N2.sum():+.1f}")
    n2 = Q.dropna(subset=["N2"]); pr(f"   every 1H entry at the NEXT bar's open instead of the signal close: n={len(n2)} total {n2.N2.sum():+.1f}R avg {n2.N2.mean():+.3f}")
    pr(f"   still open at end of data (marked to last close): {int((Q.res == 2).sum())} trades, {Q[Q.res == 2].R2.sum():+.1f}R of the total")

    pr("\nE. DUPLICATES / OVERLAPS (qualified)")
    Qs_ = Q.sort_values("t"); dup = 0; dupR = 0.0; open_ = {}
    for r in Qs_.itertuples():
        k = (r.sym, r.book, r.side, round(r.stp, 9))
        if k in open_ and open_[k] > r.t: dup += 1; dupR += r.R2
        else: open_[k] = r.exit_t
    pr(f"   signals that repeat a still-open trade of the same symbol, book, side and STOP (the Pine re-labels on every new pivot): {dup} of {len(Q)}, {dupR:+.1f}R at 2x")
    o1 = PR.one_at_a_time(Q)
    pr(f"   as labelled {stat(Q)}"); pr(f"   one open trade per symbol+book {stat(o1)}")
    pr(f"   exact duplicate rows (same sym, book, t, side): {int(Q.duplicated(['sym', 'book', 't', 'side']).sum())}")
    w = Q.groupby(Q.t // (7 * 86400)).R2.sum()
    pr(f"   weeks with qualified trades: {len(w)}; weekly total R: mean {w.mean():+.2f} sd {w.std():.2f}; best week {w.max():+.1f}, worst {w.min():+.1f}")

    pr("\nF. PIVOT TIE RULE (TradingView does not document it) - qualified, 2x")
    pr(f"   {'':<40}{SH}")
    pr(f"   {'port default (left >=, right >)':<40}{stat(Q)}")
    QB = replay_with(p3_detect=lambda h, l, n, tie: p3_detect_orig(h, l, n, 1))
    pr(f"   {'strict both sides':<40}{stat(QB)}")
    QC = replay_with(p3_detect=p3_detect_tieC)
    pr(f"   {'mirror (left >, right >=)':<40}{stat(QC)}")

    pr("\nG. COST")
    pr("   Pine floor comments -> spread: " + ", ".join(f"{k} {PP.LV_FLOOR[k]}/{n}={PP.LV_FLOOR[k] / n:.5g}" for k, n in
       (("EURUSD", 20), ("GBPUSD", 25), ("USDJPY", 10), ("EURJPY", 15), ("AUDJPY", 10), ("GBPJPY", 15), ("XAGUSD", 15), ("XAUUSD", 10))))
    okc = all(abs(PP.SPREAD[k] - PP.LV_FLOOR[k] / n) < 1e-12 for k, n in (("EURUSD", 20), ("GBPUSD", 25), ("USDJPY", 10), ("EURJPY", 15), ("AUDJPY", 10), ("GBPJPY", 15), ("XAGUSD", 15), ("XAUUSD", 10)))
    oth = all(abs(PP.SPREAD[k] - PP.LV_FLOOR[k] / 20) < 1e-12 for k in PP.LV_FLOOR if k not in ("GBPUSD", "USDJPY", "EURJPY", "AUDJPY", "GBPJPY", "XAGUSD", "XAUUSD"))
    pr(f"   port SPREAD equals those: {okc}; every other floored symbol = floor/20: {oth}; NAS100 3.45 = header '10x=34.5pt'; US30 3.0 assumed (no Pine constant).")
    ix = Q[Q.sym.isin(INDEX) & (Q.book == "1h")]
    pr(f"   indices 1H (no stop floor in the Pine): n={len(ix)}, median stop {np.median(ix.risk / ix.spread):.1f} x spread, 10th pct {np.percentile(ix.risk / ix.spread, 10):.1f} x; share with stop < 5 x spread {100 * (ix.risk / ix.spread < 5).mean():.0f}%")
    for k in (0, 1, 2, 3):
        col = (Q.gross - k * Q.spread / Q.risk)
        pr(f"   {k}x spread: all {col.sum():+8.1f}R | FX {col[Q.sym.map(cls) == 'FX'].sum():+7.1f} | metals {col[Q.sym.map(cls) == 'metals'].sum():+7.1f} | indices {col[Q.sym.map(cls) == 'indices'].sum():+7.1f}")
    open("data/pb90v_audit_out.txt", "w").write("\n".join(OUT) + "\n")


p3_detect_orig = PP.p3_detect
if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
