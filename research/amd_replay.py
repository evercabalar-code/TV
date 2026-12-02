#!/usr/bin/env python3
"""amd_replay.py - replay amd_port.run() on every dataset available, funnel + results + controls + hand-checks -> report_amd.txt
usage: python3 amd_replay.py            (run from research/)
Datasets: GC_F 5m (Yahoo gold futures, data/5m/GC_F.parquet) and, if amd_build_duka.py produced it, data/amd_xau_5m.parquet."""
import os, sys, numpy as np, pandas as pd
from amd_port import run, simulate, atr_pine, DAY

HERE = os.path.dirname(os.path.abspath(__file__))
SPREAD = 0.30
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)

def load_gc():
    d = pd.read_parquet(f"{HERE}/data/5m/GC_F.parquet")
    d = d[d.t % 300 == 0].drop_duplicates("t").sort_values("t").reset_index(drop=True)   # drops Yahoo's unaligned live-quote row
    return d

def ts(x): return pd.to_datetime(int(x), unit="s").strftime("%Y-%m-%d %H:%M")

def stats(R):
    R = np.asarray(R, float); n = len(R)
    if n == 0: return dict(n=0, win=np.nan, avg=np.nan, tot=0.0, t=np.nan, lo=np.nan, hi=np.nan)
    sdv = R.std(ddof=1) if n > 1 else np.nan
    t = R.mean() / (sdv / np.sqrt(n)) if n > 1 and sdv > 0 else np.nan
    rng = np.random.default_rng(7)
    bs = rng.choice(R, (10000, n)).mean(1) if n > 1 else np.array([np.nan])
    return dict(n=n, win=100 * (R > 0).mean(), avg=R.mean(), tot=R.sum(), t=t, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), sd=sdv)

def line(name, R):
    s = stats(R)
    if s["n"] == 0: return f"  {name:<44} n=  0"
    return (f"  {name:<44} n={s['n']:>3}  win={s['win']:5.1f}%  avgR={s['avg']:+.3f}  totR={s['tot']:+7.2f}  t={s['t']:+.2f}  "
            f"95% bootstrap CI of mean [{s['lo']:+.3f}, {s['hi']:+.3f}]")

def net(trs, mult):
    return np.array([x["R"] - mult * SPREAD / x["risk"] for x in trs])

def funnel(days):
    f = lambda k: sum(1 for d in days if d.get(k))
    P(f"  weekdays (Mon-Fri) with bars            {len(days)}")
    P(f"  valid Asia ranges (>=59 bars 00-07)     {f('asia')}")
    P(f"  sweeps 07-12 (first side)               {sum(1 for d in days if d['sweep'] != 0)}   "
      f"[high swept->short {sum(1 for d in days if d['sweep'] < 0)}, low swept->long {sum(1 for d in days if d['sweep'] > 0)}; "
      f"both sides in one bar {f('both')}; no sweep {sum(1 for d in days if d['asia'] and d['sweep'] == 0 and not d['both'])}]")
    P(f"  MSS found (>=1 MSS close)               {f('mss')}   [no MSS: opposite Asia side hit first {f('opp')}, 3h/16:50 timeout {f('msstimeout')}]")
    P(f"  MSS with FVG in displacement            {f('fvg')}")
    why = {}
    for d in days:
        if d["fvg"] and not d["armed"]: why[d["why"]] = why.get(d["why"], 0) + 1
    P(f"  armed (swing TP >=1R and stop >=20x)    {f('armed')}   [rejected: {why}]")
    P(f"  cancelled (target traded first)         {f('cancelled')}")
    P(f"  never touched by 17:00                  {f('expired')}")
    P(f"  touched (limit fill bar)                {f('touched')}")
    P(f"  filter d passed (HL/LH after extreme)   {sum(1 for d in days if d['touched'] and d.get('hl'))}")
    P(f"  trades                                  {f('trade')}")

def by_month(trs, mult=2):
    if not trs: return
    df = pd.DataFrame(dict(m=[pd.to_datetime(x["day"], unit="s").strftime("%Y-%m") for x in trs], R=net(trs, mult)))
    P(f"  by month (net {mult}x spread):")
    for m, g in df.groupby("m"):
        P(f"    {m}  n={len(g):>3}  win={100 * (g.R > 0).mean():5.1f}%  avgR={g.R.mean():+.3f}  totR={g.R.sum():+7.2f}")

def show(d, t, o, h, l, c, atr, rec, trs, lo_pad=4, hi_pad=3):
    """hand-check print: the bars from the sweep to the exit"""
    tr = next((x for x in trs if x["day"] == rec["day"]), None)
    b0 = rec["b_sweep"] - lo_pad
    b1 = (tr["b_exit"] if tr else rec.get("b_fill", rec.get("b_mss", rec["b_sweep"]))) + hi_pad
    b1 = min(b1, b0 + 110, len(t) - 1)
    P(f"  day {ts(rec['day'])[:10]}  Asia H={rec['AH']:.2f} L={rec['AL']:.2f} ({rec['cnt']} bars)  side={'LONG' if rec['sweep'] > 0 else 'SHORT'}")
    if rec["fvg"]:
        P(f"  MSS bar {ts(t[rec['b_mss']])}: close beyond k=2 pivot {rec['pivref']:.2f} (pivot bar {ts(t[rec['pivrefIdx']])});  extreme {rec['ext']:.2f} at {ts(t[rec['extBar']])};  ATR14={rec['atr']:.2f}")
        P(f"  entry(FVG edge)={rec['e0']:.2f}  stop={rec['sl']:.2f}  risk={rec['risk']:.2f}  target={rec['tp']:.2f}  armed={rec['armed']} {rec['why']}")
    if rec["touched"]:
        P(f"  fill bar {ts(t[rec['b_fill']])}: last confirmed k=2 pivot on the stop side = {rec['fpiv']:.2f} at {ts(t[rec['fpivIdx']])} -> filter d {'PASS' if rec['hl'] else 'FAIL'}")
    if tr: P(f"  exit {ts(t[tr['b_exit']])} {tr['reason']}  R gross={tr['R']:+.3f}  net2x={tr['R'] - 2 * SPREAD / tr['risk']:+.3f}")
    P("     time(UTC)           open      high       low     close   marks")
    for b in range(max(b0, 0), b1 + 1):
        m = []
        if b == rec["b_sweep"]: m.append("SWEEP")
        if rec["fvg"] and b == rec["extBar"]: m.append("EXT")
        if rec["fvg"] and b == rec["pivrefIdx"]: m.append("k2-pivot(MSS ref)")
        if rec["fvg"] and b == rec["b_mss"]: m.append("MSS/armed" if rec["armed"] else "MSS")
        if rec["touched"] and b == rec["fpivIdx"]: m.append("k2-pivot(filter d)")
        if rec["touched"] and b == rec["b_fill"]: m.append("FILL")
        if tr and b == tr["b_exit"]: m.append("EXIT " + tr["reason"])
        P(f"     {ts(t[b])}  {o[b]:9.2f} {h[b]:9.2f} {l[b]:9.2f} {c[b]:9.2f}   {' '.join(m)}")
    P("")

def replay(name, d, note, nshow=3):
    t = d.t.values.astype(np.int64); o, h, l, c = (d[k].values.astype(float) for k in "ohlc")
    P("=" * 150); P(f"DATASET {name}: {note}")
    nd = len(np.unique(t // DAY))
    P(f"  bars {len(t)}  {ts(t[0])} .. {ts(t[-1])} UTC   calendar days with bars {nd}")
    days, trs = run(t, o, h, l, c)
    P("FUNNEL (script as written)"); funnel(days)
    P("RESULT (script as written: filter d on, fill on touch)")
    for m in (0, 1, 2, 3): P(line(f"net of {m}x spread ({m * SPREAD:.2f})" if m else "gross", net(trs, m)))
    if trs:
        rs = {}
        for x in trs: rs[x["reason"]] = rs.get(x["reason"], 0) + 1
        P(f"  exits: {rs};  longs {sum(1 for x in trs if x['sd'] > 0)} shorts {sum(1 for x in trs if x['sd'] < 0)};  "
          f"median risk {np.median([x['risk'] for x in trs]):.2f}  median target {np.median([x['rr'] for x in trs]):.2f}R")
        P(f"  ambiguity counters: stop+target in one bar (booked as stop) {sum(x['both'] for x in trs)};  fill bar opened beyond the limit "
          f"(limit would be marketable) {sum(x['mkt'] for x in trs)};  target also inside the fill bar's range {sum(x['tp_on_fillbar'] for x in trs)}")
        by_month(trs, 2)
        # self-check: the stand-alone simulate() reproduces the state machine's exits
        for x in trs:
            R, why, be, _ = simulate(t, h, l, c, x["b_fill"], x["sd"], x["entry"], x["sl"], x["tp"])
            assert abs(R - x["R"]) < 1e-9 and why == x["reason"], (x, R, why)
    # ---- controls
    P("CONTROLS (same geometry)")
    days_a, trs_a = run(t, o, h, l, c, use_filter=False)
    P(line("(a) all touched setups, NO filter d, net 2x", net(trs_a, 2)))
    P(line("    of which filter d would PASS, net 2x", net([x for x in trs_a if x["hl"]], 2)))
    P(line("    of which filter d would FAIL, net 2x", net([x for x in trs_a if not x["hl"]], 2)))
    fl = []; fla = []
    for src, dst in ((trs, fl), (trs_a, fla)):
        for x in src:
            sd2 = -x["sd"]; dist = abs(x["tp"] - x["entry"])
            sl2 = x["entry"] - sd2 * x["risk"]; tp2 = x["entry"] + sd2 * dist       # same 1R stop distance, same target distance, other side
            R, why, be, both = simulate(t, h, l, c, x["b_fill"], sd2, x["entry"], sl2, tp2)
            dst.append(dict(x, R=R, reason=why, sd=sd2))
    P(line("(b) same fills FLIPPED (mirrored stop/target), net 2x", net(fl, 2)))
    P(line("    flipped, gross", net(fl, 0)))
    P(line("    flipped on ALL touched setups (no filter), net 2x", net(fla, 2)))
    P(line("    exact counterparty of the trades (-gross-2x)", np.array([-x["R"] - 2 * SPREAD / x["risk"] for x in trs])))
    for thr_name, thr in (("1x spread 0.30", SPREAD), ("2x spread 0.60", 2 * SPREAD)):
        days_c, trs_c = run(t, o, h, l, c, through=thr)
        P(line(f"(c) fill only if traded THROUGH limit by {thr_name}, net 2x", net(trs_c, 2)))
        if thr == SPREAD:
            P(line("    same, net 1x", net(trs_c, 1))); P(line("    same, net 3x", net(trs_c, 3)))
            k0 = {x["day"]: x for x in trs}; k1 = {x["day"]: x for x in trs_c}
            lost = [k0[k] for k in k0 if k not in k1]; moved = [k for k in k0 if k in k1 and k0[k]["b_fill"] != k1[k]["b_fill"]]
            P(f"    trades lost to the trade-through rule: {len(lost)} (their net-2x R as touch fills: "
              f"{', '.join(f'{v:+.2f}' for v in net(lost, 2))});  filled on a later bar: {len(moved)};  new trades (touch bar failed filter d before): {len([k for k in k1 if k not in k0])}")
            days_ca, trs_ca = run(t, o, h, l, c, through=thr, use_filter=False)
            P(line("    trade-through + NO filter d, net 2x", net(trs_ca, 2)))
    # ---- diagnostics on the Pine logic (not part of the script, nothing here changes the result above)
    P("DIAGNOSTICS")
    al = []; skipped = 0
    for x in trs:
        b = x["b_fill"]; e = c[b]; sd = x["sd"]
        if x["reason"] == "stop_fillbar" or sd * (e - x["sl"]) <= 0 or sd * (x["tp"] - e) <= 0: skipped += 1; continue
        R, why, be, both = simulate(t, h, l, c, b, sd, e, x["sl"], x["tp"], skip_fillbar=True)
        al.append(dict(x, R=R, risk=abs(e - x["sl"]), reason=why))
    P(line("alert follower: market at fill-bar CLOSE, net 2x", net(al, 2)))
    P(f"    (the 'AMD entry touched' alert only exists at the close of the fill bar; same stop/target, R on the actual risk; {skipped} skipped: "
      f"stopped inside the fill bar or close already beyond stop/target)")
    if trs:
        adv = [x["sd"] * (c[x["b_fill"]] - x["entry"]) / x["risk"] for x in trs]
        P(f"    fill-bar close vs limit price, in R, in the trade's favour: mean {np.mean(adv):+.3f}  median {np.median(adv):+.3f}")
    fv = [r for r in days if r["fvg"]]
    P(f"  MSS reference pivot (latest confirmed k=2 swing, never required to be recent or unbroken): of {len(fv)} MSS+FVG days, "
      f"pivot older than the sweep bar {sum(1 for r in fv if r['pivrefIdx'] < r['b_sweep'])}, older than the extreme bar {sum(1 for r in fv if r['pivrefIdx'] < r['extBar'])}, "
      f"MSS on the very first bar after the sweep {sum(1 for r in fv if r['b_mss'] == r['b_sweep'] + 1)}")
    tt = [r for r in days if r["touched"]]
    P(f"  touched setups whose fill bar OPENED beyond the limit (FVG already traded into before arming / gap): {sum(1 for r in tt if (o[r['b_fill']] < r['e0'] if r['sweep'] > 0 else o[r['b_fill']] > r['e0']))} of {len(tt)};  "
      f"filled on the bar right after the MSS bar: {sum(1 for r in tt if r['b_fill'] == r['b_mss'] + 1)}")
    # ---- hand checks
    P(f"HAND-CHECKS ({name})")
    atr = atr_pine(h, l, c)
    pick = [r for r in days if r["trade"]][:nshow]
    extra = [r for r in days if r["touched"] and not r["trade"]][:1] + [r for r in days if r["cancelled"]][:1] + [r for r in days if r["fvg"] and not r["armed"]][:1]
    for r in pick + extra: show(d, t, o, h, l, c, atr, r, trs)
    return days, trs

if __name__ == "__main__":
    replay("GC_F 5m (Yahoo)", load_gc(), "COMEX gold FUTURES front contract, Yahoo, last ~60 trading days. Not XAUUSD spot: different feed, "
           "futures basis, 1h daily break at 21:00/22:00 UTC")
    fx = f"{HERE}/data/amd_xau_5m.parquet"
    if os.path.exists(fx):
        dd = pd.read_parquet(fx)
        note = open(f"{HERE}/data/amd_xau_5m.note").read().strip() if os.path.exists(f"{HERE}/data/amd_xau_5m.note") else ""
        replay("XAUUSD 5m (Dukascopy BID)", dd, note)
    else:
        P("=" * 150); P("DATASET XAUUSD 5m (Dukascopy): NOT AVAILABLE (see header)")
    open(f"{HERE}/data/amd_replay_out.txt", "w").write("\n".join(OUT) + "\n")
