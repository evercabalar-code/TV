#!/usr/bin/env python3
"""lb2_check.py - hand-check: print the bars around a few replayed setups (and an independent brute-force re-derivation of the
base / arm test with pandas) so the port can be verified by eye.  python lb2_check.py"""
import numpy as np, pandas as pd
import lb2_port as P

OC = {0: "STOP", 1: "TARGET", 2: "TIMEOUT"}

def show(sym, tf, pick, conv="ny", out=print):
    tr, d = P.run(sym, tf, conv, want_bars=True)
    sel = tr[pick(tr)]
    if not len(sel): out(f"\n=== {sym} {tf}: no setup matches the pick"); return
    r = sel.iloc[0]; i, f, x, L, s = int(r.arm), int(r.fill), int(r.exit), int(r.L), int(r.side)
    out(f"\n=== {sym} {tf} ({conv})  arm bar {i}  L={L}  side={s:+d}  edge={r.edge:.5f}  risk={r.risk:.5f} (natural {r.nat_risk:.5f}, floor "
        f"{40 * P.SPREAD[sym]:.5f})  sl={r.edge - s * r.risk:.5f}  tp={r.edge + 2 * s * r.risk:.5f}  -> {OC[int(r.oc)]} R={r.R:+.3f}"
        f"  fill-bar-stop={int(r.fb_stop)}")
    # independent re-derivation with pandas (Pine semantics: hiK[L], loK[L], a[L])
    hiK = d.c.rolling(P.K).max(); loK = d.c.rolling(P.K).min(); hi, lo, at = hiK[i - L], loK[i - L], d.a[i - L]
    out(f"    check: hiK[L]={hi:.5f} loK[L]={lo:.5f} height={hi - lo:.5f} <= ATR[L]={at:.5f} : {hi - lo <= at};  close={d.c[i]:.5f} vs "
        f"hi+ATR={hi + at:.5f} / lo-ATR={lo - at:.5f};  trD={d.trD[i]} tr4={d.tr4[i]}")
    for L2 in range(1, L):                                            # why smaller L did not arm
        h2, l2, a2 = hiK[i - L2], loK[i - L2], d.a[i - L2]
        out(f"    L={L2}: height {h2 - l2:.5f} vs ATR {a2:.5f} -> base={h2 - l2 <= a2}; close beyond? up {d.c[i] >= h2 + a2} dn {d.c[i] <= l2 - a2}")
    lo_i = max(0, i - L - P.K - 1); hi_i = min(len(d), max(f + 4, i + 3)); ex = sorted(set(list(range(lo_i, hi_i)) + list(range(max(x - 2, 0), min(x + 2, len(d))))))
    prev = None
    for b in ex:
        if prev is not None and b != prev + 1: out("      ...")
        tag = ("BASE " if i - L - P.K + 1 <= b <= i - L else "") + ("ARM " if b == i else "") + ("FILL " if b == f else "") + ("EXIT" if b == x else "")
        out(f"    {b:6d} {pd.to_datetime(d.t[b], unit='s')}  o={d.o[b]:.5f} h={d.h[b]:.5f} l={d.l[b]:.5f} c={d.c[b]:.5f} atr={d.a[b]:.5f} "
            f"trD={d.trD[b]:+d} tr4={d.tr4[b]:+d}  {tag}")
        prev = b

def main(out=print):
    show("EURUSD", "1h", lambda t: (t.oc == 1) & (t.side > 0) & (t.arm > 5000), out=out)
    show("USDJPY", "1h", lambda t: (t.oc == 0) & (t.side < 0) & (t.arm > 8000), out=out)
    show("GBPUSD", "1h", lambda t: (t.fb_stop == 1), out=out)
    show("XAUUSD", "4h", lambda t: (t.arm > 500), out=out)
    show("US30", "4h", lambda t: (t.oc == 2), out=out)
    show("EURJPY", "1h", lambda t: (t.L >= 4) & (t.arm > 3000), out=out)

if __name__ == "__main__":
    main()
