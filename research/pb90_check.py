#!/usr/bin/env python3
"""pb90_check.py - hand checks of the port. Prints the bars around a few signals with an INDEPENDENT (slow, plain Python) swing list,
the rule inputs, and the bar where the replay says the trade ended, so each can be checked by eye."""
import sys, numpy as np, pandas as pd
from pb90_port import signals, LV_FLOOR, SPREAD
from pb90_replay import sim

def naive_swings(h, l, upto, n=2):
    """swing list exactly as the Pine text reads, written a second time without numba: returns list of [type, price, pivot_bar]."""
    sw = []
    for i in range(2 * n, upto + 1):
        j = i - n
        isH = all(h[q] < h[j] for q in range(j + 1, j + n + 1)) and all(h[q] <= h[j] for q in range(j - n, j))
        isL = all(l[q] > l[j] for q in range(j + 1, j + n + 1)) and all(l[q] >= l[j] for q in range(j - n, j))
        for t, ok, p in ((1, isH, h[j]), (-1, isL, l[j])):
            if not ok: continue
            if sw and sw[-1][0] == t:
                if (t == 1 and p > sw[-1][1]) or (t == -1 and p < sw[-1][1]): sw[-1] = [t, p, j]
            else:
                sw.append([t, p, j]); sw[:] = sw[-8:]
    return sw

def ts(t): return pd.Timestamp(t, unit="s", tz="UTC").tz_convert("America/New_York").strftime("%Y-%m-%d %a %H:%M NY")

def show(sym, book, pick):
    S, rows = signals(sym)
    rows = [r for r in rows if r["book"] == book and r["okside"]]
    q = [r for r in rows if r["qual"]]
    r = q[pick % len(q)]
    i = r["i"]; print("=" * 110); print(f"{sym} {book}  signal bar #{i}  {ts(S.t[i])}  side {r['side']:+d}  QUAL={r['qual']}  why='{r['why_all']}'")
    print(f"  entry {r['ent']:.5f}  stop {r['stp']:.5f}  target {r['tgt']:.5f}  risk {r['risk']:.5f} = {r['risk'] / SPREAD[sym]:.1f} x spread  floor {LV_FLOOR.get(sym)}  room {r['room']:.2f}R")
    print(f"  prior week H/L {S.pwH[i]:.5f}/{S.pwL[i]:.5f}  prior day H/L {S.pdH[i]:.5f}/{S.pdL[i]:.5f}  pdDirT {S.pdDirT[i]}  ATR14 {S.a14[i]:.5f}  4H C/EMA20/EMA50 {S.tr4C[i]:.5f}/{S.tr4E[i]:.5f}/{S.tr4E50[i]:.5f}")
    if book == "1h":
        sw = naive_swings(S.h, S.l, i)
        print("  independent swing list (type +1 high / -1 low, price, bars back from signal):", [(a, round(b, 5), i - c) for a, b, c in sw[-5:]])
        a = sw[-3:]; q0 = sw[-5] if len(sw) >= 5 else None
        print(f"  swing1 {a[0][1]:.5f} vs swing0 {q0[1]:.5f} (turn), swing3 {a[2][1]:.5f} vs swing1 -> direction {-a[0][0]:+d}, stop {a[2][1]:.5f}   port stop {r['stp']:.5f}  MATCH={abs(a[2][1] - r['stp']) < 1e-12 and -a[0][0] == r['side']}")
        lo = i - 12
    else:
        lo = i - 3
        print("  (HTF book: entry = open of this 1H bar, the first of a new HTF bar; stop = swing 3 of the HTF bars built on the 17:00 NY grid)")
    j, px, res = sim(S.o, S.h, S.l, S.c, r["fill"], r["side"], r["ent"], r["stp"], r["tgt"])
    print(f"  replay: ends on bar #{j} {ts(S.t[j])} at {px:.5f} ({['STOP', 'TARGET', 'open at end'][res]})  gross {r['side'] * (px - r['ent']) / r['risk']:+.2f}R")
    hi = min(S.N, max(i + 6, min(j + 2, i + 30)))
    for k in range(lo, hi):
        tag = " <- signal (confirm) bar" if k == i else " <- pivot bar (swing 3)" if (book == "1h" and k == i - 2) else " <- exit bar" if k == j else ""
        print(f"   #{k} {ts(S.t[k])}  O {S.o[k]:.5f} H {S.h[k]:.5f} L {S.l[k]:.5f} C {S.c[k]:.5f}{tag}")
    if j >= hi: print(f"   ... #{j} {ts(S.t[j])}  O {S.o[j]:.5f} H {S.h[j]:.5f} L {S.l[j]:.5f} C {S.c[j]:.5f} <- exit bar")

def htf_check(sym, hours, pick):
    """rebuild the HTF bars by hand around one HTF signal and show the swing list on them."""
    S, rows = signals(sym)
    q = [r for r in rows if r["book"] == f"{hours}H" and r["qual"]]; r = q[pick % len(q)]; i = r["i"]
    key = (S.nyn - 17 * 3600) // (hours * 3600); ks = sorted(set(key[:i])); hb = [];
    for k in ks[-40:]:
        m = key[:i] == k; hb.append((S.t[:i][m][0], S.h[:i][m].max(), S.l[:i][m].min(), int(m.sum())))
    h = np.array([x[1] for x in hb]); l = np.array([x[2] for x in hb]); sw = naive_swings(h, l, len(hb) - 1)
    print("-" * 110); print(f"{sym} {hours}H book signal filled {ts(S.t[i])} at open {S.o[i]:.5f}; last 7 closed {hours}H bars (start, high, low, n 1H bars):")
    for x in hb[-7:]: print(f"   {ts(x[0])}  H {x[1]:.5f} L {x[2]:.5f}  n={x[3]}")
    print("  independent HTF swing list:", [(a, round(b, 5), len(hb) - 1 - c) for a, b, c in sw[-5:]], f" -> stop {sw[-1][1]:.5f}, port stop {r['stp']:.5f}, MATCH={abs(sw[-1][1] - r['stp']) < 1e-12}")

def bulk():
    """every 1H-path signal of 6 symbols against the independent swing list."""
    bad = 0; n = 0
    for sym in ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "NAS100", "AUDCAD"]:
        S, rows = signals(sym); rows = [r for r in rows if r["book"] == "1h"]
        last = None
        for r in rows[:: max(1, len(rows) // 150)]:
            sw = naive_swings(S.h[max(0, r["i"] - 400):r["i"] + 1], S.l[max(0, r["i"] - 400):r["i"] + 1], min(400, r["i"]))
            ok = len(sw) >= 5 and abs(sw[-1][1] - r["stp"]) < 1e-12 and -sw[-3][0] == r["side"]; n += 1; bad += not ok
    print(f"bulk check: {n} sampled 1H signals re-derived from a 400-bar window with the independent swing code, mismatches: {bad}")

if __name__ == "__main__":
    show("GBPUSD", "1h", 5); show("AUDUSD", "1h", 11); show("XAUUSD", "1h", 40); show("NAS100", "1h", 100)
    show("AUDJPY", "4H", 30); htf_check("AUDJPY", 4, 30); show("XAUUSD", "2H", 77); htf_check("XAUUSD", 2, 77)
    bulk()
