#!/usr/bin/env python3
"""lb2_port.py - faithful Python port of reference/line_base_v2.pine (Line Base v2) + replay on the Yahoo data.

Run from research/:   python lb2_port.py            -> data/lb2_trades.parquet (all conventions)
Port notes (line numbers refer to the .pine):
  * ATR = ta.atr(14): RMA of true range, TR[0] = high-low, seed = SMA of the first 14 TRs (value first exists on bar 13).
  * scan (179-205): only when stage == 0 and bar_index > K+nImp+atrLen (=28); L = 1..8 in order; base = the K closes ending L bars
    ago (hiK[L], loK[L]) with ATR a[L]; "dead" if any close[1..L-1] already was >= 1 ATR beyond the base; arm on the first L where the
    CURRENT close is >= 1 ATR beyond and trD == tr4 == side (a base that fails the side/trend test does not stop the L loop).
  * trend (147-161): request.security(tf, bosTrend()[1], lookahead_on) == state of the last higher-timeframe bar that closed BEFORE
    the higher-timeframe bar containing the chart bar's open.  Daily / 4H bars are built from the 1h file.
      conv "ny"  (primary, TradingView FX/CFD convention): day rolls 17:00 New York, 4H bars anchored on that roll
      conv "utc" (sensitivity; the authors' scanner is said to use UTC buckets): day rolls 00:00 UTC, 4H = UTC buckets
  * risk = max(|edge - (base -/+ 0.1 ATR)|, 40 x spread); sl = edge -/+ risk; tp = edge +/- 2 risk  (194-199)
  * stage 1 (210-215): from the bar AFTER the arm bar: fill if the bar trades through the edge; else stale when bar - armBar >= 20
    (so the limit is live on bars arm+1 .. arm+20, fill wins on bar arm+20).  No cancel if the target trades first (as in the Pine).
  * stage 2 (216-218): NOT evaluated on the fill bar.  From the next bar: resolved if stop or target traded, or bar - armBar > expiry
    (expiry counts from the ARM bar, not the fill).  Pine does not score trades; scoring here: stop before target inside a bar
    (-1R / +2R at the level, no gap adjustment), timeout = close of the resolving bar.
  * resolved -> stage 0 at the end of that bar, so the next scan is on the following bar (one setup at a time).
Extra columns: fb_stop = the fill bar itself traded through the stop (Pine ignores it); R_fb = R if that counts as -1R (same trades,
re-scored); flip_* = same setup / same fill, direction reversed (stop = 1 risk the other way, target 2 risk), the no-edge control."""
import re, sys, numpy as np, pandas as pd
from numba import njit
import lab

PINE = "../reference/line_base_v2.pine"
SPREAD = dict(AUDJPY=0.018, AUDUSD=0.00012, CADJPY=0.022, CHFJPY=0.025, EURAUD=0.00022, EURCAD=0.00022, EURJPY=0.018, EURNZD=0.0003,
              EURUSD=0.0001, GBPAUD=0.00028, GBPJPY=0.025, GBPUSD=0.00013, NAS100=2.0, NZDJPY=0.022, US30=3.0, USDCAD=0.00016,
              USDJPY=0.012, XAGUSD=0.03, XAUUSD=0.3)                      # the script's own table (lines 28-50)
PROXY = dict(XAUUSD="GC_F", XAGUSD="SI_F", NAS100="NQ_F", US30="YM_F")
SYMS = list(SPREAD)
TFS = ["30m", "45m", "1h", "4h"]
EXPIRY = {"30m": 240, "45m": 160, "1h": 120, "4h": 60}
ATRLEN, K, RNGK, IMPK, NIMP, CSBUF, MINSPX, RR, STALE = 14, 6, 1.0, 1.0, 8, 0.1, 40.0, 2.0, 20


def authors_table():
    out = {}
    for m in re.finditer(r'"(\w+)\|(\w+)" => "([+-][\d.]+)R 2x, ([+-][\d.]+)R 3x, n=(\d+), (\w+), rank (\d+)/76"', open(PINE).read()):
        if m.group(1) in SPREAD:
            out[(m.group(1), m.group(2))] = dict(a2=float(m.group(3)), a3=float(m.group(4)), an=int(m.group(5)), arank=int(m.group(7)))
    return out


@njit(cache=True)
def pine_atr(h, l, c, n):
    N = len(c); a = np.full(N, np.nan)
    if N < n: return a
    s = 0.0
    for i in range(N):
        tr = h[i] - l[i] if i == 0 else max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        if i < n:
            s += tr
            if i == n - 1: a[i] = s / n
        else: a[i] = (a[i - 1] * (n - 1) + tr) / n
    return a


@njit(cache=True)
def bos_trend(c):
    """bosTrend() (147-159) on a close series."""
    N = len(c); st = np.zeros(N, np.int64); sH = np.nan; sL = np.nan; cur = 0
    for i in range(N):
        if i >= 4:
            p = c[i - 2]
            if p > c[i - 3] and p > c[i - 4] and p > c[i - 1] and p > c[i]: sH = p
            if p < c[i - 3] and p < c[i - 4] and p < c[i - 1] and p < c[i]: sL = p
        if sH == sH and c[i] > sH: cur = 1
        if sL == sL and c[i] < sL: cur = -1
        st[i] = cur
    return st


@njit(cache=True)
def score(h, l, c, f, arm, s, edge, risk, expiry):
    """stage-2 walk from the bar after the fill.  returns (exit_bar or -1 if data ends first, outcome 0=sl 1=tp 2=timeout, R gross)."""
    sl = edge - s * risk; tp = edge + s * RR * risk
    for b in range(f + 1, len(c)):
        if (s > 0 and l[b] <= sl) or (s < 0 and h[b] >= sl): return b, 0, -1.0
        if (s > 0 and h[b] >= tp) or (s < 0 and l[b] <= tp): return b, 1, RR
        if b - arm > expiry: return b, 2, (c[b] - edge) * s / risk
    return -1, -1, np.nan


@njit(cache=True)
def replay(h, l, c, a, trD, tr4, spread, expiry):
    N = len(c); rows = np.empty((N, 16)); m = 0; i = K + NIMP + ATRLEN + 1
    while i < N:
        # ---- scan (stage 0) on bar i
        armed = False; s = 0; hi = 0.0; lo = 0.0; at = 0.0; Lh = 0
        for L in range(1, NIMP + 1):
            e0 = i - L
            if e0 - K + 1 < 0: break
            hi = c[e0]; lo = c[e0]
            for j in range(e0 - K + 1, e0): hi = max(hi, c[j]); lo = min(lo, c[j])
            at = a[e0]
            if not (hi - lo <= RNGK * at): continue                 # na ATR -> false
            dead = False
            for j in range(1, L):
                if c[i - j] >= hi + IMPK * at or c[i - j] <= lo - IMPK * at: dead = True
            if dead: continue
            s = 1 if c[i] >= hi + IMPK * at else (-1 if c[i] <= lo - IMPK * at else 0)
            if s != 0 and trD[i] == s and tr4[i] == s:
                armed = True; Lh = L; break
        if not armed: i += 1; continue
        edge = hi if s > 0 else lo; base = lo if s > 0 else hi
        nat = abs(edge - (base - s * CSBUF * at)); risk = max(nat, MINSPX * spread)
        # ---- stage 1: limit live on bars i+1 .. i+STALE
        f = -1; b = i + 1
        while b < N:
            if (s > 0 and l[b] <= edge) or (s < 0 and h[b] >= edge): f = b; break
            if b - i >= STALE: break
            b += 1
        if b >= N: break                                            # data ended with the limit still pending
        if f < 0: i = b + 1; continue                               # stale: stage 0 again from the next bar
        x, oc, R = score(h, l, c, f, i, s, edge, risk, expiry)
        fx, foc, fR = score(h, l, c, f, i, -s, edge, risk, expiry)  # flipped control: same fill, opposite side
        sl = edge - s * risk; fsl = edge + s * risk
        fb = 1.0 if ((s > 0 and l[f] <= sl) or (s < 0 and h[f] >= sl)) else 0.0
        ffb = 1.0 if ((s > 0 and h[f] >= fsl) or (s < 0 and l[f] <= fsl)) else 0.0
        if x < 0: break                                             # still open at the end of the data: dropped
        rows[m, 0] = i; rows[m, 1] = f; rows[m, 2] = x; rows[m, 3] = s; rows[m, 4] = edge; rows[m, 5] = risk; rows[m, 6] = oc
        rows[m, 7] = R; rows[m, 8] = fb; rows[m, 9] = foc; rows[m, 10] = fR; rows[m, 11] = ffb; rows[m, 12] = Lh; rows[m, 13] = at
        rows[m, 14] = nat; rows[m, 15] = fx; m += 1
        i = x + 1
    return rows[:m]


def ny_local(t):
    """naive New York wall-clock seconds for UTC epoch seconds."""
    loc = pd.to_datetime(np.asarray(t), unit="s", utc=True).tz_convert("America/New_York").tz_localize(None)
    return (loc - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")


def bucket_ids(t, conv):
    """(day id, 4h id) for bar-open times t."""
    t = np.asarray(t, np.int64)
    if conv == "utc": return t // 86400, t // 14400
    x = np.asarray(ny_local(t), np.int64) - 17 * 3600
    return x // 86400, x // 14400


def htf_states(sym, conv):
    """bosTrend state per completed daily / 4H bucket, built from the 1h file."""
    d = lab.load(sym, "1h"); dk, hk = bucket_ids(d.t.values, conv); out = []
    for key in (dk, hk):
        g = d.assign(g=key).groupby("g").c.last()
        out.append((g.index.values.astype(np.int64), bos_trend(g.values.astype(float))))
    return out


def prev_closed(ids, st, key):
    """state of the last bucket with id < key  ==  request.security(..., expr[1], lookahead_on)."""
    idx = np.searchsorted(ids, key, "left") - 1
    return np.where(idx >= 0, st[np.clip(idx, 0, len(st) - 1)], 0).astype(np.int64)


def chart(sym, tf, conv):
    y = PROXY.get(sym, sym)
    if tf != "4h": return lab.load(y, tf)
    d = lab.load(y, "1h"); _, hk = bucket_ids(d.t.values, conv)
    return d.assign(g=hk).groupby("g").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index(drop=True)


def run(sym, tf, conv="ny", want_bars=False):
    d = chart(sym, tf, conv); (di, ds), (hi_, hs) = htf_states(PROXY.get(sym, sym), conv)
    t = d.t.values.astype(np.int64); h, l, c = (d[k].values.astype(float) for k in "hlc")
    dk, hk = bucket_ids(t, conv); trD = prev_closed(di, ds, dk); tr4 = prev_closed(hi_, hs, hk)
    a = pine_atr(h, l, c, ATRLEN); r = replay(h, l, c, a, trD, tr4, SPREAD[sym], EXPIRY[tf])
    df = pd.DataFrame(r, columns=["arm", "fill", "exit", "side", "edge", "risk", "oc", "R", "fb_stop", "flip_oc", "flip_R", "flip_fb", "L", "atr",
                                  "nat_risk", "flip_exit"])
    for k in ("arm", "fill", "exit", "side", "oc", "flip_oc", "L", "flip_exit"): df[k] = df[k].astype(int)
    df.insert(0, "sym", sym); df.insert(1, "tf", tf); df.insert(2, "conv", conv)
    df["t_arm"] = t[df.arm.values]; df["t_fill"] = t[df.fill.values]; df["t_exit"] = t[df.exit.values]
    df["sp_R"] = SPREAD[sym] / df.risk                               # one table spread in R
    df["floor"] = (df.nat_risk < MINSPX * SPREAD[sym]).astype(int)    # the 40x-spread floor set the stop
    df["R_fb"] = np.where(df.fb_stop > 0, -1.0, df.R)
    df["flip_R_fb"] = np.where(df.flip_fb > 0, -1.0, df.flip_R)
    df["nbars"] = len(d); df["span_y"] = (t[-1] - t[0]) / 86400 / 365.25
    return (df, d.assign(a=a, trD=trD, tr4=tr4)) if want_bars else df


if __name__ == "__main__":
    fr = []
    for conv in ("ny", "utc"):
        for tf in TFS:
            n = 0
            for sym in SYMS:
                r = run(sym, tf, conv); fr.append(r); n += len(r)
            print(conv, tf, n, flush=True)
    df = pd.concat(fr, ignore_index=True); df.to_parquet("data/lb2_trades.parquet"); print(len(df), "-> data/lb2_trades.parquet")
