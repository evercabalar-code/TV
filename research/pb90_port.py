#!/usr/bin/env python3
"""pb90_port.py - Python port of the LIVE layer of reference/points_boxes_v90.pine (lines 1481-2086, "live_scan v23.2" mirror).

Ported 1:1 from the Pine text:
  * P3 detector (Pine 1556-1590 / lvP3Pack 1593-1628): ta.pivothigh/ta.pivotlow with hsN = 2 bars each side, alternating
    swing list (max 8), "birth" re-evaluated on EVERY bar that confirms a pivot, direction = -type of swing 1, stop = swing 3.
  * 1H P3 path (1836-2022): entry = close of the confirm bar, stop = p3, target = lvPlanTgt / lvPwTgt, room, room minimum,
    no-entry-past (STALE) line with the script's rounding, every BLOCK / log-only rule, the v2.21 MINSTOP bypass.
  * 2H / 4H books (lvHtfOne 2025-2083): entry = open of the first 1H bar of the next HTF bar, stop = HTF p3, floors, room.
  * 8H books (NAS100, EURJPY): NOT in the Pine code ("SCANNER-ONLY"); ported from the header comment lines 17-18 only.
  * 15m / 30m path of the same code (LTF slice cut, LTF hour cut, v12 override) - used for a 60-day appendix only.
Constants: floors / MINSTOP / room minimums / whitelist are the Pine's own. SPREAD is derived from the Pine's own
"floor = N x spread" comments (see SPREAD below); lab.py spreads are NOT used except GBPCHF (no Pine constant, never qualifies).
No look-ahead: a pivot is known 2 bars after it; HTF values come from HTF bars already closed at the chart bar's close.
"""
import numpy as np, pandas as pd
from numba import njit
from lab import load

HSN = 2                                   # Pine line 123: hsN default
TFSEC = {"15m": 900, "30m": 1800, "1h": 3600}
SRC = dict(XAUUSD="GC_F", XAGUSD="SI_F", NAS100="NQ_F", US30="YM_F")          # Yahoo futures stand in for spot / CFD
FX28 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURNZD", "EURCAD",
        "GBPJPY", "GBPCHF", "GBPAUD", "GBPNZD", "GBPCAD", "AUDJPY", "AUDNZD", "AUDCAD", "AUDCHF", "NZDJPY", "NZDCAD", "NZDCHF", "CADJPY",
        "CADCHF", "CHFJPY"]
SYMS = FX28 + ["XAUUSD", "XAGUSD", "NAS100", "US30"]

# ---- Pine constants (lines 1516-1554)
LV_MIN = dict(GBPJPY=0.50, EURAUD=0.0050, XAGUSD=0.60, GBPCAD=0.0060, GBPNZD=0.0078)
LV_FLOOR = dict(EURUSD=0.002, AUDUSD=0.0024, NZDUSD=0.0032, USDCAD=0.0032, USDCHF=0.003, EURCHF=0.0036, EURNZD=0.006, EURCAD=0.0044,
                AUDCAD=0.004, AUDNZD=0.005, AUDCHF=0.004, NZDCAD=0.0052, NZDCHF=0.0052, CADCHF=0.0044, GBPUSD=0.00325, GBPAUD=0.0056,
                EURGBP=0.0028, USDJPY=0.12, EURJPY=0.27, AUDJPY=0.18, NZDJPY=0.44, CHFJPY=0.5, CADJPY=0.44, XAUUSD=3.0, GBPJPY=0.375,
                EURAUD=0.0050, XAGUSD=0.45, GBPCAD=0.0060, GBPNZD=0.0078)
LV_WL = set("XAUUSD|XAGUSD|GBPCAD|EURCHF|EURUSD|GBPUSD|USDJPY|AUDUSD|NZDUSD|USDCAD|USDCHF|EURJPY|GBPJPY|EURGBP|EURAUD|GBPAUD|AUDJPY|NZDJPY|CADJPY|CHFJPY|AUDCAD|EURNZD|GBPNZD|NZDCAD|NZDCHF|NAS100|US30".split("|"))
# ---- the script's spread, backed out of its own "floor = N x spread" comments (N in the comment next to each floor):
#   20x unless the Pine says otherwise: GBPUSD 25x, USDJPY 10x, EURJPY 15x, AUDJPY 10x, GBPJPY 15x, XAGUSD 15x, XAUUSD 10x=3.0,
#   NAS100 8H "10x=34.5pt" (header v80), EURJPY 8H "5x=0.09" (same 0.018), XAU 2H "20x=6.0" (same 0.30), AUDJPY 4H "20x=0.36" (same 0.018).
#   US30 has no floor anywhere in the Pine -> 3.0 pt ASSUMED (lab.py YM cost). GBPCHF has no Pine constant -> lab.py 2.0 pips (never qualifies).
SPREAD = dict(EURUSD=0.0001, AUDUSD=0.00012, NZDUSD=0.00016, USDCAD=0.00016, USDCHF=0.00015, EURCHF=0.00018, EURNZD=0.0003, EURCAD=0.00022,
              AUDCAD=0.0002, AUDNZD=0.00025, AUDCHF=0.0002, NZDCAD=0.00026, NZDCHF=0.00026, CADCHF=0.00022, GBPUSD=0.00013, GBPAUD=0.00028,
              EURGBP=0.00014, USDJPY=0.012, EURJPY=0.018, AUDJPY=0.018, NZDJPY=0.022, CHFJPY=0.025, CADJPY=0.022, XAUUSD=0.30,
              GBPJPY=0.025, EURAUD=0.00025, XAGUSD=0.03, GBPCAD=0.0003, GBPNZD=0.00039, NAS100=3.45, US30=3.0, GBPCHF=0.0002)
LOG1H = {"EURUSD", "EURJPY", "GBPAUD", "GBPJPY", "USDJPY", "AUDJPY", "CADJPY", "USDCAD", "EURAUD", "NZDJPY", "CHFJPY"}
ROOM_MIN = dict(AUDUSD=1.5, USDJPY=2.5, GBPJPY=2.5, EURJPY=2.5, AUDJPY=1.5, GBPUSD=0.75, GBPAUD=1.25, XAGUSD=2.0, CADJPY=1.0)
IDX = {"NAS100", "US30"}


# ------------------------------------------------------------------ P3 detector
@njit(cache=True)
def p3_detect(h, l, n, tie):
    """Pine 1556-1590. tie=0: ta.pivothigh as commonly documented (right side strictly lower, left side lower-or-equal);
    tie=1: strict on both sides (sensitivity only). Returns birth[i], dir[i], p3[i] for the bar i that CONFIRMS the pivot (pivot bar = i-n)."""
    N = len(h); birth = np.zeros(N, np.bool_); dr = np.zeros(N, np.int64); p3 = np.full(N, np.nan)
    ty = np.zeros(8, np.int64); pp = np.zeros(8); m = 0
    for i in range(2 * n, N):
        j = i - n; isH = True; isL = True
        for q in range(j - n, j + n + 1):
            if q == j: continue
            if q > j or tie == 1:
                if h[q] >= h[j]: isH = False
                if l[q] <= l[j]: isL = False
            else:
                if h[q] > h[j]: isH = False
                if l[q] < l[j]: isL = False
        nw = False
        for side in range(2):
            if side == 0:
                if not isH: continue
                p = h[j]; t = 1
            else:
                if not isL: continue
                p = l[j]; t = -1
            nw = True
            if m > 0 and ty[m - 1] == t:
                if (t == 1 and p > pp[m - 1]) or (t == -1 and p < pp[m - 1]): pp[m - 1] = p
            else:
                if m == 8:
                    for q in range(7): ty[q] = ty[q + 1]; pp[q] = pp[q + 1]
                    m = 7
                ty[m] = t; pp[m] = p; m += 1
        if nw and m >= 3:
            k = m - 3; t0 = ty[k]; q1 = pp[k]; q3 = pp[k + 2]
            if k >= 2:
                q0 = pp[k - 2]
                turn = (q1 > q0) if t0 == 1 else (q1 < q0)
                if turn and ty[k + 1] == -t0 and ty[k + 2] == t0 and ((q3 < q1) if t0 == 1 else (q3 > q1)):
                    birth[i] = True; dr[i] = -t0; p3[i] = q3
    return birth, dr, p3


# ------------------------------------------------------------------ helpers
def pine_ema(x, n):
    """ta.ema: seeded with the SMA of the first n values."""
    x = np.asarray(x, float); e = np.full(len(x), np.nan)
    if len(x) < n: return e
    e[n - 1] = x[:n].mean(); a = 2.0 / (n + 1)
    for i in range(n, len(x)): e[i] = a * x[i] + (1 - a) * e[i - 1]
    return e

def sma_tr(h, l, c, n=14):
    """ta.sma(ta.tr(true), 14): first bar's true range = high - low."""
    pc = np.roll(c, 1); tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))); tr[0] = h[0] - l[0]
    return pd.Series(tr).rolling(n).mean().values

def nep_round(sym, x):
    """lvNepR (Pine 1727): 2 dp metals / indices, 3 dp JPY, else 5 dp; math.round = half away from zero."""
    d = 2 if sym in ("XAUUSD", "XAGUSD", "US30", "NAS100") else 3 if "JPY" in sym else 5
    return np.floor(x * 10 ** d + 0.5) / 10 ** d

def clock(t):
    """New York / Los Angeles wall-clock fields for UTC epoch seconds t."""
    ts = pd.to_datetime(pd.Series(t), unit="s", utc=True)
    ny = ts.dt.tz_convert("America/New_York"); la = ts.dt.tz_convert("America/Los_Angeles")
    nyn = (ny.dt.tz_localize(None).astype("datetime64[s]").astype("int64")).values       # NY wall clock as naive epoch seconds
    return nyn, ny.dt.hour.values, ny.dt.minute.values, (ny.dt.dayofweek.values + 1) % 7 + 1, la.dt.hour.values, (la.dt.dayofweek.values + 1) % 7 + 1
    # dayofweek in Pine numbering: Sunday=1 ... Friday=6, Saturday=7


def load_tv(src, tf):
    """lab.load, minus bars that a TradingView FX chart does not have: Yahoo carries a stub bar opening at Friday 17:00 New York (and a few
    weekend bars). With the 17:00 NY day roll they would form a fake one-bar 'Saturday' that becomes Monday's prior day and pollutes the
    daily ATR / EMA. Bars whose (New York time + 7h) falls on Saturday or Sunday are dropped. Data cleaning only; no rule is touched."""
    d = load(src, tf); nyn = clock(d.t.values.astype(np.int64))[0]
    dow = pd.to_datetime(pd.Series(nyn + 7 * 3600), unit="s").dt.dayofweek.values
    return d[dow < 5].reset_index(drop=True)


class Sym:
    """All per-bar inputs the live layer needs for one symbol on one chart timeframe (1h, 30m or 15m)."""
    def __init__(self, sym, tf="1h", tie=0):
        self.sym, self.tf, self.tie = sym, tf, tie; self.dur = TFSEC[tf]
        src = SRC.get(sym, sym)
        d = load_tv(src, tf); self.d = d
        self.t = d.t.values.astype(np.int64); self.o = d.o.values.astype(float); self.h = d.h.values.astype(float)
        self.l = d.l.values.astype(float); self.c = d.c.values.astype(float); N = len(d); self.N = N
        b = d if tf == "1h" else load_tv(src, "1h"); self.b = b            # 1H base for 4H / daily context
        self.nyn, self.nyh, self.nym, _, _, _ = clock(self.t)
        _, self.c_nyh, _, self.c_nydow, self.c_lah, self.c_ladow = clock(self.t + self.dur)   # fields of time_close
        _, _, _, _, _, self.o_ladow = clock(self.t)                                           # fields of time (bar open)
        # ---- prior week / prior day on chart bars (Pine 1635-1678), week and day roll at 17:00 New York
        sh = self.nyn + 7 * 3600; day = sh // 86400                    # NY date of (time + 7h)
        dow = (pd.to_datetime(pd.Series(sh), unit="s").dt.dayofweek.values + 1) % 7 + 1
        wk = day - (dow + 5) % 7
        self.daykey = day
        pwH = np.full(N, np.nan); pwL = pwH.copy(); pdH = pwH.copy(); pdL = pwH.copy()
        ck = None; wH = wL = np.nan; cpH = cpL = np.nan; cd = None; dH = dL = np.nan; cdH = cdL = np.nan
        for i in range(N):
            if ck is None or wk[i] != ck:
                if ck is not None: cpH, cpL = wH, wL
                ck = wk[i]; wH = self.h[i]; wL = self.l[i]
            else:
                wH = max(wH, self.h[i]); wL = min(wL, self.l[i])
            if cd is None or day[i] != cd:
                if cd is not None: cdH, cdL = dH, dL
                cd = day[i]; dH = self.h[i]; dL = self.l[i]
            else:
                dH = max(dH, self.h[i]); dL = min(dL, self.l[i])
            pwH[i], pwL[i], pdH[i], pdL[i] = cpH, cpL, cdH, cdL
        self.pwH, self.pwL, self.pdH, self.pdL = pwH, pwL, pdH, pdL
        # ---- daily bars (17:00 NY roll) built from 1H: prior-day move vs 0.3 x ATR14(SMA TR) (Pine 1694-1695), daily EMA50 (8H EURJPY)
        bn = clock(b.t.values.astype(np.int64))[0]; bday = (bn + 7 * 3600) // 86400
        g = pd.DataFrame(dict(k=bday, o=b.o.values, h=b.h.values, l=b.l.values, c=b.c.values)).groupby("k").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
        datr = sma_tr(g.h.values, g.l.values, g.c.values); dmv = g.c.values - g.o.values; dema = pine_ema(g.c.values, 50)
        pos = np.searchsorted(g.index.values, day) - 1                 # index of the last CLOSED day for each chart bar
        ok = pos >= 0; pp_ = np.clip(pos, 0, None)
        a1 = np.where(ok, datr[pp_], np.nan); m1 = np.where(ok, dmv[pp_], np.nan)
        self.pdDirT = np.where(np.isnan(a1), 0, np.where(np.abs(m1) < 0.3 * a1, 0, np.where(m1 > 0, 1, -1)))
        self.dC = np.where(ok, g.c.values[pp_], np.nan); self.dE50 = np.where(ok, dema[pp_], np.nan)
        # ---- 4H close / EMA20 / EMA50 of CLOSED 4H bars (Pine 1686-1692), 4H bars on the 17:00 NY grid
        k4 = (bn - 17 * 3600) // 14400
        g4 = pd.DataFrame(dict(k=k4, c=b.c.values)).groupby("k").agg(c=("c", "last"))
        e20 = pine_ema(g4.c.values, 20); e50 = pine_ema(g4.c.values, 50); ends = (g4.index.values + 1) * 14400 + 17 * 3600
        p4 = np.searchsorted(ends, self.nyn + self.dur, "right") - 1; ok4 = p4 >= 0; p4 = np.clip(p4, 0, None)
        self.tr4C = np.where(ok4, g4.c.values[p4], np.nan); self.tr4E = np.where(ok4, e20[p4], np.nan); self.tr4E50 = np.where(ok4, e50[p4], np.nan)
        # ---- chart ATR14 (SMA of true range) and its 500-bar percentile (Pine 1698, 1899-1905)
        self.a14 = sma_tr(self.h, self.l, self.c)
        self.birth, self.dir, self.p3 = p3_detect(self.h, self.l, HSN, tie)

    def pct500(self, i):
        if i + 1 < 100 or np.isnan(self.a14[i]): return np.nan
        w = min(500, i + 1); x = self.a14[i - w + 1:i + 1]
        return np.sum(x <= self.a14[i]) / float(w)

    # ---------------------------------------------------------------- targets (Pine 1733-1795)
    def pw_tgt(self, i, buy, ent, sg, risk):
        if self.sym in IDX: return ent + sg * 1.5 * risk
        best = self._near(self.pwH[i], self.pwL[i], buy, ent)
        return ent + sg * 2.0 * risk if np.isnan(best) else best

    @staticmethod
    def _near(hi, lo, buy, ent):
        best = np.nan
        if not np.isnan(hi) and (hi > ent if buy else hi < ent): best = hi
        if not np.isnan(lo) and (lo > ent if buy else lo < ent):
            best = lo if np.isnan(best) else (min(best, lo) if buy else max(best, lo))
        return best

    def plan_tgt(self, i, buy, ent, sg, risk):
        s = self.sym
        if s == "EURNZD":
            b = self._near(self.pdH[i], self.pdL[i], buy, ent); return ent + sg * 3.0 * risk if np.isnan(b) else b
        if s == "EURAUD":
            b = self._near(self.pdH[i], self.pdL[i], buy, ent)
            if not np.isnan(b) and risk > 0 and sg * (b - ent) / risk >= 1.5: return b
            w = self._near(self.pwH[i], self.pwL[i], buy, ent)
            return w if (not np.isnan(w) and risk > 0 and sg * (w - ent) / risk >= 1.5) else ent + sg * 3.0 * risk
        if s == "EURUSD":
            b = self._near(self.pdH[i], self.pdL[i], buy, ent); return ent + sg * 1.5 * risk if np.isnan(b) else b
        if s == "XAUUSD": return ent + sg * 6.0 * risk
        if s == "XAGUSD": return ent + sg * 3.0 * risk
        if s == "GBPAUD":
            b = self._near(self.pdH[i], self.pdL[i], buy, ent); return ent + sg * 2.0 * risk if np.isnan(b) else b
        return self.pw_tgt(i, buy, ent, sg, risk)

    # ---------------------------------------------------------------- chart-timeframe P3 path (Pine 1836-2022)
    def chart_signal(self, i):
        s, tf = self.sym, self.tf; is1h = tf == "1h"; isltf = tf in ("15m", "30m"); is15 = tf == "15m"; is30 = tf == "30m"
        buy = self.dir[i] == 1; sg = 1.0 if buy else -1.0
        ent = self.c[i]; stp = self.p3[i]; risk = abs(ent - stp)
        okside = risk > 0 and sg * (ent - stp) > 0
        tgt = self.plan_tgt(i, buy, ent, sg, risk)
        room = sg * (tgt - ent) / risk if okside else np.nan
        ovr = is15 and not buy and s in ("GBPUSD", "EURUSD", "EURJPY", "GBPJPY")
        room_min = 1.0 if ovr else ROOM_MIN.get(s, 1.0)
        rmg = max(1.0, room_min)
        nep = nep_round(s, (tgt + rmg * stp) / (1.0 + rmg)) if okside and not np.isnan(tgt) else np.nan
        log1h = is1h and s in LOG1H
        logchf = is1h and buy and s in ("EURCHF", "NZDCHF")
        ltfcut = isltf and not ovr and ((is30 and s == "EURUSD") or (is30 and not buy and s == "AUDUSD") or (not buy and s == "USDJPY") or
                                        (is15 and not buy and s == "AUDJPY") or (buy and s == "GBPAUD") or (is30 and buy and s == "USDCAD") or
                                        (is30 and buy and s == "EURNZD") or (is15 and buy and s == "EURAUD") or (is30 and s == "USDCHF") or
                                        (is15 and not buy and s == "CHFJPY"))
        fh = self.c_nyh[i]
        ltfhour = isltf and not ovr and not (s == "XAUUSD" and is15) and (fh == 11 or 14 <= fh <= 18)
        why = []
        if ltfcut: why.append("LTF slice cut")
        elif ltfhour: why.append("LTF_HOUR_CUT")
        elif not is1h and not ovr and not isltf: why.append("not 1H")
        room_bad = np.isnan(room) or room < 1.0
        a = self.a14[i]
        if not why:
            if np.isnan(room): why.append("room n/a")
            elif room < room_min: why.append("room<min")
            if s in ("XAUUSD", "GBPCAD", "GBPNZD") and not np.isnan(self.tr4E[i]) and not np.isnan(self.tr4C[i]):
                up = (self.tr4C[i] > self.tr4E50[i]) if s == "XAUUSD" else (self.tr4C[i] > self.tr4E[i])
                if bool(up) != buy: why.append("CT 4H")
            pdt = self.pdDirT[i]
            if s == "XAUUSD" and not (pdt != 0 and ((buy and pdt > 0) or (not buy and pdt < 0))): why.append("XAU PD not with")
            if s in IDX:
                if not np.isnan(room) and room > 4.0: why.append("IDX tgt>4R")
                rng = self.h[i] - self.l[i]; wick = (self.h[i] - self.c[i]) if buy else (self.c[i] - self.l[i])
                if rng > 0 and wick / rng > 0.50: why.append("IDX wick>50%")
            if s == "AUDUSD":
                audpd = pdt != 0 and ((buy and pdt < 0) or (not buy and pdt > 0))
                audatr = (not np.isnan(a)) and a > 0 and risk / a > 3.0
                if audpd or audatr: why.append("AUDUSD PD/ATR")
            if s == "GBPUSD" and is1h and not np.isnan(a) and a > 0 and risk / a < 0.75: why.append("GBPUSD stop<0.75ATR")
            if s in ("EURNZD", "GBPNZD", "NZDUSD") and is1h and not np.isnan(a) and a > 0 and risk / a < 1.0: why.append("ATR_STOP<1.0")
            if s == "NZDUSD" and is1h:
                if 12 <= fh <= 16 or self.c_nydow[i] == 6: why.append("NZDUSD1H_TIME")
        byp = False
        if (not isltf) and is1h and why and s in LV_MIN and risk >= LV_MIN[s] and not (s == "EURAUD" and room_bad):
            why = []; byp = True
        if not why:
            ld, lh = self.c_ladow[i], self.c_lah[i]
            if log1h: why.append("log-only 1H book")
            elif ovr: why.append("log-only 15m override sell")
            elif logchf: why.append("log-only CHF 1H buy")
            elif s not in LV_WL: why.append("not whitelisted")
            elif s in LV_FLOOR and risk < LV_FLOOR[s]: why.append("stop floor")
            elif s == "GBPJPY":
                if ld == 6: why.append("GBPJPY Friday")
            elif s in ("GBPCAD", "GBPNZD"):
                if 5 <= lh <= 13 or ld == 6: why.append("GBP NY/Fri")
            elif s == "USDJPY":
                if ld < 2 or ld > 5: why.append("USDJPY not Mon-Thu")
            elif s in ("EURJPY", "AUDJPY") and not ovr:
                if ld < 2 or ld > 5: why.append(s + " not Mon-Thu")
            elif s == "GBPUSD" and not ovr:
                if ld < 3 or ld > 5: why.append("GBPUSD not Tue-Thu")
            elif s == "GBPAUD":
                if ld < 2 or ld > 5 or not (3 <= fh < 17): why.append("GBPAUD Lon+NY Mon-Thu")
            elif s == "XAGUSD":
                if not (3 <= fh < 17): why.append("XAG not Lon+NY")
            elif s == "CADJPY":
                if ld < 3 or ld > 5: why.append("CADJPY not Tue-Thu")
        if not why and not np.isnan(nep) and ((buy and ent > nep) or (not buy and ent < nep)): why.append("STALE past no-entry line")
        return dict(sym=s, book=tf, i=i, fill=i + 1, t=int(self.t[i] + self.dur), side=int(sg), ent=ent, stp=stp, tgt=tgt, risk=risk,
                    room=room, okside=bool(okside), qual=len(why) == 0, why=why[0] if why else "", why_all=", ".join(why), byp=byp)

    # ---------------------------------------------------------------- HTF books (Pine lvHtfOne 2025-2083; 8H from header 17-18)
    def htf_signals(self, hours, min_room, fl, log_only, fixed_r=None, extra=None, name=None):
        """hours-H bars on the 17:00 New York grid, built from 1H. Signal on the first 1H bar of a new HTF bar when the HTF bar that just
        closed gave a P3 birth (request.security lookahead_off as it behaves on history). Entry = that 1H bar's open."""
        assert self.tf == "1h"
        s = self.sym; name = name or f"{hours}H"
        key = (self.nyn - 17 * 3600) // (hours * 3600)
        gi = np.concatenate([[0], np.cumsum(key[1:] != key[:-1])])
        g = pd.DataFrame(dict(g=gi, h=self.h, l=self.l)).groupby("g").agg(h=("h", "max"), l=("l", "min"))
        bh, dh, ph = p3_detect(g.h.values, g.l.values, HSN, self.tie)
        out = []
        for i in range(1, self.N):
            if gi[i] == gi[i - 1]: continue
            pg = gi[i] - 1
            if not bh[pg] or dh[pg] == 0 or np.isnan(ph[pg]): continue
            buy = dh[pg] == 1; sg = 1.0 if buy else -1.0
            ent = self.o[i]; stp = ph[pg]; risk = sg * (ent - stp); why = []
            if not risk > 0: why.append(name + " price through p3")
            elif fl is not None and risk < fl: why.append(name + " stop floor")
            tgt = np.nan; room = np.nan
            if not why:
                tgt = ent + sg * fixed_r * risk if fixed_r else self.pw_tgt(i, buy, ent, sg, risk)
                room = sg * (tgt - ent) / risk
                if np.isnan(room) or room < min_room: why.append(name + " room<min")
            if not why and log_only: why.append("log-only " + name + " book")
            if not why and s == "XAUUSD" and name == "2H" and self.o_ladow[i] == 6: why.append("XAU 2H PT-Friday")
            if not why and extra is not None:
                w = extra(self, i, buy)
                if w: why.append(w)
            rmg = max(1.0, min_room)
            nep = nep_round(s, (tgt + rmg * stp) / (1.0 + rmg)) if (risk > 0 and not np.isnan(tgt)) else np.nan
            if not why and not np.isnan(nep) and ((buy and ent > nep) or (not buy and ent < nep)): why.append("STALE past no-entry line")
            if np.isnan(tgt) and risk > 0:                       # blocked before a target was set: fill it in so the blocked row can be replayed
                tgt = ent + sg * fixed_r * risk if fixed_r else self.pw_tgt(i, buy, ent, sg, risk); room = sg * (tgt - ent) / risk
            out.append(dict(sym=s, book=name, i=i, fill=i, t=int(self.t[i]), side=int(sg), ent=ent, stp=stp, tgt=tgt, risk=abs(risk), room=room,
                            okside=bool(risk > 0), qual=len(why) == 0, why=why[0] if why else "", why_all=", ".join(why), byp=False))
        return out


# 8H scanner-only books, header lines 17-18. vol_mode: "block" = ATR percentile < 0.40 blocks (as the XAU gate at Pine 1899-1907 is written),
# "require" = the other reading of "1H ATR14 pct500 < 0.40" (book needs low vol).
def nas8h_extra(vol_mode):
    def f(S, i, buy):
        p = S.pct500(i - 1)                                   # last closed 1H bar before the fill
        if not np.isnan(p):
            if vol_mode == "block" and p < 0.40: return "NAS 8H low-vol"
            if vol_mode == "require" and not p < 0.40: return "NAS 8H not low-vol"
        pdt = S.pdDirT[i]
        if (buy and pdt < 0) or (not buy and pdt > 0): return "NAS 8H prior day against"
        return ""
    return f

def eurjpy8h_extra(S, i, buy):
    c, e = S.dC[i], S.dE50[i]
    if np.isnan(c) or np.isnan(e): return "EURJPY 8H daily EMA50 n/a"
    if (buy and c < e) or (not buy and c > e): return "EURJPY 8H vs daily EMA50"
    return ""


def signals(sym, tf="1h", tie=0, vol_mode="block"):
    """Every P3 signal the live layer would label on `sym`, qualified or blocked, as a list of dicts. Also returns the Sym."""
    S = Sym(sym, tf, tie)
    rows = [S.chart_signal(i) for i in np.flatnonzero(S.birth)]
    if tf == "1h":
        fl = LV_FLOOR.get(sym)
        if sym in ("EURUSD", "AUDJPY"):                       # lvH4Ok
            rows += S.htf_signals(4, 1.0, 0.36 if sym == "AUDJPY" else fl, sym == "EURUSD")
        if sym in ("EURUSD", "XAUUSD", "GBPCAD"):             # lvH2Ok
            rows += S.htf_signals(2, 1.5 if sym == "EURUSD" else 2.0 if sym == "XAUUSD" else 1.0, 6.0 if sym == "XAUUSD" else fl, sym == "EURUSD")
        if sym == "NAS100": rows += S.htf_signals(8, 1.0, 34.5, False, fixed_r=6.0, extra=nas8h_extra(vol_mode))
        if sym == "EURJPY": rows += S.htf_signals(8, 1.0, 0.09, False, fixed_r=5.0, extra=eurjpy8h_extra)
    return S, rows


if __name__ == "__main__":
    for s in ["GBPUSD", "XAUUSD", "NAS100"]:
        S, r = signals(s); r = pd.DataFrame(r)
        print(s, len(r), "signals", int(r.qual.sum()), "qualified"); print(r.groupby(["book", "why"]).size().to_string())
