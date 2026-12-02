#!/usr/bin/env python3
"""live_scan_v29.py - v28 with ONE coherent stop rule (2026-12-02). Changes vs v28, nothing else touched:
  1. STOP = beyond the ORIGIN level by --stop_base_atr (0.5) x ATR14 of the BIAS timeframe. v28 used the entry candle's wick + 0.1 ATR of the
     ENTRY timeframe (median 3-9x spread) and then demanded >= 40x spread, which rejected 98-99% of triggers (research/report6.txt).
  2. --min_stop_spread default 40 -> 20, the same threshold as --max_spread_pct 0.05 (one rule, stated twice, no longer two different rules).
  3. Rows land in v29_out/ and use v29_live_lanes.txt so v28 output is left alone.
  Replay on 32 instruments: 4h-15m goes from 0.3 to about 5 qualifying triggers a week; expectancy is about break-even, not positive.
--- v28 docstring follows ---
live_scan_v28.py - ORIGIN-BASE failed-sweep scanner (Sentinel, 2026-12-01 PM). NOT production, never places orders, read-only (public Yahoo data only).
Same CSV contract / account caps / lot sizing / lanes mechanism as live_scan_v27.py (v27 is untouched and imported for shared helpers).
Rules: see livescan/v28_rules.md. Short form:
  ORIGIN  = a confirmed 2/2 swing low (long) / high (short) that ORIGINATED an impulse: within 20 bars the market closes beyond the PRIOR swing high (low)
            (break of structure) with a run >= impulse_atr (default 2.0) x ATR14 away from the origin, and no close back through the origin first.
            Trend-side check: long origin is a HIGHER LOW vs the prior swing low; short origin a LOWER HIGH vs the prior swing high.
  FIRST RETURN = the first bar AFTER the structure break whose range reaches the origin zone [level, level +/- 0.25 ATR]. If it CLOSES through the level the
            origin is swept -> dead, no trade. If it wicks in and closes back on the right side -> SIGNAL at that bar's close (market), impulse direction only.
  STOP    = beyond that probe candle's wick + 0.1 ATR. TARGET = 2R. Cost gate: spread > 5% of stop -> skip.
  NO MID-RANGE: entry must sit in the outer 20% of the last 100 bars' range (longs <=0.2, shorts >=0.8). No entry once the first return has passed (stale).
  HTF filter (--htf_struct bos|strict|off): Daily AND 4H last-BOS direction (bos) / HH-HL vs LH-LL swing structure (strict) must agree with the trade side.
OUTPUT livescan/v28_out/latest.csv (v27 column contract). qualified=1 only for lanes in v28_live_lanes.txt (empty = log-only).
"""
from __future__ import annotations
import argparse, csv, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live_scan_v27 as V   # shared helpers only
import live_scan_v2 as L

VER = "live_scan v29.0 ORIGIN-BASE FAILED-SWEEP, level-sized stop (log-only; 2026-12-02)"
OUTDIR = HERE / "v29_out"; OUTCSV = OUTDIR / "latest.csv"; LANES = HERE / "v29_live_lanes.txt"
STOP_BASE_ATR = 0.5   # stop sits this many bias-timeframe ATR beyond the origin level
COLS = V.COLS; PT = V.PT; TFMIN = V.TFMIN
BUF = 0.1; MAXB = 20; STOP_FLOOR_ATR = 0.0   # default OFF: stop = beyond the manipulation wick +0.1 ATR with a 3x-SPREAD floor only (Replay); NO v27 min_stop_atr 2.0 rule
VALID_BARS = 2        # trigger-close market entry; for the next 2 LTF bars the same entry stays valid as a LIMIT at the trigger close (unless SL touched or price already > 1R away)
WIN = {"30m": 96, "1h": 48, "4h": 24}      # bars allowed between arming and first return (same as the backtest)


def pivots2(h, l):
    """strict 2/2 fractal arrays (same as td_engine.pivots); pivot j is KNOWN at the close of bar j+2."""
    n = len(h); ph = np.zeros(n, bool); pl = np.zeros(n, bool)
    for j in range(2, n - 2):
        w = [m for m in range(j - 2, j + 3) if m != j]
        ph[j] = all(h[m] < h[j] for m in w); pl[j] = all(l[m] > l[j] for m in w)
    return ph, pl


def origins(o, h, l, c, a, ph, pl, M=2.0, maxb=MAXB, hl=True, cnt=None):
    """list of (side, pivot_idx, level, arm_idx, atr_at_pivot). arm_idx = max(break bar, pivot+2).
    cnt (dict) gets stage counts: pivots (swings with a prior opposite swing), hl_pass, impulse (run >= M ATR, no close through origin), bos (= base: also closed beyond prior swing)."""
    n = len(c); out = []; lastPH = lastPL = np.nan
    C = cnt if cnt is not None else {}
    for k_ in ("pivots", "hl_pass", "impulse", "bos"): C.setdefault(k_, 0)
    for p in range(2, n - 2):  # 12-01 16:59 Sentinel: include last confirmable pivot (Replay flag)
        j = p - 1
        if j >= 2:
            if ph[j]: lastPH = h[j]
            if pl[j]: lastPL = l[j]
        ai = a[p]
        if not ai > 0: continue
        for side in (1, -1):
            if side > 0:
                if not (pl[p] and lastPH == lastPH): continue
                C["pivots"] += 1
                if hl and not (lastPL == lastPL and l[p] > lastPL): continue
                P = l[p]; ext = h[p]
            else:
                if not (ph[p] and lastPL == lastPL): continue
                C["pivots"] += 1
                if hl and not (lastPH == lastPH and h[p] < lastPH): continue
                P = h[p]; ext = l[p]
            C["hl_pass"] += 1; imp = False
            for q in range(p + 1, min(n, p + 1 + maxb)):
                if (side > 0 and c[q] < P) or (side < 0 and c[q] > P): break
                ext = max(ext, h[q]) if side > 0 else min(ext, l[q])
                run = (ext - P) if side > 0 else (P - ext)
                if run >= M * ai and not imp: imp = True; C["impulse"] += 1
                brk = (c[q] > lastPH) if side > 0 else (c[q] < lastPL)
                if brk and run >= M * ai:
                    out.append((side, p, P, max(q, p + 2), ai)); C["bos"] += 1; break
    return out


def struct_state(h, l, c):
    """(strict, bos) at the LAST closed bar. strict: +1 HH&HL, -1 LH&LL else 0 (pivots confirmed). bos: direction of last close beyond a confirmed swing."""
    ph, pl = pivots2(h, l); n = len(c); H1 = H2 = L1 = L2 = SH = SL = np.nan; bos = 0
    for k in range(n):
        j = k - 2
        if j >= 2:
            if ph[j]: H1, H2, SH = H2, h[j], h[j]
            if pl[j]: L1, L2, SL = L2, l[j], l[j]
        if SH == SH and c[k] > SH: bos = 1; SH = np.nan
        elif SL == SL and c[k] < SL: bos = -1; SL = np.nan
    st = 0
    if H1 == H1 and L1 == L1:
        st = 1 if (H2 > H1 and L2 > L1) else (-1 if (H2 < H1 and L2 < L1) else 0)
    return st, bos


def htf_struct_for(d1h):
    out = {}
    for nm, hrs in (("D", 24), ("4h", 4)):
        g = L._resample_htf_closed(d1h, hrs)
        out[nm] = struct_state(g.high.values.astype(float), g.low.values.astype(float), g.close.values.astype(float)) if len(g) >= 12 else (0, 0)
    return out



def _resample(raw5, minutes):
    out = {}
    for t, fr in raw5.items():
        if fr is None or fr.empty: continue
        g = fr.resample(f"{minutes}min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "close"])
        out[t] = g
    return out


def fetch_filled(tickers, tf, per, raw5, native_per=None):
    """Yahoo's native 15m/30m/1h frames have multi-hour GAPS (GBPUSD: nothing between 19:15 and 00:00 UTC on 2026-12-01 while 5m is complete).
    Build the bars from the 5m series (60d) and keep Yahoo's native history only for the part older than the 5m window."""
    minutes = {"15m": 15, "30m": 30, "1h": 60}[tf]; bar_td = pd.Timedelta(minutes=minutes); now = pd.Timestamp.now(tz="UTC")
    res = _resample(raw5, minutes); native = L.download_hourly(tickers, tf if tf != "1h" else "1h", native_per or per); out = {}
    for t in tickers:
        parts = []
        nat = native.get(t); rs = res.get(t)
        if nat is not None and len(nat):
            parts.append(nat[nat.index < rs.index.min()] if rs is not None and len(rs) else nat)
        if rs is not None and len(rs): parts.append(rs)
        if not parts: continue
        fr = pd.concat(parts); fr = fr[~fr.index.duplicated(keep="last")].sort_index()
        cl = L.closed_only(fr, now, bar_td)
        if len(cl): out[t] = L.to_pointsboxes_df(cl, f"Yahoo {t} {tf} (5m-built)")
    return out


def account_check(sym, side, pos, now_pt):
    """same caps as v27 (no-hedge, max 3 per account, one-per-currency-per-direction) but WITHOUT the Master 13:40 PT cutoff (Ever removed it, 2026-12-01)."""
    reasons = []; legs = set(V.currencies(sym, side))
    for p in pos:
        if str(p["symbol"]).upper() == sym and str(p.get("side", "")).lower() not in (side, ""):
            return [], [f"no-hedge: opposite {p.get('side')} {sym} open on {p.get('account')}"]
    allowed = []
    for acct in V.KNOWN_ACCOUNTS:
        mine = [p for p in pos if str(p.get("account")) == acct]
        if len(mine) >= 3: reasons.append(f"{acct}: max 3 trades"); continue
        clash = next((p for p in mine if set(V.currencies(str(p["symbol"]).upper(), str(p.get("side", "")).lower())) & legs), None)
        if clash: reasons.append(f"{acct}: currency/direction cap vs {clash['symbol']} {clash['side']}"); continue
        allowed.append(acct)
    return allowed, reasons


def lane_ok(sym, tf, side):
    try:
        for ln in LANES.read_text().splitlines():
            ln = ln.split("#")[0].strip()
            if not ln: continue
            p = [x.strip().lower() for x in ln.replace(",", " ").split()]
            if len(p) == 3 and all(q in ("*", v) for q, v in zip(p, (sym.lower(), tf.lower(), side))): return True
    except Exception: pass
    return False


PAIRS = {"1h-5m": ("1h", "5m", 576), "4h-15m": ("4h", "15m", 672), "d-1h": ("D", "1h", 240), "d-30m": ("D", "30m", 480), "w-4h": ("W", "4h", 336)}
BASEMIN = {"1h": 60, "4h": 240, "D": 1440, "W": 10080}


def _ep(x):
    return np.asarray(pd.DatetimeIndex(pd.to_datetime(x)).tz_localize(None) if getattr(pd.DatetimeIndex(pd.to_datetime(x)), "tz", None) is not None else pd.DatetimeIndex(pd.to_datetime(x))).astype("datetime64[s]").astype("int64")


def base_bars(d1h, bias):
    """higher-TF bias bars (CLOSED only) from the 1H frame: dict of numpy arrays with epoch-second open/end (UTC)."""
    if bias == "1h":
        g = d1h.copy(); t = pd.to_datetime(g["time"]); mins = 60
        o, h, l, c = (g[k].values.astype(float) for k in ("open", "high", "low", "close"))
        t0 = _ep(t)
    elif bias in ("4h", "D"):
        hrs = 4 if bias == "4h" else 24; g = L._resample_htf_closed(d1h, hrs)
        t = g["ny"].dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
        ok = t.notna().values; g = g[ok]; t = t[ok]; mins = hrs * 60
        o, h, l, c = (g[k].values.astype(float) for k in ("open", "high", "low", "close")); t0 = _ep(t)
    else:   # weekly: FX week opens Sunday 17:00 NY -> shift +7h so a week is Mon..Sun
        g = d1h.copy(); key = (pd.to_datetime(g["ny"]) + pd.Timedelta(hours=7)).dt.to_period("W-SUN")
        gg = g.groupby(key).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), ny=("ny", "first"))
        # a week is closed only if the last 1h bar of the frame is past its end
        last_close = pd.Timestamp(g["ny"].iloc[-1]) + pd.Timedelta(hours=1)
        end_ny = gg["ny"].dt.normalize() + pd.Timedelta(days=0)  # placeholder
        wk_end = gg.index.map(lambda p: p.end_time) - pd.Timedelta(hours=7) + pd.Timedelta(seconds=1)
        keep = np.array([pd.Timestamp(e) <= last_close for e in wk_end]); gg = gg[keep]
        t = (gg["ny"].dt.normalize() if False else gg.index.map(lambda p: p.start_time) - pd.Timedelta(hours=7))
        t = pd.DatetimeIndex(t).tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC").tz_localize(None)
        ok = ~pd.isna(t); gg = gg[ok]; t = t[ok]; mins = 10080
        o, h, l, c = (gg[k].values.astype(float) for k in ("open", "high", "low", "close")); t0 = _ep(t)
    return dict(o=o, h=h, l=l, c=c, t=t0, end=t0 + mins * 60)


def htf_bar_at(B, T, k, bias):
    """(open, end_epoch) of the HTF bar that CONTAINS trigger bar k (closed bar from B, else the still-forming one)."""
    t = T["t"][k]; i = int(np.searchsorted(B["end"], t, "right"))
    if i < len(B["t"]) and B["t"][i] <= t: return float(B["o"][i]), int(B["end"][i])
    L_ = BASEMIN[bias] * 60; e0 = int(B["end"][-1]); m = (t - e0) // L_; ps = e0 + m * L_
    j = int(np.searchsorted(T["t"], ps, "left")); return (float(T["o"][j]) if j <= k else float(T["o"][k])), int(ps + L_)


def signals_pair(B, T, tf, W, M=2.0, outer=0.2, hl=True, tolk=0.25, bias="D", spread=0.0, buf=BUF, floor_atr=0.0, floor_spread=3.0, stages=None, stop_base_atr=STOP_BASE_ATR):
    """B: higher-TF bias bars (dict o,h,l,c,t,end); T: lower-TF trigger bars (dict o,h,l,c,t epoch s). ORIGIN + trend from B; failed-sweep trigger candle on T.
    returns (signals, watch). signal k = trigger-bar index."""
    ab = V.atr_wilder(B["h"], B["l"], B["c"]); ph, pl = pivots2(B["h"], B["l"]); C = stages if stages is not None else {}
    orgs = origins(B["o"], B["h"], B["l"], B["c"], ab, ph, pl, M, MAXB, hl, C)
    at_ = V.atr_wilder(T["h"], T["l"], T["c"]); n = len(T["c"]); h, l, c = T["h"], T["l"], T["c"]
    rmax = pd.Series(h).rolling(100, min_periods=50).max().values; rmin = pd.Series(l).rolling(100, min_periods=50).min().values
    sig, watch = [], []
    for k_ in ("probes", "swept", "triggers", "outer_pass", "amd_pass"): C.setdefault(k_, 0)
    for (s, p, P, arm, ai) in orgs:
        tol = tolk * ai; k0 = int(np.searchsorted(T["t"], B["end"][arm], "left")); r = None
        for k in range(k0, min(n, k0 + W)):
            if s > 0 and l[k] <= P + tol: r = ("swept" if c[k] < P else "entry", k); break
            if s < 0 and h[k] >= P - tol: r = ("swept" if c[k] > P else "entry", k); break
        if r is None:
            if k0 < n and k0 + W > n:        # origin armed, still waiting for its FIRST RETURN inside the window
                dist = ((c[-1] - (P + s * tol)) * s) / ai
                if dist >= 0: watch.append(dict(side=s, level=P, dist_htf_atr=dist, pivot_t=int(B["t"][p]), arm_t=int(B["end"][arm]), atr_base=ai))
            continue
        C["probes"] += 1
        if r[0] == "swept": C["swept"] += 1; continue
        k = r[1]; at = at_[k]
        if not at > 0: continue
        C["triggers"] += 1
        e = float(c[k]); rr = rmax[k] - rmin[k]; pos = (e - rmin[k]) / rr if rr > 0 else 0.5
        mid = (outer > 0) and not ((pos <= outer) if s > 0 else (pos >= 1 - outer))
        if not mid: C["outer_pass"] += 1
        sl = P - s * stop_base_atr * ai; risk = (e - sl) * s; mn = max(floor_atr * at, floor_spread * spread)   # v29: level-sized stop
        if risk < mn: sl = e - s * mn; risk = mn
        if risk <= 0: continue
        ho, hend = htf_bar_at(B, T, k, bias); amd = (e <= ho) if s > 0 else (e >= ho)
        if amd: C["amd_pass"] += 1
        # validity: base not broken on a CLOSE since the trigger, stop not touched, HTF bar not yet closed
        after_c = c[k + 1:]; after_l = l[k + 1:]; after_h = h[k + 1:]
        broken = bool(len(after_c) and ((after_c < P).any() if s > 0 else (after_c > P).any()))
        hit_sl = bool(len(after_c) and ((after_l <= sl).any() if s > 0 else (after_h >= sl).any()))
        last_end = int(T["t"][-1]) + (T["t"][-1] - T["t"][-2] if n > 1 else 0)
        sig.append(dict(hopen=ho, hend=hend, amd=amd, side=s, k=k, pivot_t=int(B["t"][p]), arm_t=int(B["end"][arm]), level=P, entry=e, sl=sl, risk=risk,
                        tp=e + s * 2 * risk, atr=at, atr_base=ai, pos=pos, mid_range=mid, broken=broken, hit_sl=hit_sl, htf_open_still=(hend > last_end),
                        ran_r=((c[-1] - e) * s / risk)))
    sig.sort(key=lambda x: x["k"]); watch.sort(key=lambda x: x["dist_htf_atr"]); return sig, watch


STAGE_COLS = ["symbol", "pair", "ltf_bars", "htf_bars", "ltf_last_bar_pt", "pivots", "hl_pass", "impulse", "bos_bases", "probes", "swept", "triggers", "outer_pass", "amd_pass",
              "recent_triggers", "trend_pass", "final_armed", "watch_origins", "note"]


def build(sym, pair, df, d1h, args, pos, now_pt, last_px, htf):
    """returns (rows, stage_row). rows = signals in the current HTF bar (armed / skip / stale) + at most one WATCH row (origin waiting for its first return)."""
    bias, tf, W = PAIRS[pair]; tfm = TFMIN[tf]
    st = dict(symbol=sym, pair=pair, ltf_bars=len(df), htf_bars=0, ltf_last_bar_pt="", note="")
    if len(df) < 60:
        st["note"] = f"LTF frame too short ({len(df)} bars) - Yahoo {tf} not loaded?"; return [], st
    B = base_bars(d1h, bias); st["htf_bars"] = len(B["c"])
    if len(B["c"]) < 40:
        st["note"] = f"HTF {bias} bars < 40 ({len(B['c'])})"; return [], st
    o, h, l, c = (df[k].values.astype(float) for k in ("open", "high", "low", "close")); n = len(df)
    T = dict(o=o, h=h, l=l, c=c, t=_ep(df["time"])); st["ltf_last_bar_pt"] = V.fmt_pt(df.time.values[-1])
    sp = V.spread_of(sym); C = {}
    sg, watch = signals_pair(B, T, tf, W, args.impulse_atr, args.outer, not args.no_hl, bias=bias, spread=sp, floor_atr=args.stop_floor_atr, floor_spread=args.spread_floor, stages=C, stop_base_atr=args.stop_base_atr)
    st.update({k: C.get(k, 0) for k in ("pivots", "hl_pass", "impulse", "probes", "swept", "triggers", "outer_pass", "amd_pass")}); st["bos_bases"] = C.get("bos", 0)
    st["watch_origins"] = len(watch)
    dD, d4 = htf["D"], htf["4h"]
    tr = "up" if (dD[1] > 0 and d4[1] > 0) else ("down" if (dD[1] < 0 and d4[1] < 0) else "flat")
    t_open = df.time.values; rows = []
    idx = 0 if args.htf_struct == "strict" else 1
    cur = [x for x in sg if x["htf_open_still"] or n - 1 - x["k"] <= 2]            # live: current HTF bar still open, or a just-expired one (stale)
    st["recent_triggers"] = len(cur); st["trend_pass"] = sum(1 for x in cur if args.htf_struct == "off" or (dD[idx] == x["side"] and d4[idx] == x["side"]))
    for x in cur:
        s = x["side"]; side = "buy" if s > 0 else "sell"; k = x["k"]; bars_since = n - 1 - k; risk = x["risk"]; atr = x["atr"]
        row = dict(symbol=sym, tf=pair, side=side, order_type="market" if bars_since == 0 else "limit", entry=V.px(sym, x["entry"]), sl=V.px(sym, x["sl"]), tp1=V.px(sym, x["tp"]), tp2="",
                   R_tp1=f"{(abs(x['tp'] - x['entry']) - sp) / risk:.2f}", R_tp2="", risk_pts=V.px(sym, risk), lots="", risk_usd="",
                   signal_bar_time=V.fmt_pt(t_open[k]), expiry_bar_time=V.fmt_pt(pd.Timestamp(x["hend"], unit="s")),
                   bars_since_push=bars_since, htf_trend=tr, allowed_accounts="", status="skip", skip_reason="", qualified=0, atr14=V.px(sym, atr))
        why = []; stale = False
        info = (f"AMD: A=origin base {x['level']:.6g} (HTF {bias} swing {'low' if s > 0 else 'high'} {pd.Timestamp(x['pivot_t'], unit='s').tz_localize('UTC').tz_convert(PT):%m-%d %H:%M} PT); "
                f"M=probe on {tf} wicked in & closed back; D=expected {'up' if s > 0 else 'down'}; range pos {x['pos']:.2f}; valid until base closes through or {bias} bar closes ({row['expiry_bar_time']} PT)")
        if x["broken"]: stale = True; why.append("base broken on a close after the trigger")
        elif x["hit_sl"]: stale = True; why.append("stop already touched after the trigger")
        elif not x["htf_open_still"]: stale = True; why.append(f"{bias} bar already closed (signal expired)")
        elif x["ran_r"] >= 1.0: stale = True; why.append(f"price already {x['ran_r']:.1f}R past entry (no chasing)")
        if tf in ("5m", "15m", "30m", "1h") and pd.Timestamp(t_open[k]).tz_localize("UTC").tz_convert(PT).hour == 14: why.append("rollover_14PT")
        if args.amd == "on" and not x["amd"]: why.append(f"amd: {tf} close {x['entry']:.6g} not {'at/below' if s > 0 else 'at/above'} current {bias} open {x['hopen']:.6g} (no manipulation leg)")
        if x["mid_range"]: why.append(f"mid-range (pos {x['pos']:.2f}) - not in outer {args.outer*100:.0f}%")
        if args.htf_struct != "off" and not (dD[idx] == s and d4[idx] == s): why.append(f"htf_struct({args.htf_struct}): D={dD[idx]:+d} 4H={d4[idx]:+d} not with {side}")
        if args.min_stop_spread and risk < args.min_stop_spread * sp: why.append(f"skip:stop<{args.min_stop_spread:.0f}x spread")
        if args.max_spread_pct and sp > args.max_spread_pct * risk: why.append(f"skip:cost (spread {sp/risk*100:.1f}% of stop > {args.max_spread_pct*100:.0f}%)")
        try:
            import forward_look as F
            lots, rusd, note = F.lot_size(sym, x["entry"], x["sl"], dict(last_px, **{sym: x["entry"]}))
        except Exception:
            lots, rusd = 0.0, 0.0
        row["lots"], row["risk_usd"] = f"{lots:.2f}", f"{rusd:.2f}"
        if lots < 0.01: why.append("lots<0.01 at risk cap")
        allowed, reasons = account_check(sym, side, pos, now_pt); row["allowed_accounts"] = ",".join(allowed)
        if not allowed: why.append("accounts: " + "; ".join(reasons))
        row["status"] = "stale" if stale else ("skip" if why else "armed")
        row["skip_reason"] = "; ".join(why + ["info: " + info])
        row["qualified"] = 1 if (row["status"] == "armed" and lane_ok(sym, pair, side)) else 0
        rows.append(row)
    st["final_armed"] = sum(1 for r in rows if r["status"] == "armed")
    if watch and not rows:
        w = watch[0]
        if w["dist_htf_atr"] <= args.watch_atr:
            s = w["side"]
            rows.append(dict(symbol=sym, tf=pair, side="buy" if s > 0 else "sell", order_type="", entry=V.px(sym, w["level"]), sl="", tp1="", tp2="", R_tp1="", R_tp2="", risk_pts="", lots="", risk_usd="",
                             signal_bar_time="", expiry_bar_time="", bars_since_push=-1, htf_trend=tr, allowed_accounts="", status="skip",
                             skip_reason=(f"watch: origin {'low' if s > 0 else 'high'} {w['level']:.6g} ({bias} swing {pd.Timestamp(w['pivot_t'], unit='s').tz_localize('UTC').tz_convert(PT):%m-%d %H:%M} PT) armed, "
                                          f"awaiting FIRST RETURN; price is {w['dist_htf_atr']:.2f} {bias}-ATR away; entry only on a {tf} probe that wicks in and closes back"),
                             qualified=0, atr14=V.px(sym, 0 if not np.isfinite(w["atr_base"]) else w["atr_base"])))
    return rows, st


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=VER)
    ap.add_argument("--impulse_atr", type=float, default=1.5, help="min run from the origin, in HTF ATR (default 1.5; 2.0 = stricter)")
    ap.add_argument("--outer", type=float, default=0.2, help="entry only in outer fraction of the last-100-bar LTF range; 0 = off")
    ap.add_argument("--no_hl", action="store_true", help="disable higher-low / lower-high trend-side check")
    ap.add_argument("--htf_struct", choices=["off", "bos", "strict"], default="bos", help="Daily+4H structure must agree with the side")
    ap.add_argument("--amd", choices=["on", "off"], default="on", help="AMD/OHLC: long only when the probe closes at/below the current HTF open, short at/above")
    ap.add_argument("--stop_floor_atr", type=float, default=STOP_FLOOR_ATR, help="optional min stop in LTF ATR (default 0 = off)")
    ap.add_argument("--spread_floor", type=float, default=3.0, help="min stop = this many x spread (default 3)")
    ap.add_argument("--max_spread_pct", type=float, default=0.05)
    ap.add_argument("--min_stop_spread", type=float, default=20.0, help="skip (not widen) when stop < this many x spread; 20 = same as max_spread_pct 0.05")
    ap.add_argument("--stop_base_atr", type=float, default=STOP_BASE_ATR, help="stop = origin level -/+ this many x ATR14 of the bias timeframe")
    ap.add_argument("--watch_atr", type=float, default=1.5, help="log a WATCH row when an armed origin is within this many HTF-ATR of its first return")
    ap.add_argument("--pairs", default="1h-5m,4h-15m,d-1h,d-30m,w-4h", help="bias-entry pairs: 1h-5m, 4h-15m, d-1h, d-30m, w-4h")
    ap.add_argument("--symbols", default="")
    ap.add_argument("--out", default=str(OUTCSV))
    return ap.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    if not LANES.exists(): LANES.write_text("")
    syms = [x for x in (args.symbols.split(",") if args.symbols else L.SYMBOLS) if x in L.TICKERS]
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]; tick = {x: L.TICKERS[x] for x in syms}
    now_pt = datetime.now(PT); pos, warn = V.load_positions()
    if warn: print("WARN", warn, file=sys.stderr)
    tl = list(tick.values())
    raw5 = L.download_hourly(tl, "5m", "60d")
    data = {"5m": {t: L.to_pointsboxes_df(L.closed_only(fr, pd.Timestamp.now(tz="UTC"), pd.Timedelta(minutes=5)), f"Yahoo {t} 5m") for t, fr in raw5.items() if len(L.closed_only(fr, pd.Timestamp.now(tz="UTC"), pd.Timedelta(minutes=5)))}}
    h1 = fetch_filled(tl, "1h", "1y", raw5); data["1h"] = h1
    for tf in ("15m", "30m"):
        if any(PAIRS[p][1] == tf for p in pairs): data[tf] = fetch_filled(tl, tf, "60d", raw5)
    if any(PAIRS[p][1] == "4h" for p in pairs):
        d4 = {}
        for t, d1 in h1.items():
            g = L._resample_htf_closed(d1, 4)
            if len(g):
                g = g.copy(); g["time"] = g["ny"].dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
                d4[t] = g.dropna(subset=["time"]).reset_index(drop=True)
        data["4h"] = d4
    # (b) loud data check
    for tf, fr in data.items():
        miss = [s_ for s_, t in tick.items() if t not in fr or fr[t] is None or len(fr[t]) < 60]
        lens = [len(fr[t]) for t in tick.values() if t in fr and fr[t] is not None]
        print(f"DATA {tf}: loaded {len(lens)}/{len(tick)} symbols, bars min/median/max {min(lens) if lens else 0}/{int(np.median(lens)) if lens else 0}/{max(lens) if lens else 0}" + (f" | MISSING/SHORT: {','.join(miss)}" if miss else ""), file=sys.stderr if miss else sys.stdout)
    last_px = {}
    for x, t in tick.items():
        d = h1.get(t)
        if d is not None and len(d): last_px[x] = float(d.close.iloc[-1])
    rows, stages, errs = [], [], 0
    for s_ in syms:
        t = tick[s_]; d1 = h1.get(t)
        if d1 is None:
            stages.append(dict(symbol=s_, pair="*", note="NO 1H DATA")); continue
        try: htf = htf_struct_for(d1)
        except Exception: htf = {"D": (0, 0), "4h": (0, 0)}
        for pr in pairs:
            tf = PAIRS[pr][1]; df = data.get(tf, {}).get(t)
            if df is None:
                stages.append(dict(symbol=s_, pair=pr, ltf_bars=0, note=f"NO {tf} DATA from Yahoo")); continue
            try:
                r, st = build(s_, pr, df, d1, args, pos, now_pt, last_px, htf); rows += r; stages.append(st)
            except Exception as e:
                errs += 1; stages.append(dict(symbol=s_, pair=pr, note=f"ERROR {type(e).__name__}: {e}")); print(f"{s_} {pr}: {type(e).__name__}: {e}", file=sys.stderr)
    order = {"armed": 0, "stale": 2, "skip": 1}; rows.sort(key=lambda r: (order[r["status"]], r["bars_since_push"] if r["bars_since_push"] >= 0 else 99, r["symbol"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    sc = Path(args.out).parent / "stages.csv"
    with open(sc, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STAGE_COLS, extrasaction="ignore"); w.writeheader(); w.writerows(stages)
    tot = {k: sum(int(r.get(k, 0) or 0) for r in stages) for k in STAGE_COLS[2:3] + STAGE_COLS[5:-1] if k != "ltf_last_bar_pt"}
    print("STAGES (all symbols x pairs): " + " | ".join(f"{k} {v}" for k, v in tot.items()))
    for pr in pairs:
        sub = [r for r in stages if r.get("pair") == pr]
        print(f"  {pr:7s} " + " ".join(f"{k}={sum(int(r.get(k, 0) or 0) for r in sub)}" for k in ("ltf_bars", "impulse", "bos_bases", "probes", "swept", "triggers", "amd_pass", "recent_triggers", "trend_pass", "final_armed", "watch_origins")))
    cnt = {k: sum(1 for r in rows if r["status"] == k) for k in ("armed", "skip", "stale")}; nw = sum(1 for r in rows if str(r["skip_reason"]).startswith("watch:"))
    print(f"{VER} | {now_pt:%Y-%m-%d %H:%M} PT | symbols {len(syms)} pairs {pairs} impulse_atr={args.impulse_atr} outer={args.outer} hl={'off' if args.no_hl else 'on'} amd={args.amd} htf_struct={args.htf_struct} stop=origin-{args.stop_base_atr}xHTF-ATR,min {args.min_stop_spread:.0f}xspread | rows {len(rows)} {cnt} (watch rows {nw}) errors {errs} qualified {sum(r['qualified'] for r in rows)} -> {args.out} ; stages -> {sc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
