#!/usr/bin/env python3
"""amd_port.py - bar-for-bar Python port of reference/amd_gold_swing_v1.pine (AMD Gold Swing v1, "config B").
Every block below is annotated with the Pine line numbers it mirrors.  Nothing is tuned or improved.

run(t, o, h, l, c, ...) replays the closed-bar state machine and returns (days, trades):
  days   one dict per Mon-Fri UTC day with the funnel stage reached
  trades one dict per filled trade (gross R; costs are applied by the caller)

Things the Pine script does NOT define (it only raises evClose) and that are therefore ASSUMPTIONS of this port:
  A1 exit price at the stop = stop price (-1R), at the target = target price (no gap slippage either way)
  A2 a bar after the fill bar that trades both stop and target counts as the STOP (conservative; counted in trade['both'])
  A3 the time exit (first bar with time >= 21:00 UTC) is priced at the previous bar's close (= the 21:00 price); stop/target are not
     evaluated on that bar
  A4 Pine silently drops an open trade when a new UTC day starts (phase is overwritten at line 88); here it is closed at the last
     close of the old day (reason 'dayroll')
  A5 fill price = the limit price, even when the fill bar opens beyond the limit (counted in trade['mkt'])
Optional switches used only for the controls (defaults = the Pine script):
  use_filter=False   trade every touched setup (control a)
  through=x          a fill needs price to trade THROUGH the limit by x price units (control c); the cancel rule is unchanged
"""
import numpy as np

H1 = 3600; M5 = 300; DAY = 86400
SWING_LOOKBACK = 300; SWING_K = 5


def atr_pine(h, l, c, n=14):
    """ta.atr(n): RMA (Wilder) of ta.tr(true); tr[0] = h-l; seed = SMA of the first n TRs (first value at index n-1)."""
    N = len(c); a = np.full(N, np.nan)
    if N < n: return a
    tr = np.empty(N); tr[0] = h[0] - l[0]
    for i in range(1, N): tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    a[n - 1] = tr[:n].mean()
    for i in range(n, N): a[i] = (a[i - 1] * (n - 1) + tr[i]) / n
    return a


def simulate(t, h, l, c, i_fill, sd, entry, sl, tp, skip_fillbar=False):
    """Phase-4 logic from a given fill bar (Pine 251-264 + assumptions A1-A4).  Returns (R gross, reason, exit bar, both-flag).
    skip_fillbar=True: the position is opened at the CLOSE of bar i_fill (diagnostic only), so that bar is not tested."""
    risk = abs(entry - sl)
    if not skip_fillbar and ((sd > 0 and l[i_fill] <= sl) or (sd < 0 and h[i_fill] >= sl)):   # 252 fill bar: stop only
        return -1.0, "stop_fillbar", i_fill, False
    ws = t[i_fill] - t[i_fill] % DAY; wx = ws + 21 * H1
    for i in range(i_fill + 1, len(t)):
        if t[i] - t[i] % DAY != ws:                                               # A4
            return sd * (c[i - 1] - entry) / risk, "dayroll", i - 1, False
        if t[i] >= wx:                                                            # 262 time>=wx, A3
            return sd * (c[i - 1] - entry) / risk, "time", i, False
        sHit = l[i] <= sl if sd > 0 else h[i] >= sl                               # 260
        tHit = h[i] >= tp if sd > 0 else l[i] <= tp                               # 261
        if sHit: return -1.0, "stop", i, tHit                                     # A2
        if tHit: return sd * (tp - entry) / risk, "target", i, False
    return sd * (c[-1] - entry) / risk, "eod_data", len(t) - 1, False


def run(t, o, h, l, c, spread1x=0.30, minStopX=20.0, maxMssHours=3.0, bufATR=0.1, use_filter=True, through=0.0):
    t = np.asarray(t, dtype=np.int64); N = len(t)
    atr = atr_pine(h, l, c, 14)                                                   # 36
    phase = 9; curDay = 0; sd = 0                                                 # 42-56
    AH = AL = np.nan; sweepTime = 0; extBar = -1; ext = np.nan
    entryPx = slPx = tpPx = np.nan
    phIdx = -1; phVal = np.nan; plIdx = -1; plVal = np.nan
    days = []; trades = []; rec = None; tr = None

    for b in range(N):                                                            # 78 every historical bar is confirmed
        tm = t[b]
        ws = tm - tm % DAY; wa = ws + 7 * H1; wm = ws + 12 * H1; we = ws + 17 * H1; wx = ws + 21 * H1   # 79-83
        wd = int((ws // DAY + 3) % 7)                                             # 0 = Monday (1970-01-01 was a Thursday)
        if ws != curDay:                                                          # 86-88
            if phase == 4 and tr is not None:                                     # A4
                tr.update(R=sd * (c[b - 1] - entryPx) / abs(entryPx - slPx), reason="dayroll", b_exit=b - 1); trades.append(tr); tr = None
            curDay = ws
            phase = 0 if wd <= 4 else 9
            rec = None
            if phase == 0:
                rec = dict(day=int(ws), asia=False, sweep=0, both=False, mss=False, fvg=False, armed=False, why="", cancelled=False,
                           expired=False, touched=False, filt=False, trade=False, opp=False, msstimeout=False)
                days.append(rec)
        # ---- phase 0 (92-109)
        if phase == 0 and tm >= wa:
            hi = -1e300; lo = 1e300; cnt = 0
            for k in range(1, 301):
                if b - k < 0 or t[b - k] < ws: break
                cnt += 1; hi = max(hi, h[b - k]); lo = min(lo, l[b - k])
            if cnt >= 0.7 * 84 and cnt >= 3 and tm < wm:
                AH = hi; AL = lo; phase = 1
                rec.update(asia=True, AH=AH, AL=AL, cnt=cnt)
            else:
                phase = 9
        # ---- phase 1 (111-127)   NB: plain `if`, so it runs on the same bar that just left phase 0
        if phase == 1:
            if tm >= wm:
                phase = 9
            else:
                up = h[b] > AH; dn = l[b] < AL
                if up and dn:
                    phase = 9; rec["both"] = True
                elif up or dn:
                    sd = -1 if up else 1
                    sweepTime = tm; extBar = b; ext = h[b] if up else l[b]
                    phase = 2
                    rec.update(sweep=sd, b_sweep=b)
        # ---- phase 2 (129-222)
        elif phase == 2:
            if tm - sweepTime > maxMssHours * H1 or tm > we - 2 * M5:             # 130
                phase = 9; rec["msstimeout"] = True
            else:
                if sd < 0 and h[b] > ext: ext = h[b]; extBar = b                  # 134-139
                if sd > 0 and l[b] < ext: ext = l[b]; extBar = b
                if (sd < 0 and l[b] <= AL) or (sd > 0 and h[b] >= AH):            # 141
                    phase = 9; rec["opp"] = True
                else:
                    if sd < 0: mss = plIdx >= 0 and c[b] < plVal                  # 147-150 (pivot state BEFORE this bar's update)
                    else:      mss = phIdx >= 0 and c[b] > phVal
                    if mss:
                        if not rec["mss"]: rec.update(mss=True, b_mss0=b)
                        glo = ghi = np.nan
                        nback = b - extBar - 2                                    # 155
                        for k in range(0, nback + 1):                             # 156-168 (k>nback guard makes the loop empty if nback<0)
                            if b - k - 2 < 0: break
                            if sd < 0:
                                if h[b - k] < l[b - k - 2]:
                                    glo = h[b - k]; ghi = l[b - k - 2]; break
                            else:
                                if l[b - k] > h[b - k - 2]:
                                    glo = h[b - k - 2]; ghi = l[b - k]; break
                        if glo == glo:                                            # 169  (no FVG -> stays in phase 2, re-tested next bar)
                            am = atr[b]
                            e0 = ghi if sd > 0 else glo                           # 171
                            sl = ext - sd * bufATR * am                           # 172
                            risk = abs(e0 - sl)
                            fl = max(0.5 * am, 2.0)                               # 174
                            if risk < fl:
                                sl = e0 - sd * fl; risk = fl
                            buf = bufATR * am
                            tpS = np.nan                                          # 181-207
                            runv = h[b] if sd > 0 else l[b]
                            for j in range(1, SWING_K):
                                runv = max(runv, h[b - j]) if sd > 0 else min(runv, l[b - j])
                            for k in range(SWING_K, SWING_LOOKBACK):
                                if b - k < 6: break
                                p = b - k
                                piv = True
                                for j in range(1, SWING_K + 1):
                                    if sd > 0:
                                        if not (h[p] > h[p - j] and h[p] >= h[p + j]): piv = False; break
                                    else:
                                        if not (l[p] < l[p - j] and l[p] <= l[p + j]): piv = False; break
                                if piv:
                                    if sd > 0 and h[p] > runv:
                                        cand = h[p] - buf
                                        if cand - e0 >= risk and (tpS != tpS or cand < tpS): tpS = cand
                                    if sd < 0 and l[p] < runv:
                                        cand = l[p] + buf
                                        if e0 - cand >= risk and (tpS != tpS or cand > tpS): tpS = cand
                                runv = max(runv, h[p]) if sd > 0 else min(runv, l[p])
                            ok = risk > 0 and sd * (e0 - sl) > 0 and tpS == tpS and risk >= minStopX * spread1x      # 208
                            rec.update(fvg=True, b_mss=b, ext=ext, extBar=extBar, e0=e0, sl=sl, tp=tpS, risk=risk, atr=am,
                                       pivref=(plVal if sd < 0 else phVal), pivrefIdx=(plIdx if sd < 0 else phIdx))
                            if ok:
                                entryPx = e0; slPx = sl; tpPx = tpS; phase = 3
                                rec["armed"] = True
                            else:
                                phase = 9                                         # 221
                                rec["why"] = "nan_atr" if am != am else ("no_tp" if tpS != tpS else ("stop<20x" if risk < minStopX * spread1x else "geom"))
        # ---- phase 3 (224-257)
        elif phase == 3:
            if tm >= we:
                phase = 9; rec["expired"] = True
            else:
                if sd > 0:
                    cancel = h[b] >= tpPx and l[b] > entryPx                      # 232
                    fill = (not cancel) and l[b] <= entryPx - through             # 233 (through=0 in the script)
                else:
                    cancel = l[b] <= tpPx and h[b] < entryPx
                    fill = (not cancel) and h[b] >= entryPx + through
                if cancel:
                    phase = 9; rec["cancelled"] = True
                elif fill:
                    if sd > 0: hl = plIdx > extBar and plVal > ext                # 243-246 (pivot state BEFORE this bar's update)
                    else:      hl = phIdx > extBar and phVal < ext
                    sp20 = abs(entryPx - slPx) >= minStopX * spread1x             # 247
                    rec.update(touched=True, b_fill=b, hl=bool(hl), fpiv=(plVal if sd > 0 else phVal), fpivIdx=(plIdx if sd > 0 else phIdx))
                    if (hl and sp20) or not use_filter:
                        rec.update(filt=bool(hl and sp20), trade=True)
                        risk = abs(entryPx - slPx)
                        tr = dict(day=int(ws), sd=sd, b_mss=rec["b_mss"], b_fill=b, entry=entryPx, sl=slPx, tp=tpPx, risk=risk,
                                  rr=abs(tpPx - entryPx) / risk, hl=bool(hl), both=False,
                                  mkt=bool(o[b] < entryPx if sd > 0 else o[b] > entryPx),
                                  tp_on_fillbar=bool(h[b] >= tpPx if sd > 0 else l[b] <= tpPx))
                        phase = 4
                        if (sd > 0 and l[b] <= slPx) or (sd < 0 and h[b] >= slPx):       # 252
                            phase = 9
                            tr.update(R=-1.0, reason="stop_fillbar", b_exit=b); trades.append(tr); tr = None
                    else:
                        phase = 9                                                 # 256
        # ---- phase 4 (259-264)
        elif phase == 4:
            if tm >= wx:                                                          # A3
                phase = 9
                tr.update(R=sd * (c[b - 1] - entryPx) / tr["risk"], reason="time", b_exit=b); trades.append(tr); tr = None
            else:
                sHit = l[b] <= slPx if sd > 0 else h[b] >= slPx
                tHit = h[b] >= tpPx if sd > 0 else l[b] <= tpPx
                if sHit:                                                          # A2
                    phase = 9
                    tr.update(R=-1.0, reason="stop", b_exit=b, both=bool(tHit)); trades.append(tr); tr = None
                elif tHit:
                    phase = 9
                    tr.update(R=sd * (tpPx - entryPx) / tr["risk"], reason="target", b_exit=b); trades.append(tr); tr = None
        # ---- pivot state update AFTER use (277-282): pivot at bar-2, strict vs earlier bars, >= / <= vs later bars
        if b >= 4:
            if h[b - 2] > h[b - 3] and h[b - 2] > h[b - 4] and h[b - 2] >= h[b - 1] and h[b - 2] >= h[b]:
                phIdx = b - 2; phVal = h[b - 2]
            if l[b - 2] < l[b - 3] and l[b - 2] < l[b - 4] and l[b - 2] <= l[b - 1] and l[b - 2] <= l[b]:
                plIdx = b - 2; plVal = l[b - 2]
    if phase == 4 and tr is not None:
        tr.update(R=sd * (c[-1] - entryPx) / tr["risk"], reason="eod_data", b_exit=N - 1); trades.append(tr)
    return days, trades
