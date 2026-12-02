#!/usr/bin/env python3
"""pbbox_port.py - line-by-line Python port of the box engine of reference/points_boxes_v55.pine (type Zone, addPoint, lvlUp/lvlDn,
feed, and the entry part of pack: lines 101-472 and 500-562).  v90 carries the identical engine (diff of 'type Zone'..alertconditions is empty).

One Eng per timeframe, fed that timeframe's finished candles in order.  Pine order on HTF candle T (it is still forming):
    feed(candle T-1)  ->  pack(): setI = the state-1/2 zone with the newest BOS; 'live' entry if it is re-armed and candle T touches its edge.
Here:  for T: live_check(candle T) ; feed(candle T).   The alert (eX != eX[1], lines 800-813) is the live touch on the setI zone.

Not ported (display only, checked): refine()/rTop/rBot (the entry uses z.top/z.bot = fTop/fBot, line 711: `edge = bear ? fBot : fTop`,
and feed() tests h_ >= z.bot / l_ <= z.top), weakHide/strong (only picks which boxes are DRAWN: pack() upI/dnI; setI ignores it),
freshOn, noLap, dNear, capN, the FVG gap, trend read.  They cannot change an entry time or level.

Inputs fixed at the script defaults: swingN=2 needPts=2 thinN=3 leaveOn=true maxCross=2 maxAge=300 structOn=true needDev=true.
usage: pbbox_port.py SYM TF [n]     prints n hand-check setups with their bars (TF in W, D, 4H, 1H)"""
import sys, numpy as np, pandas as pd

swingN, needPts, thinN, leaveOn, maxCross, maxAge, structOn, needDev = 2, 2, 3, True, 2, 300, True, True
NA = float("nan")
def isna(x): return x != x

class Zone:
    __slots__ = ("top bot t0 born hi lo pts q hiQ loQ state tBos lvl ent tE1 tE2 rearm away pLo pHi nHi nLo cHi cLo left leftN strong "
                 "refHi refLo lastDir pend tHeld side cross id ptT tQ everStrong").split()
    def __init__(z, top, bot, t0, born, hi, lo):
        z.top = top; z.bot = bot; z.t0 = t0; z.born = born; z.hi = hi; z.lo = lo
        z.pts = 1; z.q = False; z.hiQ = NA; z.loQ = NA; z.state = 0; z.tBos = 0; z.lvl = NA; z.ent = 0; z.tE1 = 0; z.tE2 = 0
        z.rearm = False; z.away = False; z.pLo = NA; z.pHi = NA; z.nHi = 0; z.nLo = 0; z.cHi = NA; z.cLo = NA; z.left = False; z.leftN = 0
        z.strong = False; z.refHi = NA; z.refLo = NA; z.lastDir = 0; z.pend = False; z.tHeld = 0; z.side = 0; z.cross = 0
        z.id = -1; z.ptT = [t0]; z.tQ = 0; z.everStrong = False        # bookkeeping only (not in Pine)

class Eng:
    def __init__(e):
        e.zs = []; e.o = []; e.h = []; e.l = []; e.c = []; e.t = []; e.phP = []; e.phT = []; e.plP = []; e.plT = []; e.n = 0; e.pc = NA
        # bookkeeping (not in Pine)
        e.nz = 0; e.F = dict(points=0, zones=0, boxes=0, boxes_strong=0, bos=0, bos_nodev=0, setups=0, away=0, ent1=0, ent2=0,
                             alerts=0, alerts_e1=0, alerts_e2=0, stale_alerts=0, silent_entries=0)
        e.log = {}; e.lastE = 0

def addPoint(e, i, dir):
    po = e.o[i]; pcl = e.c[i]; cH = e.h[i]; cL = e.l[i]
    if dir == 1:
        pTop = cH; pBot = max(po, pcl)
        if pBot >= pTop: pBot = min(max(e.o[i - 1], e.c[i - 1]), max(e.o[i + 1], e.c[i + 1]))
        if cH - pBot < (cH - cL) / thinN: pBot = cH - (cH - cL) / thinN
    else:
        pBot = cL; pTop = min(po, pcl)
        if pTop <= pBot: pTop = max(min(e.o[i - 1], e.c[i - 1]), min(e.o[i + 1], e.c[i + 1]))
        if pTop - cL < (cH - cL) / thinN: pTop = cL + (cH - cL) / thinN
    pt = e.t[i]; rHi = NA; rLo = NA
    if dir == -1 and e.phP: rHi = e.phP[-1]
    if dir == 1 and e.plP: rLo = e.plP[-1]
    if dir == 1:
        e.phP.append(cH); e.phT.append(pt)
        if len(e.phP) > 40: e.phP.pop(0); e.phT.pop(0)
    else:
        e.plP.append(cL); e.plT.append(pt)
        if len(e.plP) > 40: e.plP.pop(0); e.plT.pop(0)
    brk = False
    for j in range(i + 1, len(e.c)):
        if (dir == -1 and not isna(rHi) and e.c[j] > rHi) or (dir == 1 and not isna(rLo) and e.c[j] < rLo): brk = True
    hit = False; e.F["points"] += 1
    for k in range(len(e.zs) - 1, -1, -1):
        z = e.zs[k]; st04 = z.state == 0 or z.state == 4
        if (z.state == 1 or z.state == 2) and pTop >= z.bot and pBot <= z.top: hit = True
        if st04 and not hit and cH >= z.bot and cL <= z.top and leaveOn and not (z.left and z.leftN < e.n - swingN): hit = True
        if st04 and not hit and cH >= z.bot and cL <= z.top:
            z.left = False; z.lastDir = dir; z.refHi = rHi; z.refLo = rLo; z.pend = not brk
            if brk: z.strong = True; z.tHeld = pt; z.everStrong = True
            z.cHi = cH; z.cLo = cL; z.pts += 1; z.born = e.n
            z.nHi += 1 if dir == 1 else 0; z.nLo += 1 if dir == -1 else 0
            z.pLo = min(z.pLo, pBot); z.pHi = max(z.pHi, pTop); hit = True; z.ptT.append(pt)
            if not z.q and z.pts >= needPts:
                z.q = True; z.hiQ = z.hi; z.loQ = z.lo; z.tQ = e.t[-1]; e.F["boxes"] += 1
        if z.state == 1 and dir == -1 and z.ent == 1 and pt > z.tE1 and cL < z.bot: z.rearm = True
        if z.state == 2 and dir == 1 and z.ent == 1 and pt > z.tE1 and cH > z.top: z.rearm = True
    if not hit:
        hh = cH; ll = cL
        for m in range(i + 1, len(e.h)): hh = max(hh, e.h[m]); ll = min(ll, e.l[m])
        zn = Zone(pTop, pBot, pt, e.n, hh, ll)
        zn.pLo = pBot; zn.pHi = pTop; zn.nHi = 1 if dir == 1 else 0; zn.nLo = 1 if dir == -1 else 0; zn.cHi = cH; zn.cLo = cL
        zn.lastDir = dir; zn.refHi = rHi; zn.refLo = rLo; zn.strong = brk; zn.pend = not brk; zn.tHeld = pt if brk else 0
        zn.everStrong = brk; zn.id = e.nz; e.nz += 1; e.F["zones"] += 1
        e.zs.append(zn)

def lvlUp(e, z):
    L = z.pHi
    if structOn:
        for k in range(len(e.phP) - 1, -1, -1):
            if e.phT[k] < z.t0: break
            if e.phP[k] > z.pHi: L = e.phP[k]; break
    return L
def lvlDn(e, z):
    L = z.pLo
    if structOn:
        for k in range(len(e.plP) - 1, -1, -1):
            if e.plT[k] < z.t0: break
            if e.plP[k] < z.pLo: L = e.plP[k]; break
    return L

def feed(e, o_, h_, l_, c_, t_):
    w = 2 * swingN + 1
    e.o.append(o_); e.h.append(h_); e.l.append(l_); e.c.append(c_); e.t.append(t_); e.n += 1
    if len(e.o) > w: e.o.pop(0); e.h.pop(0); e.l.pop(0); e.c.pop(0); e.t.pop(0)
    F = e.F
    for z in e.zs:
        if h_ > z.hi: z.hi = h_
        if l_ < z.lo: z.lo = l_
        if (z.state == 0 or z.state == 4) and not z.left and (c_ > z.cHi or c_ < z.cLo): z.left = True; z.leftN = e.n
        if z.pend or not z.strong:
            if (z.lastDir == -1 and not isna(z.refHi) and c_ > z.refHi) or (z.lastDir == 1 and not isna(z.refLo) and c_ < z.refLo):
                z.strong = True; z.everStrong = True
                if z.pend: z.tHeld = t_; z.pend = False
        if z.q:
            ns = 1 if c_ > z.top else -1 if c_ < z.bot else 0
            if ns != 0:
                if z.side != 0 and ns != z.side: z.cross += 1; z.tHeld = 0; z.pend = False
                z.side = ns
        if z.q and not isna(e.pc):
            if z.state == 0:
                Ld = lvlDn(e, z); Lu = lvlUp(e, z)
                if c_ < Ld and e.pc >= Ld:
                    z.state = 1 if (not needDev or z.hi > z.hiQ) else 4
                    z.strong = True; z.tBos = t_; z.lvl = Ld; z.born = e.n
                    F["bos"] += 1; F["setups" if z.state == 1 else "bos_nodev"] += 1
                    if z.state == 1: e.log[z.id] = dict(id=z.id, side=-1, top=z.top, bot=z.bot, t0=z.t0, ptT=list(z.ptT), tQ=z.tQ, hiQ=z.hiQ, loQ=z.loQ,
                                                        hi=z.hi, lo=z.lo, tBos=t_, lvl=Ld, pLo=z.pLo, pHi=z.pHi, strong_before=z.everStrong)
                elif c_ > Lu and e.pc <= Lu:
                    z.state = 2 if (not needDev or z.lo < z.loQ) else 4
                    z.strong = True; z.tBos = t_; z.lvl = Lu; z.born = e.n
                    F["bos"] += 1; F["setups" if z.state == 2 else "bos_nodev"] += 1
                    if z.state == 2: e.log[z.id] = dict(id=z.id, side=1, top=z.top, bot=z.bot, t0=z.t0, ptT=list(z.ptT), tQ=z.tQ, hiQ=z.hiQ, loQ=z.loQ,
                                                        hi=z.hi, lo=z.lo, tBos=t_, lvl=Lu, pLo=z.pLo, pHi=z.pHi, strong_before=z.everStrong)
            elif z.state == 1:
                if z.rearm and z.ent < 2 and h_ >= z.bot:
                    z.ent += 1; z.rearm = False; F["ent%d" % z.ent] += 1
                    if z.ent == 1: z.tE1 = t_
                    else: z.tE2 = t_
                if c_ > z.top: z.state = 4; z.born = e.n
                elif h_ < z.bot and not z.away: z.away = True; z.rearm = True; F["away"] += 1; e.log[z.id]["tAway"] = t_
            elif z.state == 2:
                if z.rearm and z.ent < 2 and l_ <= z.top:
                    z.ent += 1; z.rearm = False; F["ent%d" % z.ent] += 1
                    if z.ent == 1: z.tE1 = t_
                    else: z.tE2 = t_
                if c_ < z.bot: z.state = 4; z.born = e.n
                elif l_ > z.top and not z.away: z.away = True; z.rearm = True; F["away"] += 1; e.log[z.id]["tAway"] = t_
    if len(e.o) == w:
        ph = True; pl = True; hs = e.h[swingN]; ls = e.l[swingN]
        for k in range(w):
            if k != swingN:
                if e.h[k] >= hs: ph = False
                if e.l[k] <= ls: pl = False
        if ph: addPoint(e, swingN, 1)
        if pl: addPoint(e, swingN, -1)
    e.pc = c_
    for r in range(len(e.zs) - 1, -1, -1):
        z = e.zs[r]
        if e.n - z.born > maxAge or z.cross >= maxCross: e.zs.pop(r)

def live_check(e, T, h, l, t):
    """pack() lines 515-520 and 552-562 on the forming candle T.  Returns a signal dict when the alert would fire on a real touch."""
    setz = None; bt = 0
    for z in e.zs:
        if (z.state == 1 or z.state == 2) and z.tBos > bt: setz = z; bt = z.tBos
    sig = None; eNow = 0
    for z in e.zs:                                                     # bookkeeping: entries on setup zones that are not the shown one
        if z is not setz and (z.state == 1 or z.state == 2) and z.rearm and z.ent < 2 and ((z.state == 1 and h >= z.bot) or (z.state == 2 and l <= z.top)):
            e.F["silent_entries"] += 1
    if setz is not None:
        z = setz
        live = z.rearm and z.ent < 2 and ((z.state == 1 and h >= z.bot) or (z.state == 2 and l <= z.top))
        a32 = z.tE1 if z.ent >= 1 else (t if live else 0)
        a33 = z.tE2 if z.ent >= 2 else (t if live and z.ent == 1 else 0)
        eNow = max(a32, a33)
        if live:
            sig = dict(T=T, side=-1 if z.state == 1 else 1, top=z.top, bot=z.bot, entno=z.ent + 1, zid=z.id, tBos=z.tBos, lvl=z.lvl, t0=z.t0)
    if eNow > 0 and eNow != e.lastE:
        e.F["alerts"] += 1
        if sig is None: e.F["stale_alerts"] += 1                       # shown setup switched back to an older zone that already had an entry
        else: e.F["alerts_e%d" % sig["entno"]] += 1
    e.lastE = eNow
    return sig

def run_engine(o, h, l, c, t):
    """returns (signals, funnel, setup log).  A signal is known at the moment candle T first touches the box edge (no later data used)."""
    e = Eng(); sigs = []
    for T in range(len(c)):
        if T > 0:
            s = live_check(e, T, h[T], l[T], int(t[T]))
            if s is not None: sigs.append(s)
        feed(e, float(o[T]), float(h[T]), float(l[T]), float(c[T]), int(t[T]))
    e.F["bars"] = len(c)
    return sigs, e.F, e.log

# ---------------------------------------------------------------- candles
def agg(d, key):
    g = d.assign(g=key).groupby("g", sort=True).agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size")).reset_index(drop=True)
    return g
def fx_daily_fix(f, sym):
    """DATA REPAIR (not a strategy change).  Yahoo's FX daily 'close' from 2010/2011 on is a copy of the bar's OPEN (median |c-o| is 0-2% of
    the range in every pair and year 2011-2026, and o differs from the previous c by half a range; before 2010 it is a real close).  Checked
    against the 1h files: the true close of day i is the open of day i+1 within a few pips.  So for FX, from 2010 on, c[i] := o[i+1]
    (Friday gets the next week's open: the weekend gap lands in Friday's bar), h/l widened to hold it, and the last bar (no next open) is dropped."""
    if sym.endswith("_F"): return f
    f = f.copy().reset_index(drop=True); m = (f.t.values >= 1262304000); nxt = f.o.shift(-1).values
    c = np.where(m & ~np.isnan(nxt), nxt, f.c.values); f["c"] = c
    f["h"] = np.maximum(f.h.values, c); f["l"] = np.minimum(f.l.values, c)
    return f.iloc[:-1].reset_index(drop=True)
def bars(sym, TF):
    """box-timeframe candles + the finer candles used to replay them, + for every fine candle the index of its box candle.
    W: Monday-Sunday weeks built from daily (Yahoo FX daily opens at 23:00/00:00 UTC, so +2h before taking the date).  4H: 1h grouped on the
    00/04/08.. UTC grid.  A still-open last group is dropped (closed candles only)."""
    import lab
    if TF in ("D", "W"):
        f = fx_daily_fix(lab.load(sym, "1d"), sym)
        if TF == "D": b = f.assign(n=1); key = np.arange(len(f))
        else:
            key = (((f.t.values + 7200) // 86400 + 3) // 7); b = agg(f, key)
            if ((f.t.values[-1] + 7200) // 86400 + 3) % 7 < 4: b = b.iloc[:-1]      # the last week has not reached Friday: still open
    else:
        f = lab.load(sym, "1h")
        if TF == "1H": b = f.assign(n=1); key = np.arange(len(f))
        else:
            key = f.t.values // 14400; b = agg(f, key)
            if (f.t.values[-1] + 3600) % 14400 != 0: b = b.iloc[:-1]
    kid = pd.factorize(key, sort=True)[0]
    return b.reset_index(drop=True), f.reset_index(drop=True), kid

if __name__ == "__main__":
    sym, TF = sys.argv[1], sys.argv[2]; nshow = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    sys.argv = sys.argv[:1]
    b, f, kid = bars(sym, TF)
    sigs, F, log = run_engine(b.o.values, b.h.values, b.l.values, b.c.values, b.t.values)
    print(sym, TF, "funnel", F)
    ts = lambda x: pd.to_datetime(x, unit="s").strftime("%Y-%m-%d %H:%M")
    tix = {int(t): i for i, t in enumerate(b.t.values)}
    for s in sigs[-nshow:]:
        L = log[s["zid"]]
        print("\n=== %s entry %d at candle %s | box top %.5f bot %.5f | points at %s | qualified at %s | BOS candle %s past level %.5f | away candle %s"
              % ("BEAR" if s["side"] < 0 else "BULL", s["entno"], ts(b.t[s["T"]]), s["top"], s["bot"], [ts(x) for x in L["ptT"]], ts(L["tQ"]), ts(L["tBos"]), L["lvl"], ts(L.get("tAway", 0))))
        print("    needDev: hi since first point at qualification %.5f, at BOS %.5f | lo at qualification %.5f, at BOS %.5f" % (L["hiQ"], L["hi"], L["loQ"], L["lo"]))
        i0 = max(0, tix[L["t0"]] - 3); mark = {tix[x]: "point" for x in L["ptT"]}
        mark[tix[L["tQ"]]] = mark.get(tix[L["tQ"]], "") + " qualified(confirm)"; mark[tix[L["tBos"]]] = "BOS"; mark[tix.get(L.get("tAway", 0), -1)] = "away"; mark[s["T"]] = "ENTRY %d" % s["entno"]
        rows = list(range(i0, min(len(b), s["T"] + 2)))
        if len(rows) > 70: rows = [r for r in rows if r in mark or any(abs(r - m) <= 2 for m in mark)]
        for r in rows:
            print("    %s o %.5f h %.5f l %.5f c %.5f  %s" % (ts(b.t[r]), b.o[r], b.h[r], b.l[r], b.c[r], mark.get(r, "")))
