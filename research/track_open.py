#!/usr/bin/env python3
"""track_open.py - follow the OPEN positions in the FundingPips trade log with fresh 5m prices and compare each with the adjusted rules.
usage: track_open.py <FundingPips_Trade_Log.xlsx> [flat HH:MM Pacific, default 13:45]
Prices are Yahoo indicative BID quotes: a stop/target touch here is an estimate, the broker statement is the record."""
import sys, json, time, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from lab import spread_px, cost_px
PT = ZoneInfo("America/Los_Angeles"); UTC = timezone.utc
LANE_TESTED = {"EURAUD": -0.106, "EURNZD": 0.007, "CADJPY": -0.021, "GBPAUD": -0.002}     # Line Base v2 script's own 1H result at 2x spread
def y5(sym, rng="60d"):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}=X?interval=5m&range={rng}"
    r = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=40).read())["chart"]["result"][0]; q = r["indicators"]["quote"][0]
    d = pd.DataFrame(dict(t=r["timestamp"], o=q["open"], h=q["high"], l=q["low"], c=q["close"])).dropna(); d["dt"] = pd.to_datetime(d.t, unit="s", utc=True); return d.reset_index(drop=True)
def main():
    log = pd.read_excel(sys.argv[1], sheet_name="Trades"); op = log[log.Status.astype(str).str.startswith("Open")]
    hh, mm = map(int, (sys.argv[2] if len(sys.argv) > 2 else "13:45").split(":")); now = datetime.now(UTC)
    print(f"OPEN POSITIONS from the log, tracked at {now:%Y-%m-%d %H:%M} UTC = {now.astimezone(PT):%H:%M} PT   (log export is the source; the broker may have changed since)")
    rows = []
    for _, r in op.iterrows():
        sym = r.Symbol; s = 1 if r.Side == "Buy" else -1; e, sl, tp = float(r["Entry price"]), float(r.SL), float(r.TP)
        t0 = pd.Timestamp(r["Open date/time PT"]).tz_localize(PT).tz_convert(UTC)       # log times are Pacific
        flat = t0.tz_convert(PT).normalize() + pd.Timedelta(hours=hh, minutes=mm)
        if flat <= t0.tz_convert(PT): flat += pd.Timedelta(days=1)
        flat = flat.tz_convert(UTC); d = y5(sym); sp = spread_px(sym); risk = (e - sl) * s; tgt = (tp - e) * s
        a = d[(d.dt >= t0.floor("5min")) & (d.dt < min(flat, pd.Timestamp(now)))]
        # walk forward: which came first (ask-side touches approximated by adding the spread on shorts)
        st = "open"; px = float(a.c.iloc[-1]) if len(a) else np.nan; when = None
        for _, b in a.iterrows():
            lo, hi = b.l, b.h + (sp if s < 0 else 0)
            if (s > 0 and lo <= sl) or (s < 0 and hi >= sl): st = "STOP touched"; px = sl; when = b.dt; break
            if (s > 0 and b.h >= tp) or (s < 0 and b.l + sp <= tp): st = "TARGET touched"; px = tp; when = b.dt; break
        if st == "open" and pd.Timestamp(now) >= flat: st = "flat at session close"; when = flat
        seg = a if when is None else a[a.dt <= when]
        mfe = ((seg.h.max() - e) if s > 0 else (e - seg.l.min())) / risk if len(seg) else np.nan; mae = ((seg.l.min() - e) if s > 0 else (e - seg.h.max())) / risk if len(seg) else np.nan
        Rnow = (px - e) * s / risk
        # geometry check on the last ~55 sessions: from the same clock time to the session flat, which is reached first, +target or -stop? (both directions pooled = no-edge baseline)
        tod = t0.hour * 60 + t0.minute; hold = (flat - t0).total_seconds(); res = []
        d["day"] = d.dt.dt.floor("D"); 
        for day in d.day.unique()[:-1]:
            st0 = pd.Timestamp(day) + pd.Timedelta(minutes=tod); w = d[(d.dt >= st0) & (d.dt < st0 + pd.Timedelta(seconds=hold))]
            if len(w) < hold / 300 * 0.6: continue
            p0 = w.o.iloc[0]
            for sg in (1, -1):
                out = None
                for _, b in w.iterrows():
                    adv = (p0 - b.l) if sg > 0 else (b.h - p0); fav = (b.h - p0) if sg > 0 else (p0 - b.l)
                    if adv >= risk: out = -1.0; break
                    if fav >= tgt: out = tgt / risk; break
                res.append(out if out is not None else (w.c.iloc[-1] - p0) * sg / risk)
        res = np.array(res); day_rng = (d.groupby("day").h.max() - d.groupby("day").l.min()).tail(20).mean()
        rows.append(dict(sym=sym, side=r.Side, lots=r.Lots, entry=e, sl=sl, tp=tp, opened_pt=f"{t0.tz_convert(PT):%m-%d %H:%M}", status=st, R_now=Rnow, mfe=mfe, mae=mae, last=float(a.c.iloc[-1]) if len(a) else np.nan,
                         planR=tgt / risk, stop_x_spread=risk / sp, costR=cost_px(sym) / risk, stop_in_dayrange=risk / day_rng, tgt_in_dayrange=tgt / day_rng, hours_to_flat=hold / 3600,
                         p_tp=float((res >= tgt / risk - 1e-9).mean()), p_sl=float((res <= -1 + 1e-9).mean()), base_R=float(res.mean()) - cost_px(sym) / risk, n_base=len(res), lane=LANE_TESTED.get(sym, np.nan)))
    T = pd.DataFrame(rows); pd.set_option("display.width", 250)
    print("\n1. WHERE EACH TRADE IS"); print(T[["sym", "side", "lots", "opened_pt", "entry", "sl", "tp", "last", "status", "R_now", "mfe", "mae"]].round(5).to_string(index=False))
    print("\n2. THE TRADE'S GEOMETRY vs THE DAY (planned R, stop in spreads, stop and target as a share of the average daily range, hours until the forced flat)")
    print(T[["sym", "side", "planR", "stop_x_spread", "costR", "stop_in_dayrange", "tgt_in_dayrange", "hours_to_flat"]].round(2).to_string(index=False))
    print("\n3. NO-EDGE BASELINE for exactly this stop / target / time window (last ~55 sessions, both directions): chance the target is reached before the stop or the flat, expected R after cost; and the lane's own tested 1H result")
    print(T[["sym", "side", "p_tp", "p_sl", "base_R", "n_base", "lane"]].round(3).to_string(index=False))
    print(f"\nopen book right now: {T.R_now.sum():+.2f}R across {len(T)} positions (sum of each trade's R at its last / exit price)")
main()
