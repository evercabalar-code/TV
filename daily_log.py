#!/usr/bin/env python3
"""daily_log.py - run once a day after the 1:45 PM Pacific flat. Intraday / day-flat only. Never places orders.
  1. downloads fresh prices (all 62 instruments, 5m to daily) and archives the day's 5m bars in history/ (so low-timeframe history
     keeps growing past Yahoo's 60-day window)
  2. replays every pattern on the fresh data (P3 = Points Boxes v90 qualified, V29, LINE, SWEEP, ASIA, BREAKOUT), day-flat, net of cost
  3. merges NEW signals into the master ledger (ledger.csv.gz) - rows already logged are never rewritten, so history is kept
  4. re-scores every pattern | market | session cell with day_model and records which cells changed status
  5. writes logs/<date>.md (the day's log) and appends one line to logs/daily_summary.csv
usage: python3 daily_log.py [--date YYYY-MM-DD (Pacific trading day, default today)] [--skip-download] [--tradelog file.xlsx]"""
import argparse, os, subprocess, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
import day_model as DM
ROOT = os.path.dirname(os.path.abspath(__file__)); RS = os.path.join(ROOT, "research"); PT = ZoneInfo("America/Los_Angeles")
LEDGER = os.path.join(ROOT, "ledger.csv.gz"); LOGS = os.path.join(ROOT, "logs"); HIST = os.path.join(ROOT, "history", "5m")
UNI = None
def sh(args, env=None):
    r = subprocess.run([sys.executable] + args, cwd=RS, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if r.returncode: raise RuntimeError(f"{args[0]} failed:\n{r.stderr[-1500:]}")
    return r.stdout
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", default=None); ap.add_argument("--skip-download", action="store_true"); ap.add_argument("--tradelog", default=None); a = ap.parse_args()
    day = datetime.strptime(a.date, "%Y-%m-%d").date() if a.date else datetime.now(PT).date()
    end = datetime(day.year, day.month, day.day, 13, 45, tzinfo=PT); start = end - timedelta(days=1)          # one trading day = flat to flat
    os.makedirs(LOGS, exist_ok=True); os.makedirs(HIST, exist_ok=True); notes = []
    # 1-2. data + replays
    if not a.skip_download: sh(["dl_yahoo.py", "data"])
    for step, env in ((["pb90_replay.py"], None), (["pb90v_dayflat.py"], None), (["lab.py", "data"], {"PYTHONHASHSEED": "0"}), (["lab5_v28.py"], None), (["build_ledger.py"], None)):
        try: sh(step, env)
        except Exception as e: notes.append(f"step {step[0]} failed: {str(e)[:300]}")
    # archive the day's 5m bars (32-instrument trading universe)
    sys.path.insert(0, RS); from lab5_v28 import UNI as U
    fr = []
    for s in U:
        try:
            d = pd.read_parquet(os.path.join(RS, "data", "5m", f"{s}.parquet")); d = d[(d.t >= start.timestamp()) & (d.t < end.timestamp())]; fr.append(d.assign(sym=s))
        except Exception: pass
    if fr: pd.concat(fr).to_parquet(os.path.join(HIST, f"{day}.parquet"), compression="zstd")
    # 3. merge into the master ledger (first-logged rows win)
    new = pd.read_parquet(os.path.join(RS, "data", "ledger.parquet")); new["t"] = pd.to_datetime(new.t, utc=True)
    if os.path.exists(LEDGER):
        old = pd.read_csv(LEDGER); old["t"] = pd.to_datetime(old.t, utc=True)
    else: old = new.iloc[:0]
    key = lambda d: d.t.dt.strftime("%Y%m%d%H%M") + "|" + d.pattern + "|" + d.sym + "|" + d.side.astype(int).astype(str)
    new = new[new.t < pd.Timestamp(end)]                                   # only signals whose day has finished
    add = new[~key(new).isin(set(key(old)))]; before = DM.cell_stats(DM.load(LEDGER)) if len(old) else None
    L = pd.concat([old, add], ignore_index=True).sort_values("t"); L.assign(R=L.R.round(4)).to_csv(LEDGER, index=False)
    # 4. score
    d = DM.load(LEDGER); d = d[d.R.notna()]; prior = d[d.t < pd.Timestamp(start)]; today = d[(d.t >= pd.Timestamp(start)) & (d.t < pd.Timestamp(end))]
    st_prior = DM.cell_stats(prior); st_now = DM.cell_stats(d)
    live = st_prior[st_prior.status == "TRADE"][["pattern", "cls", "sess"]]; picked = today.merge(live, on=["pattern", "cls", "sess"])
    m = st_now.merge(st_prior[["pattern", "cls", "sess", "status"]], on=["pattern", "cls", "sess"], how="left", suffixes=("", "_was")); chg = m[m.status != m.status_was.fillna("NEW")]
    # 5. write the log
    o = [f"# Day log {day}  (trading day {start:%m-%d %H:%M} to {end:%m-%d %H:%M} Pacific, all results day-flat, net of cost)", "",
         f"- Ledger: {len(L)} signals in total, {len(add)} added by this run, {len(today)} inside this trading day.",
         f"- Model would have traded today: {len(picked)} signals, {picked.R.sum():+.2f}R." + (" Nothing qualified." if not len(picked) else ""),
         f"- Taking every signal today: {len(today)} signals, {today.R.sum():+.2f}R, average {today.R.mean() if len(today) else 0:+.3f}R, {100 * (today.R > 0).mean() if len(today) else 0:.0f}% winners.", ""]
    o += ["## Cells in TRADE status going into the day"] + ([f"- {r.pattern} | {r.cls} | {r.sess}: n={r.n}, mean {r.mean:+.3f}R, lower bound {r.lower:+.3f}R" for r in st_prior[st_prior.status == "TRADE"].itertuples()] or ["- none"]) + [""]
    o += ["## Signals the model would have traded"] + ([f"- {r.t.tz_convert(PT):%H:%M} PT  {r.pattern}  {r.sym}  {'buy' if r.side > 0 else 'sell'}  {r.R:+.2f}R" for r in picked.itertuples()] or ["- none"]) + [""]
    o += ["## Today by pattern (all signals, traded or not)", "| pattern | signals | winners | total R | avg R |", "|---|---|---|---|---|"]
    o += [f"| {k} | {len(g)} | {100 * (g.R > 0).mean():.0f}% | {g.R.sum():+.2f} | {g.R.mean():+.3f} |" for k, g in today.groupby("pattern")] + [""]
    o += ["## Status changes after today"] + ([f"- {r.pattern} | {r.cls} | {r.sess}: {r.status_was if isinstance(r.status_was, str) else 'NEW'} -> {r.status} (n={r.n}, mean {r.mean:+.3f}R)" for r in chg.itertuples()] or ["- none"]) + [""]
    if a.tradelog:
        try: o += ["## Open positions from the trade log", "```", sh(["track_open.py", a.tradelog]), "```", ""]
        except Exception as e: notes.append(f"open-position tracker failed: {str(e)[:200]}")
    if notes: o += ["## Problems in this run"] + [f"- {n}" for n in notes] + [""]
    open(os.path.join(LOGS, f"{day}.md"), "w").write("\n".join(o))
    row = dict(date=str(day), ledger=len(L), added=len(add), day_signals=len(today), day_R_all=round(today.R.sum(), 3), model_signals=len(picked), model_R=round(picked.R.sum(), 3),
               trade_cells="; ".join(f"{r.pattern}|{r.cls}|{r.sess}" for r in st_now[st_now.status == "TRADE"].itertuples()), problems=len(notes))
    f = os.path.join(LOGS, "daily_summary.csv"); S = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    S = pd.concat([S[S.date != str(day)] if len(S) else S, pd.DataFrame([row])], ignore_index=True); S.to_csv(f, index=False)
    print("\n".join(o))
if __name__ == "__main__":
    main()
