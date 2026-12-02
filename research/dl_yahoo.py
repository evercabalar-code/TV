#!/usr/bin/env python3
"""Download Yahoo Finance OHLC history for all FX pairs + futures -> data/<tf>/<SYM>.parquet (UTC epoch seconds, bar OPEN time).
Depth Yahoo allows: 1d = max (20+ yrs), 1h = 730 days, 30m/15m/5m = 60 days.   usage: dl_yahoo.py [outdir]"""
import sys, json, time, urllib.request, os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
FX = ("EURUSD GBPUSD AUDUSD NZDUSD USDJPY USDCHF USDCAD EURGBP EURJPY EURCHF EURAUD EURNZD EURCAD GBPJPY GBPCHF GBPAUD "
      "GBPNZD GBPCAD AUDJPY AUDNZD AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY").split()
FUT = {"GC": "gold", "SI": "silver", "HG": "copper", "PL": "platinum", "PA": "palladium", "CL": "WTI crude", "BZ": "Brent", "NG": "natgas",
       "RB": "gasoline", "HO": "heating oil", "ES": "S&P500", "NQ": "Nasdaq100", "YM": "Dow", "RTY": "Russell2000", "ZB": "30y bond",
       "ZN": "10y note", "ZF": "5y note", "ZT": "2y note", "ZC": "corn", "ZS": "soybeans", "ZW": "wheat", "KC": "coffee", "SB": "sugar",
       "CT": "cotton", "CC": "cocoa", "LE": "live cattle", "HE": "lean hogs", "6E": "EUR fut", "6B": "GBP fut", "6J": "JPY fut",
       "6A": "AUD fut", "6C": "CAD fut", "6S": "CHF fut", "BTC": "bitcoin fut"}
TICK = {s: s + "=X" for s in FX}; TICK.update({k + "_F": k + "=F" for k in FUT})
TFS = {"1d": "max", "1h": "730d", "30m": "60d", "15m": "60d", "5m": "60d"}
def get(job):
    sym, tk, tf, rng, out = job
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?interval={tf}&" + (f"period1=946684800&period2={int(time.time())}" if tf == "1d" else f"range={rng}")
    step = {"1d": 86400, "1h": 3600, "30m": 1800, "15m": 900, "5m": 300}[tf]
    for a in range(5):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40).read())["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            d = pd.DataFrame(dict(t=r["timestamp"], o=q["open"], h=q["high"], l=q["low"], c=q["close"], v=q.get("volume"))).dropna(subset=["o", "h", "l", "c"])
            d = d[(d.h >= d.l) & (d.l > 0)].drop_duplicates("t").sort_values("t").reset_index(drop=True)
            if len(d) and d.t.iloc[-1] + step > time.time(): d = d.iloc[:-1]      # drop the still-forming bar
            d.to_parquet(f"{out}/{tf}/{sym}.parquet"); return sym, tf, len(d)
        except Exception as e:
            err = e; time.sleep(1 + 2 * a)
    return sym, tf, f"FAIL {type(err).__name__} {err}"
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    for tf in TFS: os.makedirs(f"{out}/{tf}", exist_ok=True)
    jobs = [(s, tk, tf, rng, out) for s, tk in TICK.items() for tf, rng in TFS.items()]
    with ThreadPoolExecutor(6) as ex: res = list(ex.map(get, jobs))
    bad = [r for r in res if isinstance(r[2], str)]
    print(f"{len(res) - len(bad)}/{len(res)} ok"); [print(r) for r in bad]
    pd.DataFrame(res, columns=["sym", "tf", "bars"]).to_csv(f"{out}/manifest.csv", index=False)
