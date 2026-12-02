#!/usr/bin/env python3
"""amd_dl_duka.py - resumable Dukascopy XAUUSD 1-minute BID candle downloader (most recent day first, going back).
usage: python3 -I amd_dl_duka.py OUTDIR [minutes=30] [threads=8] [days_back=1500]
One file per day OUTDIR/YYYYMMDD.bi5 (a zero-byte file = server answered 200 with no data). Existing files are skipped (resume).
Retries 503 / resets with backoff; a 429 (rate limit) pauses ALL workers with a growing global back-off - it is honoured, not fought.
TLS verification stays on (REQUESTS_CA_BUNDLE from the environment)."""
import sys, os, time, threading, datetime as dt, requests
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1]
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 30
THREADS = min(int(sys.argv[3]) if len(sys.argv) > 3 else 8, 8)
BACK = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
URL = "https://datafeed.dukascopy.com/datafeed/XAUUSD/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"
DEADLINE = time.time() + MINUTES * 60
os.makedirs(OUT, exist_ok=True)
lock = threading.Lock()
pause_until = [0.0]; backoff = [15.0]
stat = dict(ok=0, empty=0, s429=0, s503=0, err=0, other=0, giveup=0)
tls = threading.local()

def sess():
    if not hasattr(tls, "s"): tls.s = requests.Session()
    return tls.s

def get(day):
    fn = os.path.join(OUT, day.strftime("%Y%m%d") + ".bi5")
    if os.path.exists(fn): return
    url = URL.format(y=day.year, m=day.month - 1, d=day.day)
    for att in range(8):
        w = pause_until[0] - time.time()
        if w > 0: time.sleep(w)
        if time.time() > DEADLINE: return
        try:
            r = sess().get(url, timeout=(20, 90))
            code = r.status_code
        except Exception:
            with lock: stat["err"] += 1
            time.sleep(min(3 * 2 ** att, 30)); continue
        if code == 200:
            tmp = fn + ".part"
            with open(tmp, "wb") as f: f.write(r.content)
            os.replace(tmp, fn)
            with lock:
                stat["ok" if r.content else "empty"] += 1; backoff[0] = 15.0
            return
        if code == 429:
            with lock:
                stat["s429"] += 1
                if time.time() >= pause_until[0]:
                    pause_until[0] = time.time() + backoff[0]; backoff[0] = min(backoff[0] * 2, 240.0)
            continue
        if code == 404:
            open(fn, "wb").close()
            with lock: stat["empty"] += 1
            return
        with lock: stat["s503" if code == 503 else "other"] += 1
        time.sleep(min(3 * 2 ** att, 30))
    with lock: stat["giveup"] += 1

def reporter():
    while time.time() < DEADLINE + 5:
        time.sleep(60)
        print(time.strftime("%H:%M:%S"), dict(stat), "backoff", backoff[0], flush=True)

today = dt.datetime.now(dt.timezone.utc).date()
days = [today - dt.timedelta(days=i) for i in range(1, BACK)]
days = [d for d in days if d.weekday() != 5]            # no Saturday session
threading.Thread(target=reporter, daemon=True).start()
with ThreadPoolExecutor(THREADS) as ex:
    list(ex.map(get, days))
print("DONE", dict(stat), "files", len(os.listdir(OUT)), flush=True)
