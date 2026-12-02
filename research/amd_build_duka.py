#!/usr/bin/env python3
"""amd_build_duka.py - build 5m XAUUSD bars from the raw Dukascopy 1-minute BID day files fetched by amd_dl_duka.py.
usage: python3 -I amd_build_duka.py RAWDIR OUT.parquet
Record = 24 bytes big-endian: uint32 seconds offset, open, close, low, high (price x 1000), float32 volume.  1-minute candles with zero
volume (Dukascopy's flat fillers for closed hours) are dropped, then bars are grouped on 300 s boundaries (t = bar open, UTC)."""
import sys, os, lzma, struct, calendar, numpy as np, pandas as pd
raw, out = sys.argv[1], sys.argv[2]
rows = []; ndays = 0; nempty = 0; bad = 0
for fn in sorted(os.listdir(raw)):
    if not fn.endswith(".bi5"): continue
    p = os.path.join(raw, fn); base = calendar.timegm((int(fn[:4]), int(fn[4:6]), int(fn[6:8]), 0, 0, 0))
    if os.path.getsize(p) == 0: nempty += 1; continue
    try: b = lzma.decompress(open(p, "rb").read())
    except Exception: bad += 1; continue
    a = np.frombuffer(b[:len(b) // 24 * 24], dtype=np.dtype([("s", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")]))
    a = a[a["v"] > 0]
    if len(a) == 0: nempty += 1; continue
    ndays += 1
    rows.append(pd.DataFrame(dict(t=base + a["s"].astype(np.int64), o=a["o"] / 1000.0, h=a["h"] / 1000.0, l=a["l"] / 1000.0, c=a["c"] / 1000.0, v=a["v"].astype(float))))
if not rows:
    print(f"no usable days (empty {nempty}, undecodable {bad})"); sys.exit(1)
m = pd.concat(rows).sort_values("t"); m["g"] = m.t // 300 * 300
d = m.groupby("g").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum")).reset_index().rename(columns={"g": "t"})
d.to_parquet(out)
note = (f"Dukascopy XAUUSD spot, 1-minute BID candles aggregated to 5m; {ndays} day files with data ({nempty} empty, {bad} undecodable), "
        f"{pd.to_datetime(d.t.min(), unit='s')} .. {pd.to_datetime(d.t.max(), unit='s')} UTC")
open(os.path.splitext(out)[0] + ".note", "w").write(note + "\n"); print(note)
