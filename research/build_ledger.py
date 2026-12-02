#!/usr/bin/env python3
"""build_ledger.py - seed the DAY MODEL ledger from the replays (all results day-flat, net of cost, 1h-or-finer entries, 2024-02..2026-12).
P3      Points Boxes v90 qualified signals (verified port), stop / target / forced flat 13:45 PT, net 2x spread
P3_BLK  the same script's blocked signals with a stop >= 20x spread (so the learner can see whether the blocks are right)  [as-is exit: no day-flat replay exists]
V29     origin / first-return probe with the level-sized stop >= 20x spread, D+4H structure, 1R target, day-flat (4h-15m and d-1h)
LINE    line-chart base + limit (40x-spread stop, D+4H trend), 2R target, flat 21:40 UTC
SWEEP / ASIA / BREAKOUT   1h archetypes with a stop >= 20x cost, 2R target, flat 21:40 UTC
-> data/ledger.parquet and ../ledger_seed.csv.gz"""
import numpy as np, pandas as pd
MAP = {"GC_F": "XAUUSD", "SI_F": "XAGUSD", "NQ_F": "NAS100", "YM_F": "US30"}
rows = []
p = pd.read_parquet("data/pb90v_dayflat_corrected.parquet")
rows.append(pd.DataFrame(dict(t=p.t + 3600, pattern="P3", sym=p.sym, side=p.side, R=p.F_R2)))
v = pd.read_parquet("data/v28.parquet"); v = v[(v.stage == "trigger") & v.pair.isin(["4h-15m", "d-1h"]) & (v.s2x >= 20) & v.htf.astype(bool) & v.amd.astype(bool) & v.outer.astype(bool) & v.roll.astype(bool)]
rows.append(pd.DataFrame(dict(t=v.t, pattern="V29", sym=v.sym, side=v.side.astype(int), R=v.s2flat1 - v.s2cost)))
c = pd.read_parquet("data/cands.parquet"); c = c[(c.tf == "1h")]; cheap = ((c.bits.values >> 5) & 1) == 1; trend = (c.bits.values & 3) == 3
for arch, name, m in (("BASE40", "LINE", trend), ("SWEEP", "SWEEP", cheap), ("ASIA", "ASIA", cheap), ("BREAKOUT", "BREAKOUT", cheap)):
    x = c[(c.arch == arch) & m]; rows.append(pd.DataFrame(dict(t=x.t, pattern=name, sym=x.sym, side=x.side, R=x.Rflat2 - x.costR)))
L = pd.concat(rows, ignore_index=True); L["sym"] = L.sym.replace(MAP); L["traded"] = 0
L["t"] = pd.to_datetime(L.t, unit="s", utc=True); L = L.dropna(subset=["R"]).sort_values("t").reset_index(drop=True)
L.to_parquet("data/ledger.parquet"); L.assign(R=L.R.round(4)).to_csv("../ledger_seed.csv.gz", index=False)
print(len(L), "signals"); print(L.groupby("pattern").R.agg(["count", "mean"]).round(3))
