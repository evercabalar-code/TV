#!/usr/bin/env python3
"""analyze.py - (1) why the win rate is low, (2) binary-code search with an honest train / validate / test split.  -> report.txt, picks.csv"""
import sys, itertools, numpy as np, pandas as pd
from lab import BITS, TPS, ARCH
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
df = pd.read_parquet(f"{DATA}/cands.parquet")
EX = [f"R{tp:g}" for tp in TPS] + ["Rflat2"]
for e in EX: df[e + "n"] = df[e] - df.costR                  # net of 1x cost
df["dt"] = pd.to_datetime(df.t, unit="s")
LOW = ["5m", "15m", "30m", "45m"]
def split(g):
    tf = g.tf.iloc[0]
    if tf == "1d": return np.where(g.dt < "2016-01-01", 0, np.where(g.dt < "2021-01-01", 1, 2))
    if tf in ("1h", "4h"): return np.where(g.dt < "2025-07-01", 0, np.where(g.dt < "2026-03-01", 1, 2))
    q = g.t.quantile([0.4, 0.7]).values; return np.where(g.t < q[0], 0, np.where(g.t < q[1], 1, 2))
df["sp"] = np.concatenate([pd.Series(split(g), index=g.index) for _, g in df.groupby("tf")]) if False else 0
for tf, g in df.groupby("tf"): df.loc[g.index, "sp"] = split(g)
df["per"] = np.where(df.tf.isin(LOW), df.t // 86400, df.t // (7 * 86400))      # cluster: day (low TF) or week
out = []; P = lambda *a: (out.append(" ".join(str(x) for x in a)), print(*a))
def stat(r, per=None):
    n = len(r)
    if n == 0: return dict(n=0, win=np.nan, avg=np.nan, t=np.nan)
    d = dict(n=n, win=(r > 0).mean() * 100, avg=r.mean())
    if per is not None and n > 5:
        s = pd.Series(r).groupby(np.asarray(per)).sum(); d["t"] = s.sum() / (s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 2 and s.std() > 0 else np.nan
    else: d["t"] = np.nan
    return d

P("=" * 110); P("PART 1 - WHY THE WIN RATE IS LOW  (all history, all 62 instruments, net of 1x spread+commission)"); P("=" * 110)
P("\n1a. The no-edge control (RANDOM coin-flip entries, 1.5 ATR stop). Win rate is set by the target, not by the entry:")
P(f"{'target':>8}{'breakeven win%':>16}{'RANDOM win%':>13}{'RANDOM avgR net':>17}")
r = df[df.arch == "RANDOM"]
for tp in TPS:
    x = r[f"R{tp:g}n"]; P(f"{tp:>7g}R{100/(1+tp):>16.1f}{(r[f'R{tp:g}']>=tp).mean()*100:>13.1f}{x.mean():>17.3f}")
P("\n1b. Your live line lane as coded (BASE40 = 6-close base, limit at edge, stop >= 40x spread, D+4H trend both agree), by timeframe:")
live = df[(df.arch == "BASE40") & ((df.bits & 3) == 3)]
P(f"{'tf':>5}{'cls':>5}{'n':>7}{'hit 0.5R':>9}{'hit 1R':>8}{'hit 1.5R':>9}{'hit 2R':>8}{'hit 3R':>8}{'avgR@2R':>9}{'avgR@1R':>9}{'flat1340@2R':>12}{'costR':>7}{'bars':>6}")
for (tf, cls), g in live.groupby(["tf", "cls"]):
    P(f"{tf:>5}{cls:>5}{len(g):>7}" + "".join(f"{(g[f'R{tp:g}']>=tp).mean()*100:>{w}.1f}" for tp, w in zip(TPS, (9, 8, 9, 8, 8)))
      + f"{g.R2n.mean():>9.3f}{g.R1n.mean():>9.3f}{g.Rflat2n.mean():>12.3f}{g.costR.mean():>7.3f}{g.bars.median():>6.0f}")
g = live; P(f"  ALL: n={len(g)} hit2R={(g.R2>=2).mean()*100:.1f}% (breakeven 33.3% + cost) avgR@2R={g.R2n.mean():+.3f}; same lane WITHOUT the trend filter: "
            f"hit2R={(df[df.arch=='BASE40'].R2>=2).mean()*100:.1f}% avgR={df[df.arch=='BASE40'].R2n.mean():+.3f}")
P("\n1c. Every archetype, no filters: hit-rate ladder (% of trades that reach +xR before -1R) vs what a coin flip gets:")
P(f"{'arch':>9}{'n':>8}" + "".join(f"{f'hit {tp:g}R':>9}" for tp in TPS) + "".join(f"{f'avgR@{tp:g}':>9}" for tp in TPS))
for a in ARCH:
    g = df[df.arch == a]; P(f"{a:>9}{len(g):>8}" + "".join(f"{(g[f'R{tp:g}']>=tp).mean()*100:>9.1f}" for tp in TPS) + "".join(f"{g[f'R{tp:g}n'].mean():>9.3f}" for tp in TPS))
P(f"{'coinflip':>9}{'':>8}" + "".join(f"{100/(1+tp):>9.1f}" for tp in TPS))
P("\n1d. Cost drag: avg cost per trade in R by stop size (all non-random setups)")
nr = df[df.arch != "RANDOM"]; b = pd.cut(nr.stop_x_spread, [0, 10, 20, 40, 80, 1e9], labels=["<10x", "10-20x", "20-40x", "40-80x", ">80x"])
for k, g in nr.groupby(b, observed=True): P(f"  stop {k:>7} spread: n={len(g):>7} costR={g.costR.mean():.3f} avgR@2R gross={g.R2.mean():+.3f} net={g.R2n.mean():+.3f}")
P("\n1e. Session-flat (13:40 PT force close) vs letting the trade run, intraday setups at 2R: avgR net")
it = nr[nr.tf != "1d"]
for a, g in it.groupby("arch"): P(f"  {a:>9}: run to SL/TP {g.R2n.mean():+.3f}   with 13:40 PT flat {g.Rflat2n.mean():+.3f}   (n={len(g)})")
P("\n1f. Each yes/no condition on its own (train+validate periods only, all non-random setups, exit 1.5R): avgR net when bit=1 vs bit=0")
tv = nr[nr.sp < 2]
for i, nm in enumerate(BITS):
    bi = (tv.bits.values >> i) & 1; on = tv[bi == 1]["R1.5n"]; off = tv[bi == 0]["R1.5n"]
    P(f"  bit{i} {nm:>12}: 1 -> {on.mean():+.3f} (n={len(on)}, win {100*(on>0).mean():.1f}%)   0 -> {off.mean():+.3f} (n={len(off)}, win {100*(off>0).mean():.1f}%)")

P("\n" + "=" * 110); P("PART 2 - BINARY-CODE SEARCH  (required-bits mask chosen on TRAIN, cell kept only if VALIDATE > 0, TEST is untouched)"); P("=" * 110)
masks = [m for m in range(512) if bin(m).count("1") <= 4]
rows = []
for (arch, tf, cls), g in df[df.arch != "RANDOM"].groupby(["arch", "tf", "cls"]):
    nmin = 60 if tf in LOW else 150
    tr, va, te = (g[g.sp == k] for k in (0, 1, 2)); bt = tr.bits.values
    best = None
    for ex in EX:
        x = tr[ex + "n"].values; per = tr.per.values
        for m in masks:
            sel = (bt & m) == m
            if sel.sum() < nmin: continue
            s = stat(x[sel], per[sel])
            if s["t"] == s["t"] and s["avg"] > 0 and (best is None or s["t"] > best[0]): best = (s["t"], ex, m, s)
    if best is None: continue
    _, ex, m, s = best
    f = lambda d: stat(d[(d.bits & m) == m][ex + "n"].values, d[(d.bits & m) == m].per.values)
    sv, st_ = f(va), f(te); c2 = te[(te.bits & m) == m]; st2 = (c2[ex] - 2 * c2.costR).mean() if len(c2) else np.nan
    rows.append(dict(arch=arch, tf=tf, cls=cls, exit=ex, mask=m, code=format(m, "09b"), need="+".join(BITS[i] for i in range(9) if m >> i & 1) or "(none)",
                     n_tr=s["n"], win_tr=s["win"], avg_tr=s["avg"], t_tr=s["t"], n_va=sv["n"], win_va=sv["win"], avg_va=sv["avg"], t_va=sv["t"],
                     n_te=st_["n"], win_te=st_["win"], avg_te=st_["avg"], t_te=st_["t"], avg_te_2xcost=st2))
pk = pd.DataFrame(rows); pk["keep"] = (pk.avg_va > 0) & (pk.n_va >= 25); pk.to_csv("picks.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
P(f"\ncells searched: {len(pk)} (archetype x timeframe x class); best mask found on train in every one. Kept after validation: {pk.keep.sum()}")
cols = ["arch", "tf", "cls", "exit", "code", "need", "n_tr", "win_tr", "avg_tr", "t_tr", "n_va", "avg_va", "n_te", "win_te", "avg_te", "t_te", "avg_te_2xcost"]
P("\nKEPT cells, with their untouched TEST result:"); P(pk[pk.keep][cols].round(3).to_string(index=False))
P("\nREJECTED at validation (shown for honesty - their test numbers):"); P(pk[~pk.keep][cols].round(3).to_string(index=False))
k = pk[pk.keep]; w = lambda d, c, n: (d[c] * d[n]).sum() / d[n].sum()
P(f"\nSUMMARY  train avgR (in-sample, biased): {w(pk,'avg_tr','n_tr'):+.3f}   kept cells validate: {w(k,'avg_va','n_va'):+.3f}   kept cells TEST: {w(k,'avg_te','n_te'):+.3f} on {int(k.n_te.sum())} trades; "
  f"{(k.avg_te>0).sum()}/{len(k)} kept cells positive in test; rejected cells TEST: {w(pk[~pk.keep],'avg_te','n_te'):+.3f}")
for grp in (["1d"], ["1h", "4h"], LOW):
    kk = k[k.tf.isin(grp)]
    if len(kk): P(f"   {'/'.join(grp):>16}: kept {len(kk)} cells, TEST avgR {w(kk,'avg_te','n_te'):+.3f} on {int(kk.n_te.sum())} trades, {(kk.avg_te>0).sum()} positive")
open("report.txt", "w").write("\n".join(out))
