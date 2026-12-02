#!/usr/bin/env python3
"""lb2_report.py - builds report_lb2.txt from data/lb2_trades.parquet (run lb2_port.py first).   python lb2_report.py"""
import io, numpy as np, pandas as pd
import lb2_port as P, lb2_check

RNG = np.random.default_rng(7)
T = pd.read_parquet("data/lb2_trades.parquet")
T["wk"] = (T.t_fill + 3 * 86400) // (7 * 86400)                     # Monday-based UTC week of the fill
for k in (1, 2, 3):
    T[f"R{k}"] = T.R - k * T.sp_R; T[f"Rfb{k}"] = T.R_fb - k * T.sp_R; T[f"F{k}"] = T.flip_R - k * T.sp_R
AUTH = P.authors_table(); FUT = list(P.PROXY)
buf = io.StringIO()
def out(s=""): buf.write(s + "\n")

def cl_t(x, wk):
    """mean, week-clustered standard error, t."""
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (x.mean() if n else np.nan), np.nan, np.nan
    m = x.mean(); g = pd.Series(x - m).groupby(np.asarray(wk)).sum().values; G = len(g)
    if G < 2: return m, np.nan, np.nan
    se = np.sqrt((g ** 2).sum() * G / (G - 1)) / n
    return m, se, (m / se if se > 0 else np.nan)

N = T[T.conv == "ny"].copy(); U = T[T.conv == "utc"].copy()

out("LINE BASE v2 - independent Python replay of reference/line_base_v2.pine vs the authors' embedded backtest table")
out("=" * 118)
out("""Port: research/lb2_port.py (rules, line references and scoring conventions in its docstring).  Hand-checks: section 8.
Data : Yahoo closed bars.  1H and 4H = 2024-02 .. 2026-12 (FX; futures proxies from 2024-07), 30m / 45m = last 60 trading days.
       XAUUSD=GC_F, XAGUSD=SI_F, NAS100=NQ_F, US30=YM_F (futures proxies, the script's CFD spread applied to them).
Conventions used in every table unless stated:
  - primary HTF convention "ny": daily bar rolls 17:00 New York, 4H bars anchored on it (TradingView FX/CFD); both built from 1h.
    Sensitivity "utc": 00:00-UTC days and UTC 4H buckets (section 4).
  - trend = bosTrend of the last HTF bar closed before the HTF bar that contains the chart bar (= [1] + lookahead_on).
  - entry at the edge on first touch (bars arm+1..arm+20); Pine-faithful scoring: stop/target looked at only from the bar AFTER
    the fill; stop before target in a bar; exits at the level (no gap slippage); timeout when bar-armBar > expiry, at that close.
  - R is in units of the widened stop.  "1x/2x/3x" = gross R minus 1/2/3 x (table spread / stop distance).  The 40x-spread floor
    sets the stop on ~86-94% of trades, where one spread = 0.025R exactly (which is why the authors' 2x and 3x differ by 0.025).
  - setups still pending / trades still open at the end of the data are dropped.  win% = share of trades with gross R > 0;
    tp% = share that reached the 2R target.  t = mean / week-clustered standard error (clusters = calendar week of the fill).""")

# ---------------------------------------------------------------- 1. cells
out("\n1. PER SYMBOL x TIMEFRAME  (mine, 'ny' convention)  vs  AUTHORS (embedded in the Pine)")
out(f"{'symbol':7s} {'tf':4s} {'n':>5s} {'n/yr':>6s} {'win%':>6s} {'tp%':>6s} {'to%':>6s} {'avgR1x':>7s} {'avgR2x':>7s} {'avgR3x':>7s} {'se2x':>6s} {'t2x':>6s} |"
    f" {'auth2x':>7s} {'auth3x':>7s} {'auth n':>6s} {'rank':>5s} | {'mine-auth 2x':>12s} {'in SE':>6s}")
cells = []
for sym in P.SYMS:
    for tf in P.TFS:
        d = N[(N.sym == sym) & (N.tf == tf)]; A = AUTH[(sym, tf)]; n = len(d)
        if n == 0:
            out(f"{sym:7s} {tf:4s} {0:5d}" + " " * 62 + f" | {A['a2']:+7.3f} {A['a3']:+7.3f} {A['an']:6d} {A['arank']:5d} |"); continue
        m2, se2, t2 = cl_t(d.R2, d.wk); span = d.span_y.iloc[0]
        cells.append(dict(sym=sym, tf=tf, n=n, m1=d.R1.mean(), m2=m2, m3=d.R3.mean(), se=se2, t=t2, sd=d.R2.std(), **A))
        out(f"{sym:7s} {tf:4s} {n:5d} {n / span:6.1f} {100 * (d.R > 0).mean():6.1f} {100 * (d.oc == 1).mean():6.1f} {100 * (d.oc == 2).mean():6.1f} "
            f"{d.R1.mean():+7.3f} {m2:+7.3f} {d.R3.mean():+7.3f} {se2:6.3f} {t2:+6.2f} | {A['a2']:+7.3f} {A['a3']:+7.3f} {A['an']:6d} {A['arank']:5d} |"
            f" {m2 - A['a2']:+12.3f} {(m2 - A['a2']) / se2:+6.2f}")
C = pd.DataFrame(cells)
out("  n/yr = my trades per year of data in that cell.  'in SE' = (mine - authors) / my week-clustered SE (authors' own SE ignored).")
out("  30m/45m cells have ~10 trades each from 12 weeks: their averages are noise and are shown only for completeness.")

# ---------------------------------------------------------------- 2. agreement
out("\n2. AGREEMENT OF CELL AVERAGES WITH THE AUTHORS  (19 symbols per timeframe, net 2x and 3x)")
out(f"{'tf':4s} {'cells':>5s} {'my mean':>8s} {'auth mean':>9s} {'mean diff':>9s} {'sd diff':>8s} {'t(diff)':>8s} {'Pearson':>8s} {'Spearman':>8s} {'sign agree':>10s} "
    f"{'my +cells':>9s} {'auth +cells':>11s} {'avg cell SE':>11s} {'|diff|<2SE':>10s}")
for cost, mk, ak in (("2x", "m2", "a2"), ("3x", "m3", "a3")):
    for tf in P.TFS:
        c = C[C.tf == tf]; df_ = c[mk] - c[ak]
        out(f"{tf:4s} {len(c):5d} {c[mk].mean():+8.3f} {c[ak].mean():+9.3f} {df_.mean():+9.3f} {df_.std():8.3f} {df_.mean() / (df_.std() / np.sqrt(len(c))):+8.2f} "
            f"{c[mk].corr(c[ak]):+8.2f} {c[mk].rank().corr(c[ak].rank()):+8.2f} {int((np.sign(c[mk]) == np.sign(c[ak])).sum()):7d}/{len(c):<2d} "
            f"{int((c[mk] > 0).sum()):9d} {int((c[ak] > 0).sum()):11d} {c.se.mean():11.3f} {int((df_.abs() < 2 * c.se).sum()):7d}/{len(c):<2d}   ({cost})")
out("  t(diff) treats the 19 cell differences as independent (they are not: all symbols share the same 2.8 years), so it overstates.")
c1 = C[C.tf == "1h"]; c4 = C[C.tf == "4h"]
out(f"  Reading: my cell SE is ~{c1.se.mean():.2f}R (1H) / ~{c4.se.mean():.2f}R (4H) while the authors' cells differ from each other by only "
    f"sd {c1.a2.std():.3f} / {c4.a2.std():.3f}R,")
out("  so a cell-by-cell correlation cannot be expected to show even if both backtests were the same code: with this much noise the")
out(f"  expected correlation is about {c1.a2.std() / np.hypot(c1.a2.std(), c1.se.mean()):.2f} (1H) / {c4.a2.std() / np.hypot(c4.a2.std(), c4.se.mean()):.2f} (4H) under perfect agreement.  The usable comparison is the level (mean diff) and trade frequency.")
out("  Trade frequency: authors' n / my n per year:")
for tf in ("1h", "4h"):
    c = C[C.tf == tf]; my = N[N.tf == tf].groupby("sym").apply(lambda d: len(d) / d.span_y.iloc[0], include_groups=False)
    out(f"    {tf}: my median {my.median():.1f} trades/yr per symbol; authors' median n = {c.an.median():.0f} -> {c.an.median() / my.median():.1f} years of data at my rate "
        f"(they report 16-23 years)")

# ---------------------------------------------------------------- 3. pooled
def pooled(d, title):
    out(f"\n{title}")
    out(f"{'tf':4s} {'n':>5s} {'weeks':>5s} {'gross':>7s} {'1x':>7s} {'2x':>7s} {'3x':>7s} {'se(2x)':>7s} {'t 1x':>6s} {'t 2x':>6s} {'t 3x':>6s} | {'tp%':>6s} {'z vs 33.3':>9s} "
        f"{'sl%':>6s} {'to%':>6s} {'to avgR':>8s} {'to R>0%':>7s} | {'floor%':>6s} {'long%':>6s}")
    for tf in P.TFS + ["1h+4h", "all"]:
        x = d if tf == "all" else d[d.tf.isin(["1h", "4h"])] if tf == "1h+4h" else d[d.tf == tf]
        if not len(x): continue
        r = [cl_t(x[f"R{k}"], x.wk) for k in (1, 2, 3)]; hit = (x.oc == 1).astype(float); mh, seh, _ = cl_t(hit, x.wk); to = x[x.oc == 2]
        out(f"{tf:5s}{len(x):5d} {x.wk.nunique():5d} {x.R.mean():+7.3f} {r[0][0]:+7.3f} {r[1][0]:+7.3f} {r[2][0]:+7.3f} {r[1][1]:7.3f} {r[0][2]:+6.2f} {r[1][2]:+6.2f} {r[2][2]:+6.2f} |"
            f" {100 * mh:6.1f} {(mh - 1 / 3) / seh:+9.2f} {100 * (x.oc == 0).mean():6.1f} {100 * (x.oc == 2).mean():6.1f} {to.R.mean():+8.3f} {100 * (to.R > 0).mean():7.1f} |"
            f" {100 * x.floor.mean():6.1f} {100 * (x.side > 0).mean():6.1f}")
pooled(N, "3. POOLED BY TIMEFRAME, all 19 symbols ('ny' convention, Pine-faithful scoring)")
out("  z vs 33.3 = (target hit rate - 1/3) / week-clustered SE.  33.3% is the break-even hit rate ONLY if every trade ends at -1R or +2R")
out("  with zero cost; here a fifth of 1H trades end by timeout (mostly small winners), so expectancy must be read from avgR, not tp%.")
out("  Break-even including the timeouts: tp% needed = (sl% - to% x to_avgR + cost) / 2.")
out("  The +0.4R average of the timed-out trades is not evidence of edge: a driftless walk that has survived between -1R and +2R is,")
out("  conditional on survival, centred near the middle of that band (+0.5R).")
pooled(N[~N.sym.isin(FUT)], "3b. same, 15 FX pairs only (spot FX from Yahoo)")
pooled(N[N.sym.isin(FUT)], "3c. same, the 4 futures proxies only (GC/SI/NQ/YM for XAU/XAG/NAS100/US30)")
out("  CAUTION 3c: Yahoo hourly futures bars contain spurious wicks (example in section 8, GC 2024-12-06: lows 20-30 USD below open and")
out("  close on consecutive bars).  They inflate ATR and create false touches / stops, so the proxy cells are less reliable than FX.")
out("\n3d. by side ('ny', net 2x)")
for tf in P.TFS:
    row = f"  {tf:4s}"
    for s, nm in ((1, "long"), (-1, "short")):
        x = N[(N.tf == tf) & (N.side == s)]; m, se, t = cl_t(x.R2, x.wk); row += f"  {nm}: n={len(x):4d} avgR2x={m:+.3f} t={t:+.2f}"
    out(row)
out("\n3e. by calendar year of the fill (1H and 4H, 'ny', net 2x)")
N["yr"] = pd.to_datetime(N.t_fill, unit="s").dt.year
for tf in ("1h", "4h"):
    row = f"  {tf:4s}"
    for y, x in N[N.tf == tf].groupby("yr"):
        m, se, t = cl_t(x.R2, x.wk); row += f"  {y}: n={len(x):4d} {m:+.3f} (t {t:+.2f})"
    out(row)

# ---------------------------------------------------------------- 4. variants
out("\n4. SCORING / CONVENTION VARIANTS (pooled, net 2x; same trades re-scored unless noted)")
out(f"{'tf':4s} | {'Pine-faithful':>22s} | {'+ stop on the fill bar':>30s} | {'UTC days / UTC 4H buckets':>30s} | {'UTC + fill-bar stop':>22s}")
out(f"{'':4s} | {'n':>5s} {'avgR2x':>7s} {'t':>6s}   | {'fill bar pierced stop':>21s} {'avgR2x':>7s} {'t':>6s}| {'n':>5s} {'avgR2x':>7s} {'t':>6s} {'':10s} | {'avgR2x':>7s} {'t':>6s}")
for tf in P.TFS:
    x = N[N.tf == tf]; u = U[U.tf == tf]; a = cl_t(x.R2, x.wk); b = cl_t(x.Rfb2, x.wk); c = cl_t(u.R2, u.wk); e = cl_t(u.Rfb2, u.wk)
    out(f"{tf:4s} | {len(x):5d} {a[0]:+7.3f} {a[2]:+6.2f}   | {100 * x.fb_stop.mean():20.1f}% {b[0]:+7.3f} {b[2]:+6.2f}| {len(u):5d} {c[0]:+7.3f} {c[2]:+6.2f} {'':10s} | {e[0]:+7.3f} {e[2]:+6.2f}")
out("  'fill bar pierced stop' = share of trades whose FILL bar also traded through the stop.  The Pine (line 216, 'not filledNow')")
out("  never looks at the fill bar, so those trades survive on the chart; a broker hard stop would have been hit (-1R) in every one of")
out("  them, because a limit at the edge must fill before price can reach a stop beyond it.  The '+ stop on the fill bar' column is")
out("  therefore the realistic one and the Pine-faithful column is optimistic by the difference.")
x = N[(N.fb_stop == 1)]
out(f"  Of the {len(x)} such trades ('ny', all tfs) the Pine-faithful replay scored: stop {int((x.oc == 0).sum())}, target {int((x.oc == 1).sum())}, timeout {int((x.oc == 2).sum())}; "
    f"avg gross R {x.R.mean():+.3f} instead of -1.")

# ---------------------------------------------------------------- 5. flipped control
out("\n5. NO-EDGE CONTROL: same setups, same fill bar and price, direction flipped (stop 1 risk on the other side, target 2 risk)")
out(f"{'tf':4s} {'n':>5s} | {'REAL gross':>10s} {'2x':>7s} {'t2x':>6s} {'tp%':>6s} {'to%':>6s} | {'FLIP gross':>10s} {'2x':>7s} {'t2x':>6s} {'tp%':>6s} {'to%':>6s} | {'real-flip gross':>15s} {'t':>6s} | {'(real+flip)/2 gross':>19s}")
for tf in P.TFS + ["1h+4h"]:
    x = N[N.tf.isin(["1h", "4h"])] if tf == "1h+4h" else N[N.tf == tf]; x = x[x.flip_oc >= 0]
    a = cl_t(x.R2, x.wk); f = cl_t(x.F2, x.wk); dd = cl_t(x.R - x.flip_R, x.wk)
    out(f"{tf:5s}{len(x):5d} | {x.R.mean():+10.3f} {a[0]:+7.3f} {a[2]:+6.2f} {100 * (x.oc == 1).mean():6.1f} {100 * (x.oc == 2).mean():6.1f} | {x.flip_R.mean():+10.3f} {f[0]:+7.3f} {f[2]:+6.2f} "
        f"{100 * (x.flip_oc == 1).mean():6.1f} {100 * (x.flip_oc == 2).mean():6.1f} | {dd[0]:+15.3f} {dd[2]:+6.2f} | {(x.R.mean() + x.flip_R.mean()) / 2:+19.3f}")
out("  The flip is scored with the same Pine convention (from the bar after the fill).  (real+flip)/2 is the direction-free baseline of")
out("  this geometry: about zero gross, i.e. minus the cost net.  'real - flip' is what the direction rule (trend + impulse side) adds.")
out("  Note the fill-bar caveat is far larger for the flip (its stop sits on the impulse side, which the fill bar often still covers:")
x = N[N.flip_oc >= 0]
out("  " + ", ".join(f"{tf} {100 * x[x.tf == tf].flip_fb.mean():.0f}%" for tf in P.TFS) + " of fill bars), so only the Pine-convention flip is a like-for-like control.")

# ---------------------------------------------------------------- 6. multiple comparisons
out("\n6. MULTIPLE COMPARISONS - IS ANY CELL CREDIBLY POSITIVE?  (76 cells, net 2x)")
C["tu"] = C.m2 / (C.sd / np.sqrt(C.n))
best = C.sort_values("t", ascending=False).head(6)
out("  my best cells by week-clustered t (2x):")
for r in best.itertuples(): out(f"    {r.sym:7s} {r.tf:4s} n={r.n:4d} avgR2x={r.m2:+.3f} se={r.se:.3f} t={r.t:+.2f} (iid t {r.tu:+.2f})   authors: {r.a2:+.3f} (n={r.an}, rank {r.arank}/76)")
b_m = C.sort_values("m2", ascending=False).head(4)
out("  my best cells by average R (2x): " + "; ".join(f"{r.sym} {r.tf} {r.m2:+.3f} (n={r.n})" for r in b_m.itertuples()))
# null by week-block bootstrap of demeaned cells (keeps cross-cell dependence), 1H+4H (38 cells) and all 76
def null_max(d, B=4000):
    d = d.copy(); d["cell"] = d.sym + "|" + d.tf; d["e"] = d.R2 - d.groupby("cell").R2.transform("mean")
    S = d.pivot_table(index="wk", columns="cell", values="e", aggfunc="sum").fillna(0.0); Cn = d.pivot_table(index="wk", columns="cell", values="e", aggfunc="size").fillna(0.0)
    se = np.array([cl_t(g.R2, g.wk)[1] for _, g in d.groupby("cell")]); cols = sorted(d.cell.unique()); S = S[cols].values; Cn = Cn[cols].values
    W = len(S); mm = np.empty(B); mt = np.empty(B)
    for b in range(B):
        ix = RNG.integers(0, W, W); n = Cn[ix].sum(0); m = np.where(n > 0, S[ix].sum(0) / np.maximum(n, 1), -9); mm[b] = m.max(); mt[b] = np.nanmax(np.where(n > 0, m / se, -9))
    return mm, mt
for nm, d in (("38 cells (1H+4H)", N[N.tf.isin(["1h", "4h"])]), ("76 cells (all)", N)):
    mm, mt = null_max(d); cc = C if "76" in nm else C[C.tf.isin(["1h", "4h"])]
    out(f"  zero-edge null, {nm}, week-block bootstrap of demeaned cells: best-cell avgR median {np.median(mm):+.3f}, 95th pct {np.quantile(mm, .95):+.3f};"
        f" best-cell t median {np.median(mt):+.2f}, 95th pct {np.quantile(mt, .95):+.2f}")
    out(f"      observed: best avgR {cc.m2.max():+.3f}, best t {cc.t.max():+.2f}  -> share of null draws with a best t at least this large: {np.mean(mt >= cc.t.max()):.2f}")
z = RNG.standard_normal((20000, 76)).max(1)
out(f"  textbook check: the largest of 76 independent z-scores has median {np.median(z):.2f}, 95th pct {np.quantile(z, .95):.2f}; Bonferroni 5% one-sided needs t > 3.2.")
se1 = C[C.tf == "1h"].se.median(); se4 = C[C.tf == "4h"].se.median(); se3 = C[C.tf.isin(["30m", "45m"])].se.median()
out(f"  in R: typical cell SE here is {se1:.2f} (1H, n~105), {se4:.2f} (4H, n~44), {se3:.2f} (30m/45m, n~11) -> with NO edge the best 1H cell should show about "
    f"{2.0 * se1:+.2f}R,")
out(f"  the best 4H cell about {2.0 * se4:+.2f}R and the best of all 76 (a 30m/45m cell) about {2.3 * se3:+.2f}R or more.  Section 1 shows exactly that picture.")
# authors' own table
sdR = N[N.tf.isin(["1h", "4h"])].R2.std(); A = pd.DataFrame([dict(sym=k[0], tf=k[1], **v) for k, v in AUTH.items()]); A["se"] = sdR / np.sqrt(A.an)
wm = (A.a2 * A.an).sum() / A.an.sum(); A["t0"] = A.a2 / A.se; A["tm"] = (A.a2 - wm) / A.se
out(f"\n  the authors' own table, same logic (iid SE = sd(R) / sqrt(n) with my sd(R) = {sdR:.2f}; week clustering would widen it):")
out(f"    n-weighted mean of the 76 cells: {wm:+.3f}R at 2x ({(A.a3 * A.an).sum() / A.an.sum():+.3f} at 3x); positive cells at 2x: {int((A.a2 > 0).sum())}/76, at 3x: {int((A.a3 > 0).sum())}/76")
for r in A.sort_values("a2", ascending=False).head(6).itertuples():
    out(f"    {r.sym:7s} {r.tf:4s} auth2x={r.a2:+.3f} n={r.an:5d} se~{r.se:.3f}  t vs 0 = {r.t0:+.2f}   t vs pooled mean = {r.tm:+.2f}")
sim = (RNG.standard_normal((20000, len(A))) * A.se.values + wm)
out(f"    if every cell had the same true mean {wm:+.3f}: expected best cell {np.median(sim.max(1)):+.3f} (95th pct {np.quantile(sim.max(1), .95):+.3f}), "
    f"expected number of positive cells {np.mean((sim > 0).sum(1)):.1f}; best t-vs-0 median {np.median((sim / A.se.values).max(1)):+.2f}")
out(f"    share of such same-mean draws whose best cell is >= +0.188 (their US30 4h): {np.mean(sim.max(1) >= 0.188):.3f} with iid SE; "
    f"{np.mean((RNG.standard_normal((20000, len(A))) * A.se.values * 1.3 + wm).max(1) >= 0.188):.3f} if SEs are 1.3x wider (my clustered/iid SE ratio is ~1.0-1.3)")
out(f"    chi-square of the 76 cells around the pooled mean: {float((A.tm ** 2).sum()):.0f} on 75 df (iid SE; ~75 expected if cells differ only by noise)")
u = C[(C.sym == "US30") & (C.tf == "4h")].iloc[0]
out(f"    their top cell US30 4h (+0.188) in my replay (YM futures proxy, 2.4 years, inside their sample): n={u.n} avgR2x={u.m2:+.3f} se={u.se:.3f} t={u.t:+.2f}")

# ---------------------------------------------------------------- 7. repaint
out("""
7. LOOK-AHEAD / REPAINT REVIEW OF THE PINE
  a) request.security(tickerid, "D"/"240", bosTrend()[1], lookahead=barmerge.lookahead_on)  (lines 160-161)
     This is the standard non-repainting idiom: with lookahead_on the chart bar reads the HTF bar it belongs to, and [1] inside the
     expression shifts that to the previous, fully closed HTF bar.  On history and in real time the value is the same: no future
     data.  bosTrend() itself confirms a swing only two closes later and uses closes only, so it does not repaint either.
     Residual points: (i) the trend is one full HTF bar stale (on a 4H chart tr4 is the previous 4H bar, the just-closed chart bar is
     not used); (ii) the 'var' state inside a function called in security() is supported in v5 and is evaluated on the HTF series;
     (iii) the daily / 4H boundaries are the data vendor's session (17:00 NY for FX/CFD brokers) - a backtest on UTC buckets (the
     authors' scanner, per the 45m note in the header) sees a different daily close and can disagree on the trend; section 4
     shows the size of that effect here (the 4H pooled result moves by about 0.08R between the two conventions = noise level).
     (iv) trD needs daily history before the chart's first bar: fine on TradingView, a few weeks of warm-up in this replay.
  b) Arming uses the closed bar only (close vs base of earlier closes); the limit is live from the next bar.  In real time the script
     recalculates on every tick, so the 'armed' triangle / alertcondition can flash intrabar and vanish unless the alert is set to
     'once per bar close'.  History is unaffected.
  c) Fill bar ordering (lines 210-218).  A fill is assumed on any touch (low <= edge on the bid chart; a real buy limit needs the ASK
     there, i.e. one spread deeper, so some touch-fills would not fill).  On the fill bar the stop is ignored ('not filledNow').  Since
     the limit sits between the price and the stop, a fill bar that pierced the stop is a certain loss, yet the Pine keeps the trade
     alive and can later mark it a winner: optimistic bias, quantified in section 4.  The target on the fill bar is also ignored,
     which is correct (a fill bar's high came before the touch far more often than after).
  d) After the fill bar a bar that touches both stop and target is 'resolved' with no outcome recorded - the Pine never scores a
     trade at all (no R, no win/loss).  The embedded 'tested' strings are constants pasted in from the authors' Python backtest; the
     indicator cannot reproduce or verify them, and they do not change with the chart's data.
  e) expiry counts bars from the ARM bar (bar_index - armBar > expiry), not from the fill, so a late fill gets up to 20 bars less.
  f) The stale check does not cancel the limit when price runs to the target first; such late retests are taken.
  g) Line 4/12: TradingView 45m bars follow the exchange session, this replay (like the authors' scanner) uses UTC 45-minute buckets.""")

# ---------------------------------------------------------------- 8. hand checks
out("\n8. HAND-CHECKS (bars around replayed setups; 'check:' line = independent pandas re-derivation of the base / arm test)")
lb2_check.main(out=out)
open("report_lb2.txt", "w").write(buf.getvalue()); print(buf.getvalue()[:14000])
