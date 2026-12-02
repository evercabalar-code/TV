> Superseded by GROK_HANDOFF.md (2026-12-02). Kept as the detailed research record.

# SHOPPER model v1.0 — spec and evidence (2026-12-02)

Hand-off document. Send this file together with `shopper_model.py` (self-contained: Python 3.9+, numpy, pandas).
Everything below was computed from real Yahoo Finance history; the scripts that produced it are in `research/`.

## 1. What was wrong (FundingPips log, 40 closed trades, both accounts)

| Measure | Value |
|---|---|
| Win rate (net $) | 50% (20 of 40); the log's own summary says 55% counting gross |
| Average winner / average loser | +0.72R / −0.74R |
| Planned reward:risk (median) | 1.99R |
| Share of the planned target actually captured on winners (median) | 34% |
| Trades closed by hand / by stop / by target | 28 / 7 / 5 |
| Net result | −$269.12; one 3.0-lot AUDJPY trade with no stop was −$388.35, the other 39 trades net +$119.23 |
| Override / off-rule / add-on trades | 11 trades, −$330.96 |

The win rate is not the real problem. A 2R plan only needs 33% winners, but the trades were not run as 2R trades:
winners were closed by hand at about +0.6R while stop-outs cost the full −1R. With winners and losers the same size,
break-even needs ~51% winners, and that is about what the entries deliver — so the account drifts down by costs plus
the occasional oversized loss.

## 2. Why the scanners themselves cannot fix it (backtest of the uploaded lanes)

Data: 28 FX pairs + 34 futures. Daily from 2000–2003, 1h for 2.8 years, 5m/15m/30m (and 45m built from 15m) for 60 trading days.
Costs: spread + $5/lot commission on FX, about 2 ticks on futures. Stop is checked before target inside a bar.
The line-lane config values that were not in the upload were assumed: 6-close base inside 1.0 ATR, impulse 0.5 ATR within 3 bars.
The failed-sweep and Asia-sweep lanes were rebuilt from their written rules, not from the original engine.

| Test | Result |
|---|---|
| Coin-flip entries, 2R target | hit 2R 31.7% of the time (break-even 33.3%), −0.11R per trade after costs |
| Live line lane (base + limit, stop ≥ 40× spread, D+4H trend), 41,429 trades | hits 2R **18.5%** of the time, avg **−0.001R** |
| Same lane without the trend filter | 18.1%, −0.025R — the D+4H filter adds almost nothing |
| Failed sweep of a swing (v28 idea), 63,304 trades | −0.17R at 2R |
| Asia-range sweep fade (AMD idea), 17,807 trades | −0.18R at 2R |
| 20-bar breakout, 103,994 trades | −0.12R at 2R |
| Stop under 10× spread vs 40–80× spread | cost eats 0.17R vs 0.03R per trade |
| 13:40 PT forced flat vs letting trades run | no meaningful difference |

The line lane's 40×-spread stop is so wide relative to the timeframe that price rarely travels 2 stops before the trade
times out, which is why it "wins" 18% of the time. On 30m/45m it showed +0.10 to +0.19R, but that is 60 days of data and
did not hold in the split test below.

## 3. Binary-code search (does any combination of yes/no filters rescue them?)

Every setup was tagged with 9 bits known before entry: `trendA` (daily), `trendB` (4H), `session` (07–17 UTC), `quiet`
(ATR14 ≤ ATR100), `location` (entry in the favourable 35% of the 100-bar range), `cheap` (stop ≥ 20× cost), `momentum`
(20-bar), `room` (≥ 2R to the 50-bar extreme), `strongclose`. For each archetype × timeframe × class (55 cells) the best
mask of up to 4 required bits and the best exit were chosen on the train period, kept only if the validation period was
also positive, then scored once on untouched test data.

| | avg R per trade |
|---|---|
| Train (in-sample, chosen to look good) | +0.106 |
| Validation, kept cells (20 of 55) | +0.088 |
| **Untouched test, kept cells (4,172 trades)** | **−0.025**; 7 of 20 cells positive |

Only one bit helps consistently on its own: `cheap` (−0.05R vs −0.17R). Filters that look great in-sample vanish
out-of-sample. More filters on these patterns is curve-fitting, not a model.

## 4. The shopper: a short written list instead of a scanner

Seven textbook setups with fixed, untuned parameters were tested on every instrument group × daily/4h/1h (189 cells).
Cells positive in both train and validation: 14; their combined test result: −0.006R. One cell is clearly real and one is weakly positive.

### ITEM 1 — INDEX_DIP (live-eligible)
US stock indices (ES, NQ, YM, RTY → SPX500, NDX100, DJI30, US2000), daily bars, long only.

Binary code, left to right: `AISLE TREND WASHOUT PRICETAG BUDGET CART`. Only `111111` buys.

| Bit | Test |
|---|---|
| AISLE | instrument is one of the four indices |
| TREND | last closed daily close > 200-day simple average |
| WASHOUT | 2-period Wilder RSI of daily closes < 10 |
| PRICETAG | stop distance ≥ 20× round-trip cost |
| BUDGET | minimum lot at that stop risks ≤ the risk cap |
| CART | no position already open in that instrument |

Entry: next daily open. Stop: 2.5 × ATR14 below the fill, hard. No take-profit order.
Exit: first daily close above the 5-day average, or after 10 daily bars. Same-day signals share one unit of risk.

| Period | Trades | Win rate | Avg R (net) | t-stat |
|---|---|---|---|---|
| Train 2000–2015 | 328 | 72.9% | +0.111 | 3.1 |
| Validation 2016–2020 | 134 | 71.6% | +0.035 | 0.5 |
| Test 2021–2026 (untouched) | 223 | 74.9% | +0.150 | 3.7 |

Traded with shared risk: 139 bets in the test period (about 24 a year), +16.8R total (about +2.8R a year), max drawdown −3.0R;
over all 24 years max drawdown −5.9R and 6 losing years. Typical trade: 3 days, wins +0.35R, losses −0.56R, full stop-outs 12%.

Robustness: every one-step change stays positive in the test period — RSI threshold 5/15/20/30, trend average 50/100/150,
stop 1.5/2/3/4 ATR, exit average 3/10, max 5/20 bars. The same rule on gold, metals, energy, rates, bitcoin and JPY crosses is
about zero, and the 1h and 4h versions on the indices fail, so the item is specific: indices, daily, overnight holds.

Limits that matter:
- It needs overnight holds (median 3 days). It cannot run on an account that is force-closed every afternoon.
- Budget. With the lot values inferred from the trade log (NDX100 $20/pt per lot, DJI30 $5/pt; SPX500 and US2000 assumed
  $50/pt — confirm on the platform), the 0.01 minimum lot at 2021–26 signals risked a median $56 on DJI30, $52 on US2000,
  $78 on SPX500, $156 on NDX100. At a $75 cap DJI30 fits 85% of the time, US2000 96%, SPX500 42%, NDX100 never.
- `--stop-atr 1.5` is a compact variant for small caps: win 67/63/65%, +0.149/+0.057/+0.116R per trade, but only +0.071R
  (t 1.1) in the test period once same-day signals share risk. Weaker evidence than the standard stop.
- The edge is small: roughly +3R a year. At $75 risk that is on the order of $200 a year.
- Financing/swap on index CFDs is not in the backtest. Signals come from futures prices; apply the stop distance to the broker fill.

### ITEM 2 — CROSS_STRETCH (probation, watch-only)
21 FX crosses, daily: fade a close more than 2.5 ATR from the 24-day average, stop 2 ATR, exit at the average or after 24 bars.
+0.044R / +0.025R / +0.070R across the three periods, win 53–58%, t-stats 0.4–1.3. Positive everywhere but not significant. Log it, do not trade it.

### Not on the list
Line-chart base + limit, failed sweep, Asia sweep fade, 20/55-bar breakouts, RSI fades and trend pullbacks on FX majors,
FX crosses, metals, energy, rates, ags and FX futures, on 5m through daily. None survived costs out of sample.

## 5. Caveats
- Yahoo data: FX is indicative quotes with gaps; futures are continuous front-month series. Intraday depth is short
  (1h: 2.8 years, 5–30m: 60 days), so the low-timeframe conclusions are the weakest ones here.
- The reconstructed lanes are approximations of the originals where the engine files or config were not uploaded.
- 189 + 55 cells were examined. The index result is backed by 24 years, three periods and a parameter neighbourhood;
  the single-cell positives elsewhere should be read as noise.

## 6. Reproduce
```
python3 shopper_model.py backtest --probation     # three-period tables from fresh data
python3 shopper_model.py scan --risk 75           # today's binary codes and tickets
cd research && python3 dl_yahoo.py data && python3 lab.py data && python3 analyze.py data && python3 lab2.py && python3 robust.py
python3 research/tradelog_diag.py FundingPips_Trade_Log.xlsx
```

## 7. Suggested prompt for the reviewer
> Attached are `shopper_model.py` and this spec. Check the code for look-ahead or fill-logic errors, re-run
> `backtest` on your own daily data for ES/NQ/YM/RTY (CSV columns t,o,h,l,c via `--data`), and tell me whether you
> reproduce the three-period table. Then propose at most two additional list items, each with a stated hypothesis,
> fixed parameters chosen before testing, and a train / validation / untouched-test result net of costs.

## 8. Addendum: timing-first and currency-strength tests (research/lab3.py, report4.txt)
All 28 FX pairs, New York clock, 1h data (2.8 years) and daily data for strength; returns in units of the pair's average daily range, net of costs.

| Family | Rules tested | Result in train / validation / test |
|---|---|---|
| New York midnight-open bias | with it or against it, entered 03:00 or 08:00 | all four negative in all periods (−0.02 to −0.05) |
| London move into New York | fade or follow a move > 0.5 daily ranges | no version positive in both train and validation |
| Asia range break at London | follow or fade | both negative in all periods |
| Previous-day high/low | sweep-and-reverse (London, NY), close-break follow | all negative in all periods |
| Currency sold in its own business hours | published anomaly | negative in all periods after costs |
| Currency strength, strongest vs weakest | follow or fade, 1 to 250-day ranking, 1 to 20-day hold | none positive in both train and validation |
| Intraday strength, morning rank traded 08:00–16:00 | follow or fade | none positive in both train and validation |

Following and fading the same trigger both lose by about the cost of the trade (roughly 0.03 daily ranges), so the gross
edge of these clock and pattern triggers is about zero. Hour-of-day drift by currency shows large, stable effects only at
16:00–18:00 New York, the daily rollover; outside it the largest stable drift is about 1/100 of a daily range per hour
against a cost of 5–10/100, so it is not tradable. The rollover effect is most likely quote-spread widening in the data.

## 9. Addendum: carry, and the replay of George's v28 process (research/lab4_carry.py, lab5_v28.py; report5.txt, report6.txt)

**Carry (BIS policy rates, all 28 pairs, 2004–2026).** Sharpe ratio per period, train / validation / test:

| Rule | Price move only | Price + full interest |
|---|---|---|
| Every pair toward the higher yielder | −0.22 / −0.32 / +0.03 | +0.17 / −0.02 / +0.55 |
| Differential above 1% | −0.03 / −0.61 / −0.16 | +0.38 / −0.28 / +0.41 |
| 2 highest vs 2 lowest yielding currencies | +0.16 / −0.02 / −0.02 | +0.48 / +0.28 / +0.48 |

The return of carry is the interest itself, earned by holding overnight; the price move adds nothing. Held only
03:00–16:00 or 08:00–16:00 New York it is negative in train and validation. An account that is flat every afternoon cannot collect it,
and a retail swap pays less than the full differential used here.

**v28 replay (pivots, origins and trigger logic copied from live_scan_v28.py; 32 instruments).**

| Entry pair | Triggers | Pass D+4H structure | Pass stop ≥ 40× spread | Pass all gates | Qualified per week |
|---|---|---|---|---|---|
| 1h-5m (12 weeks) | 1,978 | 38% | 1% | 2 | 0.17 |
| 4h-15m (12 weeks) | 524 | 37% | 2% | 4 | 0.34 |
| Daily-30m (11 weeks) | 48 | 27% | 0% | 0 | 0 |
| Daily-1h (142 weeks) | 661 | 14% | 6% | 5 | 0.04 |
| Weekly-4h (122 weeks) | 118 | 1% | 15% | 0 | 0 |

The wick-based stop is a median 3.0–9.0× spread, so the 40× rule rejects 85–100% of triggers. Across all triggers the entry candle
reaches +1R before −1R 40–52% of the time and +2R 30–38% (coin flip: 50% / 33%); cost averages 0.18–0.35R per trade on those stops.

Redesign tested: stop beyond the origin by 0.5 ATR of the bias timeframe, reject under 20× spread, other gates unchanged.
4h-15m: 58 qualified trades (4.9 a week), median stop 29× spread, −0.06R (2R target) to +0.02R (1R target) per trade.
Daily-1h: 52 trades, about +0.03R to +0.06R, t 0.3. The rejections are fixed; the expectancy is break-even, not positive.
`live_scan_v29.py` is v28 with exactly that change; it compiles but was not run here because its helper modules
(`live_scan_v27`, `live_scan_v2`, `forward_look`) were not uploaded.

## 10. Data correction (2026-12-02)
Yahoo's FX daily bars for 2022–2025 carry close = open on 77–97% of days (found during the Points Boxes replay). Such closes are now
replaced by the next bar's open in `research/lab.py` and `shopper_model.py`, and the daily FX tests were re-run. Conclusions are unchanged:
index dip-buy +0.110R / +0.035R / +0.150R (futures data were not affected); FX-cross stretch fade +0.043R / +0.009R / +0.073R (was +0.044 /
+0.025 / +0.070, still not significant); no other daily FX setup positive in both train and validation with a positive test. Carry and
currency-strength conclusions are also unchanged. Intraday tests use the 1h and lower files, which do not have this fault.

## 11. Script replays and the DAY MODEL (2026-12-02)
Each uploaded script was ported to Python by a separate agent and replayed (reports in `research/report_*.txt`); the v90 port was then
re-derived independently (11,150 of 11,150 signals matched).

| Script | Result net of 2x spread | Note |
|---|---|---|
| Line Base v2 | 1H +0.011R (n=2,000), 4H −0.085R (n=831) | agrees with the script's own embedded table; flipping direction scores the same |
| Points Boxes v90 qualified | +0.001R (n=2,256) hold-to-exit; **−0.061R day-flat** | header claims +0.21R; trade count and hit rate match, profit does not |
| Points Boxes core (box, BOS, first return) | −0.19R to +0.01R by timeframe | best case disappears when a fill needs price one spread through the edge |
| AMD Gold Swing v1 | +0.020R on 10 trades | inconclusive: only 60 days of 5m gold data; needs ~120+ trades |

v90 day-flat by market: FX −0.068R, metals +0.080R, indices −0.136R. Its profit needs multi-day holds (FX median hold 40 h).

`day_model.py` is the rebuilt process for a day-based account: a ledger of every signal with its day-flat result, a weekly re-scoring of
each pattern | market | session cell, and a five-bit gate (STOP, REACH, TIME, BUDGET, LEARNED). Seeded with 37,370 replayed signals
(`ledger_seed.csv.gz`), its walk-forward traded 499 signals at +0.038R (t 0.6) against −0.056R for taking everything, and had nothing to
trade in 58% of weeks. One cell is currently TRADE: P3 | metals | London session, n=132, mean +0.341R, lower bound +0.133R. With 58 cells
examined, one cell this strong is about what chance produces, and it rests on gold and silver futures in a one-way market.
