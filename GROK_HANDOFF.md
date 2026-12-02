# Hand-off for review — intraday trading system, state as of 2026-12-02

This document is self-contained. It replaces the earlier "SHOPPER" spec. Attach `day_model.py` with it.
Everything below was measured on real price history; nothing is simulated or assumed unless marked.

## 1. The account and the constraint

- Prop-firm account (FundingPips "Master"), FX pairs, gold, silver, Nasdaq and Dow CFDs.
- **Day-based: every position is force-closed at 1:45 PM Pacific.** No overnight holds.
- Risk rules: $50 per trade ($75 gold / Nasdaq), $300 session stop, $400 daily limit, no hedging.
- Costs used throughout: spread plus $5/lot commission on FX (0.6–3.5 pips by pair), about 2 ticks on futures.

## 2. What the live trading showed (40 closed trades, 2 accounts, 3 days)

| Measure | Value |
|---|---|
| Win rate | 50% |
| Average winner / loser | +0.72R / −0.74R |
| Planned reward:risk (median) | 1.99R |
| Share of planned target captured on winners (median) | 34% |
| Closed by hand / stop / target | 28 / 7 / 5 |
| Net | −$269; one 3-lot trade with no stop was −$388; 11 override or add-on trades were −$331 |

Five trades open on 2026-12-02 had targets 1.0–2.6 average daily ranges away with 14–18 hours to the forced close. Replaying
that exact stop / target / window on the prior ~55 sessions, the target was reached first 0–2% of the time.

## 3. What was tested and what it returned

Data: Yahoo Finance. 28 FX pairs + 34 futures. Daily from 2000–2003; 1-hour for 2.8 years (2024-02 to 2026-12);
5m/15m/30m for 60 trading days. Stop is checked before target inside a bar; gaps through a stop fill at the open.
Selection was always done on earlier data and scored on later, untouched data.

### 3a. The owner's four scripts (each ported to Python by a separate agent)

| Script | Result net of 2× spread | Notes |
|---|---|---|
| Line Base v2 (6-close base, limit at edge, stop ≥ 40× spread, 2R) | 1H +0.011R (n=2,000); 4H −0.085R (n=831) | Matches the script's own embedded results. 2R reached ~26% vs 33.3% break-even. Flipping direction scores the same. |
| Points Boxes v90, qualified signals ("P3" 1-2-3 pattern + block rules) | +0.001R (n=2,256) held to stop or target; **−0.061R when flat by 1:45 PM** | Header claims +0.21R. Trade count and hit rate reproduce; profit does not. Port re-derived independently: 11,150 of 11,150 signals matched. |
| Points Boxes core (swing-wick box → break of structure → first return) | −0.19R to +0.01R by timeframe | Best case disappears when a fill requires price one spread through the edge. |
| AMD Gold Swing v1 (Asia range → London sweep → structure shift + FVG limit, 5m gold) | +0.020R on 10 trades | Inconclusive: only 60 days of 5m gold. Needs ~120 trades. Claimed +0.261R on n=137. |

Points Boxes v90, day-flat, by market: FX −0.068R (n=580), metals +0.080R (n=601), indices −0.136R (n=1,075).
Its FX trades have a median hold of 40 hours; the daily close cuts 55% of its winners.
Its header results came from accepting each new version when it beat the previous one on the same three date windows.

### 3b. The live scanner ("v28": higher-timeframe origin, first return, wick-in / close-back candle)

- Stop was the entry candle's wick + 0.1 ATR of the entry timeframe: median 4.2× spread on the 4H→15m lane.
- The scanner then required stop ≥ 40× spread. 2% of triggers passed. With the Daily+4H structure gate, 4 trades
  qualified in 12 weeks across 32 instruments.
- The entry candle reaches +1R before −1R 49% of the time and +2R 32% of the time (coin flip: 50% / 33%).
- Fix tested: stop beyond the origin by 0.5 ATR of the bias timeframe, reject under 20× spread. Qualified triggers
  rise from 0.34 to 4.9 a week; result −0.06R to +0.02R per trade. Rejections fixed, expectancy break-even.

### 3c. Other families, all instruments

| Family | Result |
|---|---|
| Coin-flip entries, 2R target (control) | 31.7% hit, −0.11R after costs |
| Failed sweep of a swing; Asia-range sweep fade; 20-bar breakout | −0.17R, −0.18R, −0.12R |
| 9 yes/no filters, best combination per cell chosen on train, confirmed on validation | +0.106R train → **−0.025R on untouched test** (4,172 trades) |
| New York midnight-open bias; London-move fade/follow; previous-day high/low sweep or break; Asia range break | all negative after costs; following and fading the same trigger lose about equally |
| Currency strength, strongest vs weakest (1 to 250-day ranking) | nothing significant |
| Carry (BIS policy rates, 2004–2026) | price move alone Sharpe ≈ 0; the return is the overnight interest, which a day account never collects |
| Hour-of-day drift by currency | only large effect is at 16:00–18:00 New York (rollover), consistent with spread widening |
| Index dip-buy (daily close > 200-day average, 2-day RSI < 10, exit above 5-day average) | **+0.110R / +0.035R / +0.150R** in 2000–15 / 2016–20 / 2021–26, win 72–75%. Real, but holds ~3 days, so unusable here. Intraday versions fail. |

One filter helped everywhere: stop ≥ 20× cost (−0.05R vs −0.17R for tighter stops).

### 3d. Does continuous learning rescue it?

Walk-forward on 141,573 one-hour setups, day-flat. Each week the learner saw only finished trades.

| Learner tracks | Avg per trade | Taking everything |
|---|---|---|
| pattern × session | −0.005R | −0.088R |
| pattern × instrument | −0.036R | −0.088R |
| pattern × instrument × session, 26-week memory | −0.054R | −0.088R |

The best 10% of cells in the first half (+0.207R) averaged −0.063R in the second half. Learning avoids the worst cells;
it does not find persistent winners among these inputs.

## 4. The current model: `day_model.py`

It contains no pattern. Patterns are inputs; the model decides which have earned trading.

- **Ledger:** every signal from every pattern, traded or not, with its day-flat result in R net of cost.
- **Learning:** each pattern | market (FX / metals / indices) | session cell is re-scored on closed signals only.
  `TRADE` needs n ≥ 60, mean − 1.645 × week-clustered standard error > 0, and a positive shrunk mean in the parent
  cell. `PROBATION` = shrunk mean > 0. Otherwise `OFF`.
- **Gate, five bits, only `11111` trades:**

| Bit | Test |
|---|---|
| STOP | stop ≥ 20× spread |
| REACH | target ≤ 0.5× average daily range |
| TIME | ≥ 3 hours before the 1:45 PM Pacific flat, and not 1:45–3:00 PM |
| BUDGET | risk at the stop ≤ the per-trade cap |
| LEARNED | the signal's cell is in `TRADE` status |

Replay on 37,351 seeded signals: the model traded 499 (about 4 a week) at +0.038R, t = 0.6, against −0.056R for taking
everything; 58% of weeks had nothing to trade. One cell is `TRADE` now: Points Boxes P3 | metals | London session,
n = 132, mean +0.341R, lower bound +0.133R. With 58 cells examined, one this strong is about what chance gives, and it
rests on gold and silver futures in a one-way market.

## 5. What is not known

- Whether AMD Gold Swing works (needs a year or more of 5-minute XAUUSD).
- Anything below 1 hour beyond 60 days of history.
- Results on the broker's own quotes and fills (all tests use Yahoo indicative data; futures stand in for gold, silver, indices).
- Whether inputs other than price candles help. **None have been tested**: bond-yield and index-futures moves leading
  currencies intraday, scheduled data releases and their surprise vs forecast, intraday volatility forecasting for stop
  and target sizing, positioning data.

## 6. What I want from you

1. **Challenge the conclusions.** Where could the tests above be wrong or too harsh? Name the specific test and the specific flaw.
2. **Review `day_model.py`** for logic errors, especially the `TRADE` rule: is n ≥ 60 with a one-sided 95% bound too loose
   given ~58 cells are scored every week? Propose a correction for multiple comparisons that stays simple.
3. **Propose at most three intraday inputs that are not candle patterns**, each with: the hypothesis and why it should
   exist, the exact variables, where to get the data, fixed parameters chosen before testing, and how a day-flat account
   would trade it. Candidates to consider: 2-year yield and index-futures moves ahead of FX; reaction to scheduled
   releases; volatility forecasts for sizing.
4. **For each proposal, state what result would make you abandon it.**
5. Do not suggest holding overnight, widening risk limits, or optimising the existing patterns' parameters on the same data.
