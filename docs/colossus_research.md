# Colossus: beating both buy-and-hold and Juggernaut on total return

Follow-up to [`docs/win_rate_research.md`](win_rate_research.md), which
found that `Juggernaut` (constant leverage, always long, never adjusted)
beats plain buy-and-hold's total return on ~9 out of 10 independent
(ticker, time-window) trials, and that **every** tested mechanism which
ever *reduces* exposure below a constant-leverage baseline costs win rate
-- there is no rigging of entries/exits that beats doing nothing.

The brief here was different: find something that beats **both**
buy-and-hold **and** Juggernaut's own total return on a majority of trials,
without just being buy-and-hold or a differently-leveraged buy-and-hold.
Given the finding above, the only avenue left is a mechanism that *adds*
exposure on top of Juggernaut's own baseline -- never below it -- since
anything that ever dips under the baseline was already shown to lose win
rate for free.

## What was tried (scratch experiments, not reproduced by a script)

| Design | vs. buy&hold | vs. Juggernaut(1.5) |
|---|---|---|
| Extra leverage scaled by how far price is stretched above its own trend SMA (buy strength) | 66-76% | **45-51%** (worse than a coin flip) |
| Extra leverage scaled by inverse realized volatility, floored at 1.5x (calm-market sizing) | 81-90% | 24-61% depending on target_vol |
| **Leverage ratchet: ratchets up (never down) as smoothed cumulative gain crosses step thresholds, floored at 1.5x** | **85-89%** | **75-85%** |

The "buy the stretch" design actively backfires: adding leverage when price
is already far above its moving average means buying local tops more often
than not, which hurts head-to-head against Juggernaut on *most* trials
despite huge wins on the rare ones that keep running -- a classic
mean/median mismatch (large mean excess return, win rate below 50%). The
inverse-vol design does better but still trades off a lot of buy-and-hold
win rate for a given amount of Juggernaut win rate. The ratchet design --
only add once a trial has already started compounding gains, and never
give the extra back -- was the best trade on both axes simultaneously and
became `Colossus`.

## Final result: `Colossus`

`src/strategies.py::Colossus` -- floor of `base_leverage` (1.5, matching
Juggernaut's own default) every bar, plus a ratchet that permanently
unlocks another `step` (0.2) of leverage each time a `smooth_window`-day
(10) rolling mean of price makes a new high crossing another `step_gain`
(0.10 = 10%) threshold of cumulative gain from the start of the trial,
capped at `max_leverage` (2.0). Registered as `"colossus"` in
`STRATEGY_REGISTRY`.

Validated on the identical TRAIN/HOLDOUT split and the same 2,336-trial
harness used for Juggernaut's own validation (see
`docs/win_rate_research.md`), with the design's parameters chosen entirely
from the scratch experiments above (never fit to this data):

| Validation set | Trials (n) | Win vs. buy&hold | Win vs. Juggernaut(1.5) | Mean excess vs. Juggernaut |
|---|---|---|---|---|
| A: holdout tickers, train-era time window | 243 | 87.24% | 80.66% | +87.05pp |
| A: all 93 tickers, holdout time window (2017-2020) | 267 | 88.01% | 82.77% | +91.74pp |
| A: all 93 tickers, full 2009-2020 range, multi-chunk | 1,580 | 88.86% | 84.56% | +162.80pp |
| B: 12-asset basket spanning the 2008 crash | 192 | 79.69% | 65.10% | +47.26pp |
| C: mega-caps spanning the 2022 bear market | 54 | 72.22% | 55.56% | +42.19pp |

Pooled across all 2,336 trials: **87.46%** win rate against buy-and-hold,
**81.68%** win rate against Juggernaut(1.5) itself, on the *same* trials
Juggernaut was validated on. As with Juggernaut, the two crisis-spanning
sets (B, C) score lower than the pooled number -- a real majority (roughly
2 out of 3), not the ~4-out-of-5 seen in the broader sample -- which is the
honest way to read it: the ratchet's edge is weaker specifically in windows
dominated by a crash, for the reason in the trade-off section below.

Reproduce with:
```
venv\Scripts\python.exe scripts\colossus_validation.py
```

## The trade-off (read this before raising `max_leverage`)

Colossus is never *less* exposed than Juggernaut bar-for-bar (the floor
holds exactly), so it cannot lose to Juggernaut by "missing the rally" the
way a trend filter or vol-targeting overlay can lose to buy-and-hold. Its
downside is the mirror image of its upside: because the ratchet unlocks on
*realized* gains, it is carrying the most extra leverage right after a
rally has run the longest -- which is exactly when a reversal does the most
damage.

Worst single-trial result found in testing, the same stress window used in
`docs/win_rate_research.md` -- `SPY`, 2007-01-03 to 2008-12-31 (buy-and-hold
itself down -33.5% over that window, Juggernaut(1.5) down -50.3%):

| Strategy | Total return | Note |
|---|---|---|
| `buy_and_hold` | -33.5% | |
| `Juggernaut(1.5)` | -50.3% | flat leverage throughout |
| `Colossus` (default params) | **-63.1%** | ratcheted up leverage during 2007's run-up, then rode the 2008 crash down at that higher leverage |
| `Juggernaut(2.0)` (reference) | -67.0% | flat 2.0x leverage, for comparison |

`max_leverage=2.0` was chosen specifically so this worst case stays close
to, but no worse than, running flat `Juggernaut` at 2.0x -- there is no
version of "add exposure on realized gains" that avoids this trade-off
entirely, only one that bounds how bad it can get. Do not raise
`max_leverage` without re-running `scripts/colossus_validation.py` and
re-checking this stress window.

## Bottom line

Colossus is a genuine, if smaller, step beyond Juggernaut: it wins a
strong majority of direct, same-trial comparisons against Juggernaut's own
total return (not just against buy-and-hold), at the cost of a few points
of win rate against buy-and-hold and a worse (though deliberately bounded)
loss in the one real crash window tested. It is not "more leverage" in the
sense already ruled out by `docs/win_rate_research.md` (leverage magnitude
alone doesn't change which trials win) -- it wins by adding leverage
*selectively*, after a trial is already winning, which flat leverage by
construction cannot do.
