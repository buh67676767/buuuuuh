# Running Juggernaut live (paper) on Alpaca

`src/live_trading.py` checks an Alpaca account once and places at most one
rebalancing order to bring it back to `Juggernaut`'s target: `leverage *
equity` held in one symbol. There's no continuous process to run --
Juggernaut has no entry/exit logic, so the only "trading" is periodically
correcting drift between the target and what's actually held. Run it once a
trading day; see the Task Scheduler section below.

**Safety defaults**: the script talks to Alpaca's **paper** (fake-money)
endpoint unless you pass `--live` *and* set `ALPACA_CONFIRM_LIVE=yes-i-understand`
in the environment -- two separate, deliberate steps. Follow this guide
exactly as written and you will never touch a real account.

## 1. Create an Alpaca account and get paper API keys

1. Go to Alpaca's site and sign up (this step is yours to do -- an API key
   is a credential, so it isn't something this assistant can create or enter
   for you).
2. Once logged in, make sure you're looking at the **Paper Trading**
   dashboard (Alpaca's UI has a live/paper toggle -- confirm it says Paper
   before continuing).
3. Go to the API Keys section and generate a new **paper** key pair. You'll
   get an API Key ID and a Secret Key -- the secret is only shown once, so
   copy both somewhere safe immediately.

## 2. Configure this project

1. In the `trading-lab` folder, copy `.env.example` to `.env` if you haven't
   already (it's git-ignored, so this never gets committed).
2. Open `.env` and fill in the two Alpaca lines with the paper keys from
   step 1:
   ```
   ALPACA_API_KEY=your-paper-key-here
   ALPACA_SECRET_KEY=your-paper-secret-here
   ```
3. Install the new dependency (already done in this project's own `venv`,
   but needed if you set up a fresh environment):
   ```
   venv\Scripts\pip install -r requirements.txt
   ```

## 3. Test it with `--dry-run`

This computes what order it *would* place without actually submitting
anything -- always do this first:
```
venv\Scripts\python.exe -m src.live_trading --symbol SPY --leverage 1.5 --dry-run
```
Expect one of:
- `{'action': 'would_submit', 'symbol': 'SPY', 'side': 'buy', 'notional': ...}` --
  it would buy (since your paper account starts flat, with all cash).
- `{'action': 'skipped', 'reason': 'market is closed', ...}` if you run it
  outside trading hours.

If instead you get a `RuntimeError` about missing keys, re-check step 2.

## 4. Place the first real (paper) order

Once the dry run looks right, drop `--dry-run` to actually submit the order
in your paper account:
```
venv\Scripts\python.exe -m src.live_trading --symbol SPY --leverage 1.5
```
Check it landed by logging into Alpaca's paper dashboard, or by running the
dry-run command again -- it should now report `'reason': 'within rebalance
band'` since the position matches the target.

## 5. Schedule it to run automatically, once a trading day

This repeats the check/rebalance daily, matching how Juggernaut was
designed and backtested (daily bars) -- via Windows Task Scheduler:

1. Open **Task Scheduler** (Start menu -> type "Task Scheduler").
2. **Action -> Create Task...** (not "Create Basic Task" -- the full dialog
   gives more control).
3. **General tab**: name it e.g. `Juggernaut Alpaca Rebalance`. Under
   "Security options", select "Run whether user is logged on or not" if you
   want it to fire even when you're not signed in (it will prompt for your
   Windows password once, to save).
4. **Triggers tab -> New...**: Daily, starting at a time a few minutes after
   US market open (9:30am ET) to ensure liquidity -- e.g. 9:35 AM in your
   local timezone's ET-equivalent. It will simply skip itself (see the
   `'reason': 'market is closed'` result) on weekends/holidays, so a daily
   trigger is fine even though markets aren't open every day.
5. **Actions tab -> New...**:
   - Program/script: the full path to this project's venv Python, e.g.
     `C:\Users\sebas\Documents\Ai projects\projects\trading-lab\venv\Scripts\python.exe`
   - Add arguments: `-m src.live_trading --symbol SPY --leverage 1.5`
   - Start in: the project folder, e.g.
     `C:\Users\sebas\Documents\Ai projects\projects\trading-lab`
     (required -- without this, `-m src.live_trading` won't find the
     package, and `.env` won't be found either).
6. **Conditions/Settings tabs**: on the Settings tab, consider checking "Run
   task as soon as possible after a scheduled start is missed" in case your
   machine is asleep at 9:35am.
7. Save, then right-click the task -> **Run** once to test it fires
   correctly outside of the Task Scheduler's own wait for the next trigger
   time. Check Task Scheduler's "Last Run Result" column, or redirect output
   to a log file by wrapping the command (Action: `cmd.exe`, Arguments:
   `/c "C:\...\venv\Scripts\python.exe -m src.live_trading --symbol SPY --leverage 1.5 >> live_trading.log 2>&1"`)
   if you want a persistent log to check later instead of relying on Task
   Scheduler's own history.

## What this does *not* model (read before trusting the live numbers)

- **No margin interest.** The backtest only charges commission + slippage
  per trade; it doesn't model the ongoing cost of the borrowed 0.5x (or
  more) of equity. A live/paper margin position accrues interest in reality
  that nothing here accounts for -- expect live performance to run somewhat
  behind the backtest for this reason alone.
- **Daily checks, not continuous risk management.** If SPY gaps down hard
  overnight, the position isn't adjusted until the next scheduled run --
  same assumption the backtest itself makes (daily bars, no intraday
  stop-outs), so this is consistent, not a new gap, but worth remembering.
- **This is still the same trade-off documented in
  [`docs/win_rate_research.md`](win_rate_research.md)**: it should beat
  plain buy-and-hold on this symbol most of the time, by a meaningful
  margin, but it is *less consistent* year to year and loses by more on the
  trials where it loses. A short live/paper run proves nothing either way
  about the 9-out-of-10 claim -- that only shows up over many independent
  trials, not one live account.
