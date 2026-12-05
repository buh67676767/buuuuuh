# Running Colossus live (paper) on Alpaca

`src/live_trading.py` checks an Alpaca account once and places at most one
rebalancing order to bring it back to `Colossus`'s current target:
`leverage * equity` held in one symbol, where `leverage` starts at
`base_leverage` and ratchets permanently upward as the symbol's own
cumulative gain (since this account started trading it) crosses `step_gain`
thresholds, capped at `max_leverage` -- see
[`docs/colossus_research.md`](colossus_research.md) for the strategy
itself. There's no continuous process to run: each invocation re-fetches
price history, recomputes today's target leverage, and corrects drift
between that target and what's actually held. Run it once a trading day;
see the Task Scheduler section below.

**The ratchet's anchor date.** Colossus's leverage depends on cumulative
gain "since the start of the trial" -- for a backtest that's the first bar
of the window; for a live account it's the day you first ran this script
for a given symbol, which gets written to `data/colossus_live_state.json`
the first time and reused on every later run (so the ratchet doesn't reset
to base_leverage every day). To intentionally reset it -- e.g. you want to
treat "today" as a fresh start -- delete that symbol's entry from
`data/colossus_live_state.json` (or delete the whole file to reset every
symbol); the next run will re-anchor to that day.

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
venv\Scripts\python.exe -m src.live_trading --symbol SPY --dry-run
```
Expect one of:
- `{'action': 'would_submit', 'symbol': 'SPY', 'side': 'buy', 'notional': ..., 'leverage': 1.5, 'entry_date': '...'}` --
  it would buy (since your paper account starts flat, with all cash; on the
  very first run `leverage` is always `base_leverage`, 1.5, since the
  ratchet hasn't had any time to unlock a step yet).
- `{'action': 'skipped', 'reason': 'market is closed', ...}` if you run it
  outside trading hours.

All of Colossus's parameters have defaults matching
`docs/colossus_research.md` (`base_leverage=1.5`, `step_gain=0.10`,
`step=0.2`, `max_leverage=2.0`, `smooth_window=10`) and can be overridden,
e.g. `--max-leverage 1.5` to disable the ratchet's ceiling increase
entirely and run it closer to plain Juggernaut. Run
`venv\Scripts\python.exe -m src.live_trading --help` to see all of them.

If instead you get a `RuntimeError` about missing keys, re-check step 2.

## 4. Place the first real (paper) order

Once the dry run looks right, drop `--dry-run` to actually submit the order
in your paper account:
```
venv\Scripts\python.exe -m src.live_trading --symbol SPY
```
Check it landed by logging into Alpaca's paper dashboard, or by running the
dry-run command again -- it should now report `'reason': 'within rebalance
band'` since the position matches the target.

## 5. Schedule it to run automatically, once a trading day

This repeats the check/rebalance daily, matching how Colossus was
designed and backtested (daily bars) -- via Windows Task Scheduler:

1. Open **Task Scheduler** (Start menu -> type "Task Scheduler").
2. **Action -> Create Task...** (not "Create Basic Task" -- the full dialog
   gives more control).
3. **General tab**: name it e.g. `Colossus Alpaca Rebalance`. Under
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
   - Add arguments: `-m src.live_trading --symbol SPY`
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
   `/c "C:\...\venv\Scripts\python.exe -m src.live_trading --symbol SPY >> live_trading.log 2>&1"`)
   if you want a persistent log to check later instead of relying on Task
   Scheduler's own history.

**If you already had a Juggernaut task set up**: the old `--leverage 1.5`
flag no longer exists (it's been replaced by Colossus's own parameters,
all defaulted). Open the existing task's **Actions** tab and edit the
"Add arguments" field to drop `--leverage 1.5`, leaving just
`-m src.live_trading --symbol SPY` (or rename the task itself to
`Colossus Alpaca Rebalance` while you're there) -- nothing else about the
schedule needs to change.

## 5b. Or: run it via GitHub Actions instead of Task Scheduler

`.github/workflows/colossus-rebalance.yml` does the same daily job as the
Task Scheduler setup above, but from a GitHub-hosted runner instead of your
own machine (so it still fires even if your PC is off). Setup:

1. Push this repo to GitHub if it isn't already there.
2. In the repo's **Settings -> Secrets and variables -> Actions**, add two
   repository secrets: `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (the same
   paper-account values from your `.env`).
3. In **Settings -> Actions -> General -> Workflow permissions**, select
   **"Read and write permissions"**. This is required: the workflow commits
   `data/colossus_live_state.json` back to the repo after every run (see
   below), and the default token is read-only on some repos/orgs.
4. That's it -- the workflow runs daily on its own `cron` schedule, or
   trigger it manually from the repo's **Actions** tab (**Colossus Alpaca
   Rebalance** -> **Run workflow**) to test it immediately.

**Why it commits a file back.** A GitHub-hosted runner is a fresh,
throwaway checkout every time -- nothing written during a run survives
unless it's explicitly saved somewhere. Colossus's ratchet anchor date
(`data/colossus_live_state.json`, see above) has to persist across days for
the ratchet to work at all, so the workflow's last step commits that file
back to the repo whenever it changes (in practice: once, the very first
time it runs for a symbol -- after that the file's content stops changing,
so there's nothing to commit on later runs). If you ever see the workflow
fail on the `git push` step, it's almost always the permissions setting in
step 3 above.

**If you had the old Juggernaut workflow running**: this file replaces
`.github/workflows/juggernaut-rebalance.yml` (renamed, and the command no
longer passes `--leverage 1.5`) -- no action needed on your end beyond
pulling this change and completing step 3 above, since the old workflow
never needed write access.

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
  [`docs/colossus_research.md`](colossus_research.md)**: it should beat
  both plain buy-and-hold and flat Juggernaut on this symbol most of the
  time, by a meaningful margin, but it is *less consistent* than either and
  loses by more than Juggernaut specifically in a crash that follows a
  run-up (it will have ratcheted up leverage right beforehand). A short
  live/paper run proves nothing either way about the pooled win-rate
  numbers -- those only show up over many independent trials, not one live
  account.
- **The ratchet only unlocks, it never un-locks.** If this account's
  leverage ratchets up and then the position gives back most of that gain,
  it stays at the higher leverage (by design -- see
  `docs/colossus_research.md`). That is not a bug to "fix" by restarting
  the script; it is the strategy. Only deleting the symbol's entry in
  `data/colossus_live_state.json` resets it, and doing so is a deliberate
  choice to start a fresh ratchet, not something to do reflexively after a
  drawdown.
