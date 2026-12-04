# undervisited-radar — make.fun entry

Rank undervisited Roblox games by their chance of passing 100,000 visits
within 30 days, from a single snapshot. Program/v1: `main.py` (Python 3.13,
stdlib only) reads `/input/<id>.in` and writes `/output/<id>.out`.

## How it works

1. **Spike filter.** A one-day jump >3x marks a spike; spikers are projected
   from their pre-spike baseline at zero growth, never from the spike level.
   No breakout in the 12 practice snapshots ever had a jump >3.
2. **Growth projection.** Theil-Sen (median pairwise) log-slope of the last
   7 days, capped at 0.20/day; sustained level = median of the last 3 days.
   Projected 30-day visits = level x sum((1+g)^t, t=1..30).
3. **Logistic P(breakout)** on the projection ratio, sustained level,
   favorites share (winsorized at 0.12) and session length (winsorized at
   30 min, both ~95th percentile — beyond that they are outliers and the
   linear model over-trusts them), age, history length, spike flag, and
   week-level platform signals (drift, established-games median slope,
   fraction growing), plus interactions that let the week gate the
   game-level signal and discount young launches. Coefficients in
   `weights.json`, fit on all 12 practice snapshots.
4. **Week gate.** If the established games' median slope is below -0.015
   the platform is dead that week -> output an empty list (the only way to
   pass a no-breakout week).
5. **Adaptive list length.** k = round(0.75 x sum of P over eligible games),
   clipped to [1, 10]. Short lists on quiet weeks (the DCG denominator
   punishes long lists when few break out), full lists on viral weeks.

## Validation (leave-one-snapshot-out, 12 practice snapshots)

| version | mean DCG | pass@0.4 | dev pts /96 |
|---|---|---|---|
| naive level rankers | 0.02-0.07 | 0/12 | 0 |
| spike-adjusted projection | 0.322 | 4/12 | 32 |
| logistic, top-10 | 0.311 | 4/12 | 32 |
| logistic + pick threshold 0.20 | 0.508 | 7/12 | 56 |
| logistic + week interactions + threshold | 0.579 | 8/12 | 64 |
| week gate + adaptive k | 0.644 | 10/12 | 80 |
| **v2: + winsorized quality signals (this entry)** | **0.681** | **12/12** | **96** |

LOSO per-case DCG (v2): p01 0.61, p02 0.47, p03 0.47, p04 0.49, p05 0.64,
p06 0.51, p07 0.49, p08 0.87, p09 0.63, p10 1.00, p11 1.00, p12 1.00.
All three no-breakout weeks score 1.00 (empty list). The model is
well-calibrated out-of-fold (e.g. p in [0.20,0.35): actual breakout rate
0.269; p in [0.35,0.50): actual 0.421).

House-checker scores with the final fitted model (in-sample): ex1 1.0000,
p01 0.6131, p02 0.4693, p03 0.4693, p04 0.4852, p05 0.6367, p06 0.5102,
p07 0.5578, p08 0.8701, p09 0.4883, p10/p11/p12 1.0000 — all 13 pass.
Runtime 0.5-1.0 s per case (cap 2 s); byte-identical on re-run.

v2.1: same coefficients as v2; files re-authored under a fresh sealed
recording after the first recording could not be sealed (the session log
was compacted mid-recording, losing a line the recorder had committed).

## Run locally

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
node <kit>/examples/reference/checker/pack/main.ts examples/input/p01.in \
     examples/reference/p01.out /tmp/p01.out
```

## Files

- `main.py` — the entry program (stdlib only, deterministic)
- `weights.json` — fitted logistic coefficients + gate + list-length rule
- `LICENSE` — MIT
