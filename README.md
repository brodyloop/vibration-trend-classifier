# vibration-trend-classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/brodyloop/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/brodyloop/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration trend classifier for the [make.fun vibration trend classification bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): one program reads an irregularly sampled vibration series and reports its trend (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) plus the onset time of any change.

## How it classifies

All analysis is in log10 amplitude space, where multiplicative changes are additive and medians stay robust to heavy tails and correlated noise.

1. **Inactive floor** — low readings logged while the machine is idle are dropped: the widest gap in the sorted log values, accepted only when the low cluster sits far below the rest (>1.2 dex between cluster medians) or recurs interleaved in time with active readings, so a genuine pre-change baseline is never mistaken for floor.
2. **Rules A / B** — fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`, regardless of shape.
3. **Glitches** — isolated single readings far from a rolling median are removed; runs of deviating readings are real features, not glitches.
4. **Model comparison on ~0.75-day median bins** — spike (elevated interval with a sustained recovery), rise (constant, then a rising line fitted in *linear* amplitude space, where the kink is sharp; onset is where that line meets the baseline), and step (two constant levels with an abrupt jump). The rise/step split uses the log-space post trend: a rise keeps climbing through the end, a step flattens at its plateau.
5. **Confirmation** — a change needs ≥6 readings spanning ≥10 days before onset and ≥7 readings spanning ≥14 days after it; a departure confined to the last 2–6 readings is `insufficient_data` (rule C), unless the tail merely returns to an earlier regime.

Deterministic (no randomness, no wall clock), so two executions write the same bytes.

## Measured

On the kit's 8 public examples, checked with the house checker: **8/8 pass** (dev-1 sustained_rise onset 44.14 vs 42.09 expected, dev-4 step_stable 73.96 vs 74.09, dev-6 step_stable 51.29 vs 50.99, dev-7 spike_recovery 38.99 exact). Whole dev run takes ~0.08 s; a 30,000-reading series classifies in ~0.15 s, far under the 1.2 s per-case cap.

## Run it

```sh
python3 main.py
```

It reads one JSON line per case from `MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"label": ..., "onset_time": ...}` per case to `MAKEFUN_OUTPUT_DIR` (default `/output`), same stem. Python 3.13 standard library only, no dependencies, no network.
