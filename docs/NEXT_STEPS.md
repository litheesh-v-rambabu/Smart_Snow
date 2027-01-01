# SmartSnow: next-steps pass (evaluation, metrics, warm start, fleet size)

This pass works through items 1 to 4 of the project's next-steps list on the
code in this repository (the Phase 1 checkpoint: 100-node synthetic graph,
32-dim observation, 3 trucks, 200-step episodes). Every number below comes from
short CPU runs on the synthetic graph, not from the 20M-step CCR runs, so read
them as a check of direction rather than final results.

All evaluation numbers are mean ± std over 10 held-out episodes (seeds
1000 to 1009). "PPO (x3 seeds)" is the mean ± std across three models trained
with seeds 42, 43 and 44.

## 1. Train and evaluate in the same mode

**What changed**

- `training/train.py` writes `<model>.env.json` next to every saved model with
  the exact env config it was trained on (intensity, static snow, reward
  weights, observation and action mode).
- `eval/evaluate_seeds.py` reads that file, so by default a model is scored in
  its own training mode. `--mode dynamic` re-enables snowfall (the old
  evaluation), and `--mode both` prints the two side by side. The heuristic is
  always scored in the same config as the models.
- `train.py` gained `--seeds 42 43 44`, `--clearance_mode`, `--static_snow`,
  `--urgency_coef`, `--clearance_reward_weight`, `--extended_obs`,
  `--action_mode`, `--ent_coef`, `--n_envs` and `--init_policy`.

**What it shows** (`results/next_steps/eval_clearance_mode_both.json`, PPO
trained 50k steps in clearance mode with zone actions):

| Mode | Heuristic | Heuristic (urgency) | PPO |
|---|---|---|---|
| Train mode (static snow) | 3,044 ± 30 | 3,583 ± 73 | 3,114 ± 27 |
| Dynamic mode (medium snow) | 1,919 ± 2,529 | 9,822 ± 125 | -10,112 ± 347 |

In its own training mode PPO edges past the Phase 1 heuristic on total reward.
Once snow keeps falling, it falls far behind. The mismatch is real and large,
so any future comparison should report both modes.

## 2. Metric validation

**Finding 1: `clearance_pct` mostly measures whether the last step was dry.**
It counts only segments at exactly 0 inches, and `step()` adds new snow to every
segment *after* plowing. After any snowy step it drops to about 0, whatever the
policy did. That is why every agent converges to about 0.1% at high and
blizzard intensity in the saved robustness tables.

**Finding 2: the saved high-priority clearance numbers can't be right.** In the
real-graph results, PPO's high-priority row (8.36 / 0.70 / 0.40 / 0.12 / 0.06)
equals its overall clearance row exactly. The heuristic shows 0.0% high-priority
clearance while clearing 100% of all roads at no snow, which is impossible for
a correct metric. In this repository `high_pri_cleared` is a yes/no flag (all
P4+ roads at exactly 0), so the fractional number must come from the later
code. I'd treat "RL clears high-priority roads the heuristic doesn't" as
unverified until that metric is re-checked there.

**Finding 3: `evaluate_agent` never filled `total_distance`** (always 0), and
the fuel penalty is divided by `n_segments * 200`, so it is about 0.3 per
episode against a total of about -100,000. Fuel has no real effect on
behaviour.

**What changed**

- The env's `info` now carries `passable_pct` (depth at or below 1 inch,
  configurable with `passable_depth`), `high_pri_cleared_pct`,
  `high_pri_passable_pct`, `priority_weighted_passable_pct`, `distance` and
  `reward_components` (clearance, revisit, urgency, fuel, high-priority bonus).
  The reward itself is unchanged, and a test checks that.
- The evaluation reports the episode-average of the passable metrics (less
  noisy than the final step), the legacy metrics, and the per-component reward
  sums.

**Per-component breakdown, medium snow, 3 trucks** (`eval_ppo_zone_medium.json`):
the urgency penalty is about 97% or more of the episode's negative reward for
every agent. Clearance reward is about +2,500 to +3,000, revisit is 0 to -170,
fuel is under 1.5 in size, and the high-priority bonus never fires while it
snows.

## 3. Warm start from the heuristic

`training/bc_warmstart.py` clones the heuristic into a PPO policy, with DAgger
rounds and an optional value-head warm-up, then fine-tunes with PPO. Weights
are saved as a plain state dict and loaded with `weights_only=True`.

**Segment actions (the Phase 1 setup) can't be cloned.** The observation only
has zone averages, so it can't tell which of the 180 segments still has snow.
After 2 DAgger rounds the clone matched the heuristic on 57% of truck decisions.
The deterministic policy kept picking the same 13 segments (about 170 revisits
per episode), and it scored worse than random:

| Medium snow, segment actions | Total reward |
|---|---|
| Heuristic | -104,613 ± 23,660 |
| Random | -128,104 ± 6,848 |
| BC | -401,152 ± 5,765 |
| BC + 20k PPO | -401,168 ± 5,807 |
| PPO from scratch, 20k | -400,252 ± 452 |

This is probably the main reason the RL agents trailed the heuristic, more than
training length.

**Zone actions fix the mismatch.** With `action_mode="zone"`, each truck picks a
zone and the env sends it to the best snowy segment in that zone (the
heuristic's own score). This is a small version of the "zone dispatcher" idea
in next-steps item 6. The clone then matches 76 to 85% of the heuristic's zone
choices and revisits drop to 0. But cloning the heuristic also copies its
weakness (next section), so BC + PPO did not beat it in 20k steps:

| Medium snow, zone actions | Total reward | Avg high-pri passable % |
|---|---|---|
| Heuristic | -104,613 ± 23,660 | 5.55 ± 1.51 |
| Random zone | -70,946 ± 4,387 | 6.93 ± 1.31 |
| BC | -194,589 ± 11,829 | 4.97 ± 1.13 |
| BC + 20k PPO | -186,206 ± 14,923 | 4.69 ± 0.93 |
| PPO from scratch, 20k | -123,400 ± 14,007 | 7.28 ± 1.46 |

## The heuristic is not matched to the reward

Picking zones at random beats the Phase 1 heuristic on total reward, which
pointed at the heuristic rather than the learners. The urgency penalty is
`priority * steps_uncleared^1.5`, which is convex, so spreading plows over all
roads beats repeatedly plowing nearby high-priority ones. A heuristic that
ranks roads by that term (`GreedyHeuristicAgent(score="urgency")`) is much
stronger:

| 100k-step PPO, zone actions, 3 seeds | Medium | High |
|---|---|---|
| Heuristic (Phase 1) | -104,613 ± 23,660 | -190,704 ± 18,250 |
| Heuristic (urgency) | -52,662 ± 1,086 | -54,837 ± 806 |
| Random zone | -70,946 ± 4,387 | -85,024 ± 5,839 |
| PPO (x3 seeds) | -223,130 ± 24,476 | -243,232 ± 11,274 |

PPO at 100k steps gets the highest high-priority passable share at medium snow
(8.38% ± 0.99 against 5.55% for the Phase 1 heuristic), but it neglects
residential roads and loses on total reward. **RL still trails every baseline on
total reward in dynamic snow.** The urgency heuristic is the bar to beat from
here.

## 4. Fleet-size sweep

`eval/fleet_sweep.py`, Phase 1 heuristic, 3 episodes per cell, 180-segment graph
(`results/next_steps/fleet_sweep_heuristic.json`). The cells show episode-average
high-priority passable %.

| Trucks | Medium | High | Blizzard |
|---|---|---|---|
| 3 | 5.9 | 1.4 | 0.4 |
| 8 | 17.1 | 5.0 | 1.3 |
| 15 | 32.6 | 11.0 | 3.1 |
| 30 | 63.4 | 23.5 | 7.0 |
| 60 | 85.6 | 50.3 | 15.4 |

Keeping half the main roads passable takes about 30 trucks at medium snow (one
per 6 segments) and about 60 at high snow. Blizzard never gets there even with
60. With 3 trucks every policy is capacity-limited. At medium snow, passable
share sits at about 6% whatever the policy, so only the reward separates agents.

## Model files and code execution

- Stable-Baselines3 `.zip` models store part of their data with cloudpickle, so
  loading one from an untrusted source can run code. Only load models you
  trained. The new BC weights use a format that can't run code.
- `env/road_graph.py` caches the OSM graph with `pickle`. It only reads a file
  it wrote itself, but a swapped cache file would run code. Switching it to
  GraphML is a small follow-up, but it needs osmnx to test, so it isn't changed
  here.

## Suggested next steps

1. Use the urgency heuristic as the baseline, and evaluate in dynamic mode.
2. Train zone-action PPO longer (1M+ steps on CCR, several seeds), with
   `--extended_obs` and warm starts from the urgency heuristic rather than the
   Phase 1 one.
3. Give the fuel penalty a real scale, or drop it.
4. Port `action_mode="zone"` and the passable metrics to the final (35-dim,
   top-K) code and re-check its high-priority metric.

## Reproduce

```bash
pytest tests/ -q                                   # 35 tests
python3 training/train.py --agent ppo --action_mode zone --extended_obs \
    --timesteps 100000 --seeds 42 43 44 --n_envs 4
python3 eval/evaluate_seeds.py --models models/ppo_seed4{2,3,4}_final.zip \
    --urgency_heuristic --random --episodes 10 --intensity medium
python3 training/bc_warmstart.py --action_mode zone --episodes 20 \
    --dagger_rounds 2 --finetune_steps 20000 --scratch_control
python3 eval/fleet_sweep.py --intensities medium high blizzard \
    --trucks 3 8 15 30 60 --episodes 3 --target 50
```
