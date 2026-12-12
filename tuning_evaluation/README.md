# Tuning and evaluation

These scripts test agents using either the professor's game logic or the separate
hard variant. They run games faster than real time without starting the server or opening the browser. The
results help us develop the agents. The reserved-seed final comparison is
complete; selected live-server checks remain useful because real-time network
scheduling can differ from the fast runner.

## How the fast runner relates to the servers

- The professor's live server and the custom server's standard mode use the
  professor's game rules. The custom server subclasses the professor's server and adds a different viewer, browser controls, automatic
  agent launching, pause and resume, optional start wave and wave cap, history,
  and visual overlays. These make the game easier to play and inspect.
- Neither live server is sped up by default: both run at 30 simulation ticks per
  second in real time. The custom viewer's visual effects do not change game rules.
- The tuning scripts do **not** start either server. Standard
  mode uses `SpaceInvaders` from `professor_interface/server/logic.py`; hard mode
  uses `HardSpaceInvaders` from `hard_game/logic.py`. They apply
  actions and advance each tick by 1/30 simulated second without waiting 1/30 real
  second, so wall-clock execution is faster. This is a runner or adapter, not a
  separate real-time server.
- Standard mode keeps the professor's game logic. Hard mode adds the documented
  progression and continuous formation phase; it retains the other game rules.
  Seed selection, action timing, training rewards and stopping limits are added by
  our runner. PPO's reward is a training signal and does not change the game score.
- A fast-run result is not proof of the same result over a live WebSocket: agent
  and server scheduling can change when actions arrive. `tests/compare_servers.py`
  compares the two live servers in standard mode; it does not compare the fast
  runner with a live server or run hard mode on the professor's server. Check
  selected fast and live runs separately and report any differences.

## Run the scripts

From the repository root, activate the virtual environment and run:

```bash
# Weighted centroid: tune and select a configuration
caffeinate -i python tuning_evaluation/centroid_tuning.py --workers 4

# Simple centroid: tune and select a configuration
caffeinate -i python tuning_evaluation/simple_centroid_tuning.py --workers 4

# PPO: train and compare initial configurations
caffeinate -i python tuning_evaluation/ppo_tuning.py
```

`caffeinate -i` prevents idle system sleep on macOS while a command runs; omit it
on other systems. The two centroid scripts run several games at once using worker
processes and show progress. PPO runs candidates and their tuning games sequentially.

All three tuning scripts write a new JSON file in
`tuning_evaluation/results/` **after completion** and accept `--output path.json`
and `--smoke`. They do not overwrite existing results; smoke checks are not
evaluations. Interrupted runs do not automatically resume. Git ignores tuning results, while
trained models in `tuning_evaluation/saved/models/` can be committed for the report and submission.
Scripted results record source hashes; PPO results record model hashes, settings when
available and library versions. Record the code revision for every experiment.

## Select the difficulty

The centroid tuning scripts default to `--difficulty standard`; add
`--difficulty hard` to tune their hard-mode settings. The PPO tuning script
always runs both modes. Direct PPO training still accepts a difficulty option.
For example:

```bash
python tuning_evaluation/centroid_tuning.py --difficulty hard --workers 4
python -m tuning_evaluation.ppo_helpers.train --output tuning_evaluation/saved/models/ppo-hard.zip --difficulty hard
```

Results and new PPO training settings record the selected difficulty. Use the
last command to train a separate model on hard mode. Use the same game seeds and limits when
comparing modes, and report that hard mode also fixes formation-motion jumps.
See the [complete progression rules](../README.md#hard-mode).

## Shared protocol and seed policy

A seed is a number that controls the game's randomness. Different seeds give us
different games. Use the same game seeds when comparing agents. If an agent also
uses randomness, record its seed too.

`common.py` defines three separate seed groups:

| Group | Game seeds | Purpose |
|---|---|---|
| **Training** | 0–999 | Games sampled while training PPO |
| **Development** | 1000–1999 | Tune settings and make decisions; never use as the final test |
| **Final evaluation** | 2000–2999 | Reserved for final comparison after decisions are fixed |

The centroid scripts use 1000–1029 for the initial search and 1100–1129 for
refinement. PPO uses 1000–1029 to compare candidates. These are development
seeds; the tuning scripts select a winner directly from those runs. The fixed
agents were compared on final seeds 2000–2099 for the report. There is no
additional automatic development evaluation after selection.

PPO learning curves use development seeds 1030–1034; these checkpoints are for
diagnosis only and do not choose a configuration or model. The final comparison
uses the first 100 reserved seeds, 2000–2099.

The random agent has its own random-number generator; record its seed when
evaluating it. PPO records its training seed separately; deterministic tuning
games add no action-sampling seed.

Centroid tuning scripts stop after refinement, and PPO tuning stops after
candidate selection. The final comparison is run separately.
If final results lead us to change an agent, use
a fresh final set to assess the revised agent. Seed 42 in
play commands is just an example. The professor's original tests use their own
seeds and are not part of the evaluation.

All tuning games start at wave 1 and use the selected game logic. The centroid
agents can act once per tick. PPO chooses once every three ticks,
issuing at most one action on the first tick. Every tick still advances 1/30
simulated second. This decision-frequency difference is part of the agents and
should be reported when comparing them. Tuning games stop on defeat, after 200
waves cleared or at 200,000 ticks. PPO training has a separate 50-wave cap.
`common.py` runs the simple centroid; the weighted agent has its own
runner, and PPO uses a Gymnasium adapter.

For each tuning game, the results include its seed, ending, score, waves
cleared, lives lost, ticks, moves and shots. The summaries include averages, sample
standard deviations, ranges and counts, plus the settings and environment used.

The same seed starts the game with the same random state, but different actions
can lead to different events. The server and agent also run independently, so
real-time connection timing may change results. Repeat selected games through
the professor's server and report any differences from these fast runs. One
real-time PPO check on seed 2069 matched between the professor and custom
standard servers; this single-seed check is not a full reproducibility study.

## Final evaluation

Run the all-agent comparison after fixing policies and settings:

```bash
python tuning_evaluation/final_evaluation.py
```

By default, it compares Random, Simple centroid, Weighted centroid and PPO on
the same 100 final seeds (2000–2099), in standard and hard modes. Each episode
starts at wave 1 and ends on defeat, at 200 waves cleared or after 200,000 game
ticks. The random policy's own seed equals that episode's game seed. PPO acts
once every three game ticks; the scripted agents act every tick. Results include
every game's score, waves cleared, lives lost, tick count, moves, shots, ending
and seeds, plus means, sample standard deviations, ranges and counts.

The script writes one JSON result file and generates four SVG figures:

- `agent-pipeline.svg`: the shared observation, policy, action and game-logic path.
- `game-behaviour.svg`: ship and alien target positions in one example run.
- `final-comparison.svg`: every seed's score, waves and lives lost, with spread.
- `outcome-diagnostics.svg`: defeat, cap and tick-limit counts for each agent.

PPO tuning separately produces `ppo-learning-curve.svg`. Checkpoint outcomes are
measured every 50,000 decisions on development seeds 1030–1034 and are not used
to select the final checkpoint. Every report figure needs a caption and a short
discussion of what it shows. Final evaluation seeds must not be used to change
agents or protocol; if they are, reserve a fresh final set for the changed work.

## Selected configuration files

After a complete centroid tuning run, the selected settings are written to `tuning_evaluation/saved/configurations/centroid_standard.json`,
`tuning_evaluation/saved/configurations/centroid_hard.json`, `tuning_evaluation/saved/configurations/simple_centroid_standard.json`
or `tuning_evaluation/saved/configurations/simple_centroid_hard.json`, depending on the agent and mode.
The full run remains in `tuning_evaluation/results/`. Selected configuration files
can be committed; the detailed results are Git-ignored.

Smoke runs never save selected configurations. Files are not overwritten on a
repeat run: provide both `--output` and `--configuration-output` paths as needed.
The custom interface automatically loads the selected settings matching its
difficulty. A separately launched agent loads standard settings by default; pass
`--difficulty hard` for the hard-mode server. CLI parameter options can override
those settings; use `--equal-weight` to override the weighted centroid's offset.

## Agent parameters and what we tune

| Agent | Behaviour or training parameters | Tuned here and why |
|---|---|---|
| Random | No behaviour settings; its separate random generator uses the game seed | Nothing: it is the unchanged baseline |
| Simple centroid | Selected shooting distance 1.9 cells; movement tolerance 0.8 cells in both modes | Both: test when to shoot and how close to follow the mean |
| Weighted centroid | Standard: 1.9 / 0.4 / 1; hard: 2.2 / 0.2 / 4 (distance / tolerance / offset); exponent fixed at 1 | Distance, tolerance and offset/equal weighting: test interception, positioning and relative influence of low aliens |
| PPO | Training, PPO optimiser, network, reward and game settings below | Gamma and learning rate only: test the value of future rewards and update size using three configurations |

PPO's reward, input features, network size, three-tick decision interval and
remaining training settings are fixed during a tuning run. The candidate list
is `PPO_CONFIGURATIONS` in `ppo_tuning.py`. Each candidate is trained with seeds
11, 12 and 13 by default, then evaluated on the same 30 development game seeds.
The candidate summary pools all 90 games and also keeps each training run's
summary so variation between training seeds remains visible.

## Weighted centroid

The agent holds during dives, shoots nearby divers and otherwise follows the
height-weighted alien centroid. Selected standard settings are shooting distance 1.9,
tolerance 0.4 and weight offset 1; hard settings are 2.2, 0.2 and 4. See the [design record](../docs/agent-design.md).

1. Test 96 combinations: shooting distance 1.2–2.6 in steps of 0.2; movement
   tolerance 0.3, 0.5 or 0.7; weight offset 1, 2 or 4, or equal weights. The
   current 1.9 distance is not separately included in this initial grid.
2. Refine the five best: test distance and tolerance at each selected value and
   ±0.1 while retaining its weight choice. Remove invalid and duplicate combinations.
3. Select the best refined configuration and save its settings.

Rank configurations by: (1) the highest percentage reaching the cap and (2) the
fewest lives lost on average. When none of a configuration's runs reach the cap,
use the highest mean waves and then score to distinguish otherwise tied results.
For cap-reaching configurations, the next measure is the fewest mean ticks among
capped games. Break remaining ties by lower distance, tolerance and weight offset,
in that order; equal weighting comes before numeric offsets. This makes the hard
mode search informative even when every game ends before the cap.

The selected values are **1.9 / 0.4 / 1** for standard and **2.2 / 0.2 / 4**
for hard mode. A new search uses the parameter grid and seed policy above.

## Simple centroid

This baseline tracks the unweighted centroid, moves even during dives, shoots
when no alien dives and shoots only nearby divers during attacks. Shooting has
priority over movement. Its selected settings in both modes are distance 1.9 and tolerance 0.8.

1. Test 24 combinations: shooting distance 1.2–2.6 in steps of 0.2 and tolerance
   0.3, 0.5 or 0.7.
2. Refine the top five with distance and tolerance offsets of -0.1, 0 and +0.1;
   remove invalid and duplicate combinations.
3. Select the best refined configuration and save its settings.

Rank configurations by: (1) the highest percentage reaching the cap, (2) the
most waves cleared on average, (3) the fewest lives lost on average, (4) the
highest average score, then (5) the fewest ticks on average among games that
reached the cap. Break remaining ties by lower distance, then lower tolerance.
Waves and score help distinguish agents that lose before reaching the cap.

The script saves its selected configuration; the custom interface loads the
matching file at launch. Separate launches default to standard and support
`--difficulty hard`, `--shoot-distance` and `--centroid-tolerance`.

## Random baseline

The supplied random agent has **no behaviour parameters to tune**, so it has no
tuning script. Include it in the final comparison and record both the game seed
and the random agent seed.

## PPO

Install the optional dependency with `python -m pip install -e '.[ppo]'`.

- `python -m tuning_evaluation.ppo_helpers.train --output tuning_evaluation/saved/models/my-ppo.zip` trains a new model and
  saves its settings alongside it. Output files are never intentionally overwritten.
- `python tuning_evaluation/ppo_tuning.py` runs the full workflow for both difficulties:
  it trains three configurations with three seeds each, evaluates them on seeds
  1000–1029, selects settings, then retains the best evaluated seed model from
  the winning configuration for each mode. It saves
  two final model archives plus one combined results JSON. Candidate checkpoints
  are temporary. Use `--training-decisions` to change the PPO decision budget
  per model. The default run evaluates 270 development games per mode and
  records deterministic learning-curve evaluations every 50,000 decisions on
  seeds 1030–1034. It makes one learning-curve figure after training.
- The current candidates are `(gamma, learning rate)` = `(0.995, 0.0003)`,
  `(0.990, 0.0003)` and `(0.995, 0.0001)`. These are three explicit combinations,
  not a full grid. Each is trained with the same three training seeds and ranked
  over its 90 development games. Selection uses highest cap rate, then most
  average waves, fewest average lives lost, highest average score and fewest
  average ticks among capped games; exact ties retain candidate order. Each
  candidate's result also includes per-training-seed summaries.
- After selecting settings independently for each mode, the script keeps the
  best of its three evaluated training-seed checkpoints for that configuration.
  It writes `tuning_evaluation/saved/models/ppo-standard.zip` and `tuning_evaluation/saved/models/ppo-hard.zip`, plus one JSON
  settings file beside each model.
- `--smoke` runs a tiny workflow check, not an evaluation. Results are saved as
  JSON under `tuning_evaluation/results/` by default, including each game and its
  ending. Tuning games use the standard 200-wave and 200,000-tick limits.

### Settings and tuning scope

The table lists the choices that shape PPO training. **Tuned** means the current
tuning script compares that setting; **fixed** means it stays the same across
candidates. A command-line option can change a setting without making it part of
the tuning search.

| Setting | Initial value | Status | How it is set |
|---|---:|---|---|
| Training decision budget | 500,000 PPO decisions requested per model (actual count rounds up to a complete 1,024-decision rollout) | Fixed for comparisons; command-line adjustable | `--training-decisions` in the all-in-one tuning script; `--steps` in direct training |
| PPO training seed | 11, 12 and 13 for candidates | Three independent runs per candidate; retain the best evaluated seed for each selected configuration | `TRAINING_SEEDS` in `ppo_tuning.py`; `--seed` in direct training |
| Discount factor, gamma | 0.995 | **Tuned**; candidates also include 0.990 | `PPO_CONFIGURATIONS` |
| Learning rate | 0.0003 | **Tuned**; candidates also include 0.0001 | `PPO_CONFIGURATIONS` |
| Entropy coefficient | 0.01 | Fixed | `--entropy` for direct training |
| Policy and value network | Separate MLPs, each with two 64-unit hidden layers | Fixed in tuning | `--hidden` changes both layer widths for direct training |
| Rollout length | 1,024 decisions | Fixed | `ROLLOUT_STEPS` in `tuning_evaluation/ppo_helpers/train.py` |
| Minibatch size | 128 | Fixed | `BATCH_SIZE` in `tuning_evaluation/ppo_helpers/train.py` |
| Optimisation epochs | 5 | Fixed | `OPTIMIZATION_EPOCHS` in `tuning_evaluation/ppo_helpers/train.py` |
| Other PPO optimiser settings | GAE lambda 0.95; clip range 0.2; value coefficient 0.5; max gradient norm 0.5; advantage normalisation on; value clipping and target KL unset; state-dependent exploration off | Fixed | Stable-Baselines3 defaults; its version is pinned in `pyproject.toml` |
| Network activation and initialisation | Tanh activation; orthogonal initialisation on | Fixed | Stable-Baselines3 `MlpPolicy` defaults |
| Device | CPU | Fixed | `tuning_evaluation/ppo_helpers/train.py` |
| Difficulty | Standard and hard | The all-in-one tuning script runs both modes | `DIFFICULTIES` in `ppo_tuning.py`; direct training accepts `--difficulty` |
| Game seeds during training | Sampled from 0–999 | Fixed seed range; sequence depends on the PPO training seed | `tuning_evaluation/ppo_helpers/environment.py` |
| Episode end during training | Defeat, 50 waves cleared or 200,000 ticks | Fixed | `InvadersEnv` in `tuning_evaluation/ppo_helpers/environment.py` |
| Training reward | +1 per 10 positive score points, +1 per wave, -15 per life lost, -0.001 per tick | Fixed | `InvadersEnv.step` |
| Observation and actions | 22 current-state features; idle, left, right or shoot | Fixed | `tuning_evaluation/ppo_helpers/observation.py` |
| Action interval | One choice per 3 game ticks; action applies on first tick | Fixed | `DECISION_INTERVAL` in `tuning_evaluation/ppo_helpers/observation.py` |
| Game rate | 30 ticks per simulated second | Fixed | `FPS` in `tuning_evaluation/ppo_helpers/environment.py` |
| Evaluation games per candidate | Development seeds 1000–1029; 90 games per configuration; deterministic actions; 200-wave and 200,000-tick limits | Fixed | `ppo_tuning.py` and `tuning_evaluation/common.py` |
| Learning-curve evaluations | Every 50,000 decisions on development seeds 1030–1034; 50-wave and 200,000-tick limits | Diagnostic only; not used for model selection | `LEARNING_CURVE_SEEDS` and `LEARNING_CURVE_INTERVAL` in `ppo_tuning.py` |

In short, this is a small initial search: **only gamma and learning rate are
tuned**. Training decisions and output path are adjustable run options, but are
not part of the candidate search. The script runs both difficulties in one
invocation, uses temporary candidate checkpoints, selects each mode's best
evaluated checkpoint from its winning configuration, and saves one combined
results JSON. Candidate checkpoints are removed when the script finishes; the
two final model archives and their metadata remain in `tuning_evaluation/saved/models/`. The retained
seed was selected on development seeds, so its score there is optimistic; use
the reserved final seeds to estimate performance.
Network shape, reward, observations, actions and game limits remain fixed so
the initial comparisons stay focused. Stable-Baselines3 finishes complete
rollouts, so actual decisions can slightly exceed the requested budget. Models
are evaluated deterministically. The score reward includes a wave bonus when it
increases; score decreases are not directly penalised. Training rewards are
separate from the game's reported score.

See the [PPO design record](../docs/agent-design.md#ppo-agent) for the observation
features and action rules. Live server scheduling can differ from the fast
runner, so check selected models on both interfaces before drawing conclusions.

### Latest PPO tuning results

Run on 12 December 2026 with training seeds 11, 12 and 13, 500,000 requested
PPO decisions per model (500,736 actual after completing full rollouts), and
candidate-evaluation game seeds 1000–1029. Each candidate's metrics below pool
its 90 games. The same run evaluated checkpoints every 50,000 decisions on
seeds 1030–1034. Per-game evaluation and learning-curve records are in the
combined JSON under `tuning_evaluation/results/`.

| Difficulty | Gamma | Learning rate | Mean waves ± SD | Cap reached |
|---|---:|---:|---:|---:|
| Standard | 0.990 | 0.0003 | 81.56 ± 54.14 | 5/90 |
| Standard | 0.995 | 0.0003 | 74.47 ± 45.41 | 2/90 |
| Standard | 0.995 | 0.0001 | 26.11 ± 20.09 | 0/90 |
| Hard | 0.990 | 0.0003 | 18.73 ± 1.29 | 0/90 |
| Hard | 0.995 | 0.0003 | 17.97 ± 2.05 | 0/90 |
| Hard | 0.995 | 0.0001 | 12.79 ± 5.23 | 0/90 |

The selected settings are **gamma 0.990, learning rate 0.0003** for both modes.
The retained standard checkpoint is from training seed 11: it averaged 120.37
waves and reached the cap in 5/30 candidate-evaluation games. The other training
seeds averaged 84.37 waves (0/30 capped) and 39.93 waves (0/30 capped). The
retained hard checkpoint is also from seed 11 and averaged 18.90 waves, with no
cap-reaching games. Checkpoint curves are diagnostics only and did not influence
candidate or seed selection. The final-seed evaluation results are recorded in
the README and the separate final-comparison JSON.
