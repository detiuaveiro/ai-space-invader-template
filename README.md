# FAA Practical Assignment 2 — Space Invaders

Universidade de Aveiro · Fundamentos de Aprendizagem Automática · 2026/2027

Build and evaluate an agent for the professor's Space Invaders game.
The first scripted agent tracks the wave centroid and shoots nearby divers.
The scripted and PPO agents have been evaluated on the reserved final seed set.

## Group identification

| Student number | Name | E-mail |
|---|---|---|
| 137083 | Marco Pais | marco.cruz.pais@ua.pt |
| 119873 | Carlos Ramos | carlosarmando@ua.pt |
| 137105 | Diogo Joaquim | diogo.joaquim@ua.pt |

- Group number: to fill in.
- Topic: Space Invaders agent.

## Repository structure

```text
.
├── Assignment Brief.pdf
├── agents/               # One shared copy of all agent code
├── hard_game/            # Optional harder progression and smooth formation motion
├── tests/                # Project and server compatibility tests
├── professor_interface/  # Reference server, original viewer and tests
├── custom_interface/     # Custom server and browser UI
├── docs/                 # Agent design and decisions
├── tuning_evaluation/     # Tuning, final evaluation and saved outputs
│   ├── ppo_helpers/       # Shared PPO observation and training support
│   └── saved/
│       ├── configurations/ # Selected scripted-agent settings
│       └── models/         # Trained PPO models and settings
├── pyproject.toml        # Shared project installation
├── .gitignore
└── .editorconfig
```

## Setup

Requires Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Install from the repository root. Dependencies are declared in the root
`pyproject.toml`; record the environment used for final experiments.

## Choose a version

Run these commands from the repository root, with the virtual environment active.
Run one version at a time: both use <http://localhost:8765/> by default.
Stop the current server with Ctrl+C before switching and refresh the browser.

### Custom version

```bash
python -m custom_interface.server --host 127.0.0.1 --seed 42
```

To use the separate hard mode, start the custom server with:

```bash
python -m custom_interface.server --host 127.0.0.1 --seed 42 --difficulty hard
```

The page label and session history identify the selected difficulty. The default
is `standard`; difficulty is selected when the server starts. See
[Hard mode](#hard-mode) for its rules.

On macOS, the custom server prevents idle system sleep while it runs; the screen
can still lock or turn off. Stopping the server releases that request. Closing a
laptop lid or manually putting the Mac to sleep can still suspend the game.

The browser title includes Custom, and the page has a CUSTOM label.
Select **Manual** or an automatic agent, then press **Play**.

- Manual: A/D or left/right arrows to move, Space to shoot. Hold a key to repeat.
- Automatic: launches the shared agent's normal Python entry point in a separate
  process over the standard WebSocket connection. With a server seed, that same
  seed is passed to the agent.
- Wave cap: off means unlimited. Enable it and enter how many waves to clear.
  The input initially shows 100; enter **200** to match the evaluation cap.
  Reaching it ends the run and preserves its results.
- Starting wave: off means wave 1. Enable it and enter a value from 1–99.
  Reset returns to that wave. Score and checkpoint start at zero, so this shortcut
  does not reproduce the difficulty state of naturally reaching the same wave.
- Pause game / Resume game: freeze and continue the current board and run. The
  selector stays locked; only Resume and Reset are enabled while paused.
- Reset: record the run in session history and restore the initial board.

The missile tip shows the projectile's position. The ship and alien rings each
have a radius of 0.4 cells; their overlap shows the 0.8-cell collision distance.
Only diving aliens can hit the ship. A laser hits an alien when the missile tip
is within 0.8 cells of its centre; the alien ring alone does not show that distance.
Use **Show agent overlay** to inspect either centroid agent’s target, movement
tolerance and shooting-distance circle during a custom-launched run. Manual and
Random modes show their controls or decision rule and available-action count;
they have no centroid target or shooting threshold. The overlay is a visual aid,
disabled by default, and reflects the selected parameters used by the running agent.

History is stored in this browser tab’s session storage, so it survives reloads
and server restarts in the same tab. Closing the tab normally ends the session.
If browser storage is unavailable or full, new history stays in memory only.
Use **Save screenshot** to download a PNG of the game canvas. To save a video,
press **Record video**, then **Stop recording**, then **Download video**. The
browser saves WebM or MP4, depending on support. Captures include the game and
its overlay, not the surrounding page.
Fonts are served locally; their licence is in `custom_interface/viewer/source-sans-3-license.txt`.
Register new automatic choices in `AUTOMATIC_AGENTS` in `custom_interface/server.py`.
Every agent implementation belongs in the shared `agents/` folder.

### Professor version

```bash
python -m professor_interface.server.server --host 127.0.0.1 --seed 42
```

This serves the professor's original UI, including its original Start/Reset
buttons. The browser is a viewer; connect an agent separately in another terminal:

```bash
source .venv/bin/activate
python -m agents.dummy_agent --seed 42
```

The same shared agent can connect to either server. For the supplied terminal
keyboard controls, use `python -m agents.manual_agent` instead.
If targeting a non-default server address, use the agent's `--uri` option where
supported, for example `python -m agents.dummy_agent --uri ws://localhost:8765/ws`.

## Simple scripted baseline

Select **Simple centroid agent** in the custom UI, or connect it to either server:

```bash
python -m agents.simple_centroid_agent --uri ws://localhost:8765/ws
```

The agent follows the unweighted mean horizontal position of active aliens,
including during dives. When no alien is diving, it shoots whenever shooting is
legal. During an attack it shoots only when a diver is within its selected
shooting distance (currently 1.9 cells); otherwise it continues
to track the centroid. Its selected movement tolerance is currently 0.8 cells
in both difficulty modes.
Shooting takes priority over movement because the server accepts one action at a
time. The deterministic policy accepts `--seed` for launcher compatibility. Its
final results are included in [the comparison below](#final-comparison-results).

The [tuning guide](tuning_evaluation/README.md) covers tuning this agent. The random baseline
is included in the final comparison below.

## Centroid and proximity agent

The [design record](docs/agent-design.md) covers the policy and its current
selected parameters. Final results are included in [the comparison below](#final-comparison-results).

Select **Centroid agent** in the custom UI and press Play, or run the same shared
agent against either server from the repository root:

```bash
python -m agents.centroid_agent --uri ws://localhost:8765/ws
```

The action priorities are:

1. **Any active attacker:** hold position. Shoot only if a diving alien is within
   the selected shooting distance and shooting is available; otherwise idle. This also applies
   while an attacker is still far away or the gun is cooling down. Proximity is
   straight-line distance; horizontal alignment is deliberately not checked.
2. **No attacker:** move towards the height-weighted horizontal centroid of all
   active aliens. Each weight is `1 / (height above player + offset)`; the offset
   prevents extreme weights near the ship. Idle within the selected tolerance of
   that centroid, or if movement is unavailable. The agent does not shoot freely.

The policy has no dodging, prediction or random action selection. The selected
settings are loaded from `tuning_evaluation/saved/configurations/` automatically. They can be overridden:

```bash
python -m agents.centroid_agent --shoot-distance 2 --centroid-tolerance 0.5
```

The agent accepts `--seed` for launcher compatibility but does not use randomness;
the server seed still controls the game. The custom selector loads the configuration
matching its server difficulty. A separately launched agent defaults to standard;
pass `--difficulty hard` when connecting to the hard-mode custom server. Missing
or invalid selected configurations are reported rather than silently ignored.

The [tuning guide](tuning_evaluation/README.md) defines
shared training, development and final seed ranges and explains each search.

## PPO agent

PPO learns a policy from game rewards. Install its optional dependencies with
`python -m pip install -e '.[ppo]'`. They are not required for the scripted agents.

- Train a new model: `python -m tuning_evaluation.ppo_helpers.train --output tuning_evaluation/saved/models/my-ppo.zip`
- Run the tuned PPO model against either server: `python -m agents.ppo_agent`
  (use `--difficulty hard` for hard mode). `--model path.zip` overrides it.
- The custom interface selects the matching model from
  `tuning_evaluation/saved/models/` for its **PPO agent** option.
- Trained models and their settings are stored in `tuning_evaluation/saved/models/`
  and can be committed. The two difficulty-specific files are the selected models.
  See the [PPO tuning guide](tuning_evaluation/README.md#ppo).
- Tune both modes and train their final models in one run:
  `python tuning_evaluation/ppo_tuning.py` (500,000 PPO decisions per model by default).
  It evaluates checkpoints every 50,000 decisions on development seeds 1030–1034
  and saves a PPO learning-curve figure. Checkpoint results do not select models.

See the [tuning guide](tuning_evaluation/README.md) for seed
ranges, rewards, options and interpretation. The live agent acts once per three
received state messages; real-time network scheduling can differ from the fast runner.


## Game difficulty and wave progression

**Standard simulation rate: 30 FPS**, the professor server’s default. Use this
rate for development and all agent comparisons. The simulation step is 1/30
second; the browser display refresh rate may differ.

The professor's rules in `professor_interface/server/logic.py` determine difficulty from
wave **W** and current score **S**. Newly spawned diving aliens use:

```text
dive speed      = min(14, 8 + 0.01*S + 0.5*(W - 1))
dive interval   = max(1, 3 - 0.005*S - 0.2*(W - 1)) seconds
max divers      = min(3, 1 + floor((W - 1)/2))
formation       = 10 aliens in waves 1–2; 15 from wave 3 onwards
```

The dive speed is fixed when an alien starts its dive. The current difficulty
scale also controls formation movement. An alien hit by a laser is worth 10
points; clearing a wave adds 100 and sets a score checkpoint. A diver reaching
the bottom costs 10 points, without taking the score below the checkpoint; a
collision with the player costs a life and returns the score to the checkpoint.

| Setting | Limit | When it is reached |
|---|---:|---|
| Formation size | 15 aliens | Wave 3 onward |
| Simultaneous divers allowed | 3 | Wave 5 onward |
| Dive interval | 1 second minimum | When `0.005*S + 0.2*(W - 1) >= 2` |
| Dive speed | 14 units/second maximum | When `0.01*S + 0.5*(W - 1) >= 6` |

In a normal run starting at wave 1, all configured difficulty limits have been
reached by **wave 5**: each cleared wave increases the checkpoint by at least the
100-point wave bonus, so the score on entering wave 5 is at least 400. With no
miss penalties, the interval can reach its minimum during wave 3 and speed its
maximum during wave 4. Penalties and score changes mean those earlier milestones
are not unconditional. Once the caps are reached, the corresponding settings do
not continue increasing; individual enemy movements and dive choices still vary.

The maximum diver count is a limit, not proof that several aliens actually dive
at once. A dive may finish before the next one starts; overlap has not been verified.

The starting-wave shortcut sets the wave but starts the score and checkpoint at
zero. For example, starting at wave 5 is not the same as reaching it normally:
some difficulty settings also depend on score. Starting with zero score, the
interval reaches its minimum by wave 11 and speed its maximum by wave 13. Use
this shortcut for testing, not as a substitute for a normal evaluation run.

## Hard mode

Hard mode is a separate, optional game variant. The professor's server and
standard game remain unchanged. Let `W` be the wave, `S` the current score and
`extra = max(0, W - 5)`. First calculate the professor's values:

```text
base_speed    = min(14, 8 + 0.01*S + 0.5*(W - 1))
base_interval = max(1, 3 - 0.005*S - 0.2*(W - 1)) seconds
base_divers   = min(3, 1 + floor((W - 1)/2))
```

Hard mode uses:

```text
dive_speed    = min(18, base_speed + 0.25*extra)
dive_interval = max(0.3, base_interval - 0.05*extra) seconds
max_divers    = min(5, base_divers + floor(extra/5))
```

Formation size, player lives, actions, shooting, collision rules, scoring and
the 30 FPS default are unchanged. The three progression values match the
standard rules through wave 5. From wave 6, speed and attack frequency increase;
the allowed diver count increases at waves 10 and 15. The diver count is a
maximum, not a guarantee of that many simultaneous attacks.

| Wave | Dive speed | Dive interval | Divers allowed |
|---:|---:|---:|---:|
| 5 | 14 | 1.00 s | 3 |
| 10 | 15.25 | 0.75 s | 4 |
| 15 | 16.50 | 0.50 s | 5 |
| 19 | 17.50 | 0.30 s | 5 |
| 21 onward | 18 | 0.30 s | 5 |

This table assumes a normal run from wave 1, where the base speed and interval
caps are reached by wave 5. A start-wave shortcut with score zero can produce
different values because the base formulas also depend on score.

Hard mode also fixes the formation jump when score changes its speed. It
accumulates movement phase over time instead of applying the new speed to all
past elapsed time. This changes actual alien trajectories, not just rendering,
and applies from wave 1. Therefore hard mode is not trajectory-identical to
the standard game even during waves 1–5. Existing diving aliens keep the speed
assigned when their dive started, as in the original.

The custom server selects the variant with `--difficulty hard`; the fast
tuning scripts accept the same flag. They default to standard.
The professor's original live server runs standard only. Include the movement
fix as well as the harder progression when interpreting a standard-versus-hard
comparison. The 100-seed direct-logic comparison is complete. One paired live
PPO run also matched on seed 2069; more live checks remain.

## Issue found in the professor's template

**Formation movement can jump slightly when the score changes.** On each update,
the template recalculates formation speed from the current score, then uses that
new speed to calculate sinusoidal positions from all elapsed time. When shooting
an alien changes the score, this retroactively changes the formation phase and
can move the formation by a small amount in one tick. This is a position
discontinuity, not a slow frame or a change to the round's discrete difficulty.

To reproduce it, is necessary start the professor's standard game with a fixed seed, allow
the formation to move, and hit an alien. Compare formation positions just before
and after the score increase; the movement step can include a small extra jump.
The original professor code is unchanged in this repository. Hard mode removes
the discontinuity by accumulating movement phase over time while preserving the
professor's standard mode as the reference behavior.

## Why the versions behave differently

The professor server and the custom server's default standard mode use the same
professor game rules, collisions, scoring, cooldowns, difficulty and default
simulation timing. The optional hard mode changes progression and formation motion
as described above. `custom_interface/server.py` subclasses the reference server
and serves its own viewer. Standard mode uses the original game object; hard mode
substitutes the separate hard-mode game object.
Agents receive the original observation schema in either version.

We created the custom server to make playing, testing and observing agents easier.
It does not speed up the game: both live servers normally advance in real time at
30 ticks per second. The separate tuning runner advances those same-sized ticks as
fast as the computer allows, using whichever difficulty was selected.

The differences between the live versions are the controls around the game. The
professor version expects separate Python agents and uses its original connection/reset/game-over behaviour.
The custom version additionally launches agents, accepts browser keyboard input,
keeps finished scores visible, releases completed player connections, manages
pause/resume and keeps page-session history. These convenience lifecycle changes
apply only to the custom server. Its automatic agent runs through the same shared
Python module and WebSocket protocol as a separately launched agent.

## Evaluation and checks

The agreed testing cap is **200 waves cleared**: for a run starting in
wave 1, stop as wave 201 begins. Report score, waves cleared and lives lost for
each run and label whether it reached the cap, ended by game over or hit the tick
limit. A game stopped at the cap is not a defeat; report cap hits alongside the
summary metrics. Manual runs remain unlimited by default.

The custom UI cap is an interactive convenience. The live comparison script
observes each real server and stops its run after the requested number of waves; it does not change the professor's server.

The tuning scripts use the selected game logic directly, without
either server or a browser, so games run as fast as the computer allows. Use the same
seeds, game rules and stopping limits when comparing agents. Scripted agents decide
every tick; PPO decides every three ticks. Repeat selected games through the real-time
servers: network scheduling can change outcomes even with the same seed.

### Final comparison and report figures

After fixing the agent choices and evaluation protocol, run the reserved 100-seed
comparison for all four agents and both difficulties:

```bash
python tuning_evaluation/final_evaluation.py
```

The completed comparison evaluated seeds 2000–2099 at 30 FPS, from wave 1,
with a 200-wave cap and a 200,000-tick safety limit. The random agent uses its game seed as its action
seed. The script keeps per-game results in memory and writes comparison,
behaviour, outcome-diagnostic and agent-pipeline SVG figures to `docs/figures/`.
Use `--seeds 2000 2001` only to check the script's execution on a small sample;
those are still reserved final-evaluation seeds, not development seeds. A small
run will not update the report figures unless you also pass an explicit `--figures`
directory. Use all 100 seeds for report results. Do not change agents after
inspecting final-seed results; use a fresh final set if changes are needed. The
plots show individual games as well as summary spread.

PPO tuning writes `docs/figures/ppo-learning-curve.svg`. It plots mean waves
cleared at deterministic checkpoint evaluations against training decisions;
its band shows variation across the three training seeds. Captions and discussion
of every figure belong in the final report.

In the custom browser, **Save screenshot** downloads a game-canvas PNG. For a
video, press **Record video**, play the game, press **Stop recording**, then
press **Download video**. The browser records the canvas as WebM or MP4 when
supported; captures do not include browser controls or the surrounding page.

### Final comparison results

The final comparison ran all four agents on the same 100 reserved seeds
(2000–2099), in both modes. Values are mean ± sample standard deviation. Games
started at wave 1 and stopped on defeat or at the 200-wave cap; none hit the
200,000-tick limit.

| Mode | Agent | Score | Waves cleared | Lives lost | Reached cap |
|---|---|---:|---:|---:|---:|
| Standard | Random | 210 ± 121 | 1.38 ± 0.74 | 3.00 ± 0.00 | 0/100 |
| Standard | Simple centroid | 1,192 ± 533 | 5.73 ± 2.29 | 3.00 ± 0.00 | 0/100 |
| Standard | Weighted centroid | 49,887 ± 34 | 200.00 ± 0.00 | 0.19 ± 0.42 | 100/100 |
| Standard | PPO | 22,772 ± 11,607 | 102.13 ± 51.54 | 2.91 ± 0.32 | 8/100 |
| Hard | Random | 211 ± 127 | 1.41 ± 0.78 | 3.00 ± 0.00 | 0/100 |
| Hard | Simple centroid | 1,569 ± 814 | 7.37 ± 3.50 | 3.00 ± 0.00 | 0/100 |
| Hard | Weighted centroid | 3,055 ± 160 | 12.90 ± 0.66 | 3.00 ± 0.00 | 0/100 |
| Hard | PPO | 3,576 ± 165 | 18.83 ± 1.23 | 3.00 ± 0.00 | 0/100 |

On standard rules, the weighted centroid reached the cap in every run. On hard
rules, PPO cleared the most waves on average, though every agent lost all three
lives before the cap. This direct-logic comparison is reproducible from the
saved per-game records.

The comparison summaries and report figures are generated in memory and printed
to the console. The script does not retain per-game result records.

A selected real-time check also ran the PPO agent with seed 2069 on the
professor and custom standard servers. Both ended at 10 waves, score 2,100,
three lives lost, and game over. This single paired run passed; it does not
establish matching outcomes on every seed.

### Report figures

![Agent pipeline](docs/figures/agent-pipeline.svg)

*Figure 1. All four policies receive the game observation and issue actions to
the same standard or hard game logic.*

![Example game behaviour](docs/figures/game-behaviour.svg)

*Figure 2. The weighted-centroid agent's ship position and alien targets during
the first 1,800 ticks of standard-mode seed 2000. It follows the target between
attacks and holds position during a dive.*

![Final-seed agent comparison](docs/figures/final-comparison.svg)

*Figure 3. Per-seed scores, waves cleared and lives lost for both modes. Points
show individual games; boxes show the interquartile range and markers show means.*

![Run outcomes](docs/figures/outcome-diagnostics.svg)

*Figure 4. Defeats, cap hits and tick-limit stops across the 100 runs per agent
and mode. The weighted centroid reached the standard cap in all 100 runs; no
hard-mode agent reached it.*

![PPO learning curve](docs/figures/ppo-learning-curve.svg)

*Figure 5. Mean waves reached by the selected PPO settings at periodic training
checkpoints. Each point averages five development seeds; the band shows variation
across the three training seeds. Curve games stop at 50 waves or 200,000 ticks.*

### Project tests and server comparison

From the repository root, with the virtual environment active:

```bash
# Agent, server and controlled-timing compatibility tests
python -m unittest discover -s tests -v

# Browser control tests
node --test tests/browser_controls.test.cjs

# Compare the same agent on both real-time servers
python tests/compare_servers.py --agent centroid --seeds 1000 --waves 1
```

The controlled compatibility tests run the random and two centroid agents through
both server classes with the same seed and one action per tick. They compare decisions, observations,
full game state and final results until defeat or 200 cleared waves. They also
check the professor's reference file hashes, collision rules, action limits,
cooldowns, scoring, waves, timing and random-number generator state. These tests
control the timing, so they do not prove that independent real-time runs match.

`tests/compare_servers.py` starts both real servers and separate agent processes.
For each seed, it compares score, waves cleared, lives lost and ending after the
specified number of waves or game over. It reports differences and exits with
code 1 if results differ. Use `--agent random`, `--agent simple_centroid` or `--agent ppo` for
other agents. The centroid
parameters can be set with `--shoot-distance`, `--centroid-tolerance` and, for
the weighted agent, `--weight-offset` or `--equal-weight`.

These comparisons run in real time: one wave can take tens of seconds, and 200
waves can take roughly an hour. For a longer comparison, set `--waves 200` and
increase `--timeout` (seconds). Matching results in a small check do not prove
that all seeds or independently scheduled runs will match.

The professor's original tests remain in `professor_interface/tests/` and can be run with:

```bash
cd professor_interface
python -m unittest discover -s tests -v
```

## Other Limitations and Future work

The 200-wave cap limits the conclusions that can be drawn about the weighted-centroid agent in standard mode: reaching the cap in every run does not show how long the agent could continue playing.

Future work should test agent parameters systematically, varying individual choices and checking whether the best settings differ between standard and hard modes. 

Since hard mode changes both game progression and formation movement; evaluating these changes separately would show how each affects the agents and what adaptations they may require. The centroid weighting scheme also has multiple design choices, such as its offset and exponent, which could be varied independently to measure their individual effects. 

A higher wave cap could also help assess performance beyond the current ceiling.

## Remaining work 

The PPO models, tuning curves, final comparison and required figures are now in
place. Remaining work:

- Repeat more selected final games through the professor's live server and
  record any differences from the fast direct-logic results. The paired PPO
  check on seed 2069 matched between the professor and custom servers.
- Complete group identification and topic-email status. Review the report text,
  discuss results and failure cases, state limitations and conclusions, and add
  reproducible details for any reportable template issue.
- Prepare the professor-confirmed custom-interface/hard-mode pull request if it
  is part of the submission plan.

For report figures, use Source Sans 3 and the group's agreed colour palette.
Check `Assignment Brief.pdf` before submission; these items do not by themselves
establish that every deliverable is complete.

## Viewer typography

The viewer defines five shared font-size tokens in `styles.css`:

| Token | Size |
|---|---|
| XS | 12 px / 0.75rem |
| SM | 14 px / 0.875rem |
| MD | 16 px / 1rem |
| LG | 18 px / 1.125rem |
| XL | 22 px / 1.375rem |

Metric values use LG; button labels and metric titles use XS.
