<p align="left">
  <img src="docs/figures/ua-logo.svg" alt="Universidade de Aveiro" width="145" align="middle">
  &nbsp;&nbsp;&nbsp;
  <img src="assets/logo.svg" alt="Space Invaders game logo" width="100" align="middle">
</p>

# FAA Practical Assignment 2 — Space Invaders

Universidade de Aveiro · Fundamentos de Aprendizagem Automática · 2026/2027

## Contents

- [1. Objective](#1-objective)
- [2. Group Identification](#2-group-identification)
- [3. Repository Structure](#3-repository-structure)
- [4. Game Modes and Rules](#4-game-modes-and-rules)
- [5. Bug Found (+1 Point)](#5-bug-found-1-point)
- [6. Interfaces](#6-interfaces)
- [7. Setup and Running](#7-setup-and-running)
- [8. Agents and Architecture](#8-agents-and-architecture)
- [9. Methodology](#9-methodology)
- [10. Results and Analysis](#10-results-and-analysis)
- [11. Conclusion](#11-conclusion)
- [12. Limitations and Future Work](#12-limitations-and-future-work)

## 1. Objective

Build and evaluate agents that survive diving aliens and clear waves in the professor's Space Invaders game. We built two scripted agents and a reinforcement learning agent using PPO. Their evaluation results are presented below.

## 2. Group Identification

| Student number | Name | E-mail |
|---|---|---|
| 137083 | Marco Pais | marco.cruz.pais@ua.pt |
| 119873 | Carlos Ramos | carlosarmando@ua.pt |
| 137105 | Diogo Joaquim | diogo.joaquim@ua.pt |

- Topic: Space Invaders agent.

## 3. Repository Structure

```text
.
├── Assignment Brief.pdf
├── agents/                     # Shared agent implementations
├── hard_game/                  # Harder progression and smooth formation motion
├── server/                     # Reference server and original viewer
├── assets/                     # Professor’s game logo
├── custom_interface/           # Custom server and browser UI
├── docs/                       # Report figures
├── tuning_evaluation/          # Tuning, final evaluation and saved outputs
│   ├── ppo_helpers/            # PPO observation and training support
│   └── saved/
│       ├── configurations/     # Selected scripted-agent settings
│       └── models/             # Trained PPO models and settings
├── pyproject.toml              # Project configuration and dependencies
├── LICENSE                     # Template licence
└── .gitignore
```

## 4. Game Modes and Rules

### Game objective

Control the ship, shoot aliens and survive for as many waves as possible.

### Normal game mode

- Move west or east, shoot, or do nothing. The ship starts with three lives.
- Hitting an alien with a laser earns 10 points. Clearing a wave earns 100 points and sets a score checkpoint.
- A diving alien reaching the bottom costs 10 points, without reducing the score below the checkpoint. A collision costs a life and resets the score to the checkpoint.
- Waves 1–2 have 10 aliens. From wave 3, formations have 15.
- Dive speed and frequency increase with the wave and score. Up to three aliens can dive at once. In a normal run, these difficulty settings reach their limits by wave 5.
- Training, tuning and final evaluation use the standard rate of 30 simulation ticks per second.

The full rules and progression are implemented in [the professor’s game logic](server/logic.py).

### Hard mode

Hard mode extends the professor's game class and overrides its difficulty settings and formation update. It keeps the standard scoring, lives, actions and collision rules.

- After wave 5, the dive speed can increase and the interval between dives can decrease. The maximum increases to four divers at wave 10 and five at wave 15.
- Dive speed is capped at 18 units per second and the interval at a minimum of 0.3 seconds.
- Formation movement uses an accumulated phase to fix the position jump caused by score changes. This affects movement from wave 1.
- Select hard mode in the custom server with `--difficulty hard`.

The hard-mode changes are implemented in [the hard game logic](hard_game/logic.py).

## 5. Bug Found (+1 Point)

- **Issue:** Formation movement can jump when the score changes. The game applies the new movement speed to all elapsed time, changing the formation's position suddenly.
- **Reproduce:** Start the professor's game with a fixed seed, let the formation move, then hit an alien. Compare the positions of the remaining formation aliens immediately before and after the score changes.
- **Fix:** Hard mode accumulates formation movement over time, so a speed change only affects future movement. Standard mode retains the original behaviour.

## 6. Interfaces

### Professor's interface

[Professor's interface folder](server/)

The original interface provides a browser viewer with Start and Reset controls. Agents connect separately from a terminal.

### Custom interface

[Custom interface folder](custom_interface/)

The custom interface adds:

- A redesigned visual interface.
- Browser controls for manual play and launching agents.
- Pause, resume and reset, with optional starting wave and wave cap.
- Session history, agent overlays, screenshots and video recording.
- A choice of standard and hard game modes.

Standard mode uses the professor's game logic. The starting-wave shortcut begins with zero score and checkpoint, so it differs from reaching that wave naturally.

| Professor’s interface | Custom interface |
|---|---|
| <img src="docs/figures/professor-interface.png" alt="Professor interface" width="400"> | <img src="docs/figures/custom-interface.png" alt="Custom interface" width="400"> |

## 7. Setup and Running

The project was evaluated with Python 3.13.14. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ppo]'
```

The PPO extra is required for the PPO agent and full evaluation.

**Custom interface**

```bash
python -m custom_interface.server --host 127.0.0.1 --seed 42
```

Open [localhost:8765](http://localhost:8765/), select Manual or an agent, and press **Play**. Add `--difficulty hard` to run hard mode.

**Professor's interface**

```bash
python -m server.server --host 127.0.0.1 --seed 42
```

Open [localhost:8765](http://localhost:8765/), then launch an agent in a second terminal:

```bash
source .venv/bin/activate
python -m agents.dummy_agent --seed 42
```

Both live servers use port 8765 and run at 30 ticks per second by default. Run one at a time.

## 8. Agents and Architecture

All agents receive the game state and choose an action from move west, move east, shoot or idle.

### Random baseline

- The supplied dummy agent chooses randomly from the legal actions and idle.
- In the final evaluation, its action generator uses the same seed as the game.

### Simple centroid baseline

- Tracks the mean horizontal position of active aliens, including during dives.
- Shoots whenever possible between dives. During an attack, it shoots when a diver is within the selected distance.
- Shooting takes priority over movement. When moving, it stops within the selected tolerance of the centroid.

### Weighted centroid agent

- Between attacks, moves towards the height-weighted horizontal centroid of active aliens. Lower aliens have more influence on the target.
- During a dive, holds position and shoots if any diver is within the selected straight-line distance and shooting is available.
- The ship moves one cell per action. With a tolerance below 0.5 cells, it can oscillate between neighbouring cells when the target lies near their midpoint.
- Does not predict movement or dodge. The shooting rule does not check horizontal alignment.

For each alien $i$, its height and weight determine the horizontal target:

$$
h_i = \max(0, y_i - y_{\mathrm{player}})
\qquad
w_i = \frac{1}{h_i + c}
\qquad
x_{\mathrm{target}} = \frac{\sum_i w_i x_i}{\sum_i w_i}
$$

Here $c$ is the weight offset. Smaller offsets give lower aliens more influence over the target.

<img src="docs/figures/weight-curves.png" alt="Effect of height and weight offset on the weighted centroid" width="700">

*The curves are normalised to a weight of 1 at a height of 2 cells. Offset 1 is selected for standard mode and offset 4 for hard mode.*

#### Selected scripted-agent settings

| Agent | Mode | Shooting distance | Movement tolerance | Weight offset |
|---|---|---:|---:|---:|
| Simple centroid | Both | 1.9 | 0.8 | Equal weights |
| Weighted centroid | Standard | 1.9 | 0.4 | 1 |
| Weighted centroid | Hard | 2.2 | 0.2 | 4 |

Distances are in game cells. Both scripted policies are deterministic.

### PPO agent

- Uses Proximal Policy Optimization with separate policy and value networks, each with two hidden layers of 64 neurons.
- Receives 22 current-state features describing the player, lives, wave, shooting availability, alien centroids, nearby divers and lasers. Features are scaled and clipped. Missing objects use zero-filled slots.
- Chooses among idle, west, east and shoot. Unavailable actions become idle. Evaluation uses deterministic actions.
- Learns from the shaped reward described in the methodology. Its selected standard and hard models are saved in `tuning_evaluation/saved/models/`.

## 9. Methodology

### Training and evaluation environment

- The fast runner calls the standard or hard game logic directly, without a browser or server. It advances each 1/30-second tick without waiting in real time.
- Scripted agents decide every tick. PPO decides every three ticks and acts on the first tick. Live WebSocket scheduling can change action timing and outcomes.
- PPO trains on CPU using a Gymnasium adapter. Its reward adds 1 per 10 points of positive score increase, except on a life-loss tick, and 1 per wave cleared. It subtracts 15 per life lost and 0.001 per tick.

### Tuning

- **Simple centroid:** 24 initial combinations of shooting distance 1.2–2.6 in steps of 0.2 and movement tolerance 0.3, 0.5 or 0.7.
- **Weighted centroid:** 96 initial combinations using the same distances and tolerances, with weight offsets 1, 2 or 4, or equal weights.
- Both centroid searches refine their five best settings using distance and tolerance offsets of −0.1, 0 and +0.1. The weight choice stays fixed during refinement.
- The weighted search ranks by cap rate, then lives lost; if no games reach the cap, it uses waves and score. The simple search and PPO rank by cap rate, waves, lives lost, score and capped-game duration.
- **PPO:** compares three `(gamma, learning rate)` pairs: `(0.995, 0.0003)`, `(0.990, 0.0003)` and `(0.995, 0.0001)`. The selected pair is `(0.990, 0.0003)` in both modes.
- PPO trains each candidate with seeds 11, 12 and 13, then evaluates each model on 30 development seeds. The retained model uses training seed 11 in both modes.
- Each PPO model requested 500,000 decisions and completed 500,736 after full rollouts. Fixed settings include entropy coefficient 0.01, rollout length 1,024, batch size 128 and five optimisation epochs.

### Seeds and final evaluation

| Purpose | Game seeds |
|---|---|
| PPO training | Sampled from 0–999 |
| Initial development search | 1000–1029 |
| Centroid refinement | 1100–1129 |
| PPO learning-curve diagnostics | 1030–1034 |
| Final comparison | 2000–2099 |

- Final evaluation uses the same 100 reserved seeds for each agent and mode. Each game starts at wave 1 and ends on defeat, at 200 waves cleared or at 200,000 ticks.
- We report score, waves cleared and lives lost as mean ± sample standard deviation, alongside cap counts. A cap hit is recorded separately from a defeat.
- Final seeds are separate from training and parameter selection. Learning-curve checkpoints are diagnostic and do not select the PPO model.
- The recorded rerun used Python 3.13.14, NumPy 2.5.5, Stable-Baselines3 2.9.2, PyTorch 2.15.0, ai-game-framework 1.3.1 and websockets 17.4.

Run the final comparison from the repository root:

```bash
python tuning_evaluation/final_evaluation.py
```

The script prints summaries and generates figures. Per-game results are kept in memory.

## 10. Results and Analysis

The table shows mean ± sample standard deviation across 100 games per agent and mode. Runs ended at game over or the 200-wave cap. None reached the tick limit.

| Mode | Agent | Score | Waves cleared | Lives lost |
|---|---|---:|---:|---:|
| Standard | Random | 210 ± 121 | 1.38 ± 0.74 | 3.00 ± 0.00 |
| Standard | Simple centroid | 1,192 ± 533 | 5.73 ± 2.29 | 3.00 ± 0.00 |
| Standard | Weighted centroid | 49,887 ± 34 | 200.00 ± 0.00 | 0.19 ± 0.42 |
| Standard | PPO | 22,772 ± 11,607 | 102.13 ± 51.54 | 2.91 ± 0.32 |
| Hard | Random | 211 ± 127 | 1.41 ± 0.78 | 3.00 ± 0.00 |
| Hard | Simple centroid | 1,569 ± 814 | 7.37 ± 3.50 | 3.00 ± 0.00 |
| Hard | Weighted centroid | 3,055 ± 160 | 12.90 ± 0.66 | 3.00 ± 0.00 |
| Hard | PPO | 3,576 ± 165 | 18.83 ± 1.23 | 3.00 ± 0.00 |

- **Standard:** the weighted centroid reached the 200-wave cap in all 100 games. PPO averaged 102.13 waves, with eight cap hits and substantial variation.
- **Hard:** PPO averaged 18.83 waves and the weighted centroid averaged 12.90, compared with 7.37 for the simple baseline. Every agent lost all three lives before the 200-wave cap.
- A live PPO run on standard seed 2069 reached 10 waves, 2,100 points and three lives lost on both servers. The direct-logic run produced the same result.

### Figures

<img src="docs/figures/agent-pipeline.svg" alt="Agent pipeline" width="800">

*Figure 1. The four policies receive the game observation and choose an action for the game logic.*

<img src="docs/figures/game-behaviour.svg" alt="Example game behaviour" width="800">

*Figure 2. Ship position and weighted target during the first 400 ticks of standard-mode seed 2000. Shaded areas show when an alien is diving and the agent holds position.*

<img src="docs/figures/final-comparison.svg" alt="Final-seed agent comparison" width="800">

*Figure 3. Per-seed scores, waves cleared and lives lost for both modes. Points
show individual games; boxes show the interquartile range and markers show means.*

<img src="docs/figures/ppo-learning-curve.svg" alt="PPO learning curve" width="800">

*Figure 4. Mean waves cleared at periodic checkpoints for the selected PPO settings. Each training run is evaluated on five development seeds. The line averages the three training runs and the band shows their variation. Games stop at 50 waves or 200,000 ticks.*

<img src="docs/figures/ppo-tuning.svg" alt="PPO tuning comparison" width="800">

*Figure 5. Mean waves cleared ± sample standard deviation for each PPO configuration. Each combines 90 development games across three training seeds. Green marks the selected configuration.*

The tuning comparison shows that the selected PPO settings achieved the highest mean waves in both modes. Standard-mode results varied considerably across the pooled games.

## 11. Conclusion

- The weighted centroid reached the 200-wave cap in all standard-mode games, compared with 5.73 waves on average for the simple centroid. Its combination of positioning between dives and holding during attacks performed well under the standard rules.
- PPO cleared 18.83 waves on average in hard mode, compared with 12.90 for the weighted centroid. The learned policy performed best in that mode, while its standard-mode results varied widely across game seeds.
- Evaluating all agents on the same 100 reserved seeds gives a common basis for comparison. Keeping those seeds separate from training and tuning helps assess the selected agents on unseen games.
- The PPO tuning comparison found the selected configuration had the highest average waves among the three candidates in both modes. The final comparison evaluates the retained model separately on reserved seeds.

## 12. Limitations and Future Work

- The 200-wave cap leaves the weighted centroid's standard-mode survival beyond that point unknown. A higher cap could extend the comparison.
- The scripted agents differ in several rules, so their results do not isolate the effect of weighting. Hard mode changes both progression and formation motion. Evaluating each change separately would clarify its effect.
- The weighted agent does not predict or dodge. Shots can miss when aliens move or the gun is cooling down.
- PPO tuning covered three parameter combinations and three training seeds per combination. A larger tuning budget, more configurations and more training seeds could explore performance and training variability further.
- Other reinforcement learning algorithms, imitation learning or evolutionary optimisation could be evaluated under the same protocol.
- Live action timing can differ from the fast runner. More live runs would help assess the effect on results.
