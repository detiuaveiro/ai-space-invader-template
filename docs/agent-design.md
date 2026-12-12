# Agent design decisions

This record describes the scripted centroid agents and PPO. Their shared tuning
procedure is in the [tuning guide](../tuning_evaluation/README.md).

## Weighted centroid agent

Its code is in `agents/centroid_agent.py`. The rules are written by hand; the
agent does not learn during a game.

## Problem and observations

The agent controls a ship moving horizontally. It receives the player position,
active aliens and their positions and dive flags, the wave number, game-over state
and legal actions. It chooses move east, move west, shoot, or no action. The game
allows one action per decision. `valid_actions` indicates whether shooting is
currently available and whether moves are legal. The server handles collisions,
shooting cooldown, scoring and progression.

The idea is to stay near the horizontal centre of the aliens and shoot when a
diving alien gets close. This may intercept the alien, but it does not guarantee
a hit. The agent does not check horizontal alignment, predict movement or dodge.

## Current decision order

1. If the game is over or there are no active aliens, do nothing.
2. If at least one alien is diving, hold position. Shoot if a diver is within
   `shoot_distance` and shooting is legal; otherwise do nothing, including while
   the gun is cooling down. Consider every diver, not only the first.
3. If no alien is diving, move towards the height-weighted horizontal centroid.
   If it is within the tolerance, or the desired move is unavailable, do nothing.
   The agent does not shoot freely in any wave.

Distance is the straight-line distance in game grid units:

```text
d_i = sqrt((x_i - x_player)^2 + (y_i - y_player)^2)
```

The agent shoots when `d_i <= shoot_distance` and shooting is available. It uses
only distance, even when the alien approaches from the side. A hit is not
guaranteed: the laser takes time to travel, the alien moves, and shots have a cooldown.

## Height-weighted centroid

Each active alien receives a weight based on its vertical height above the player:

```text
h_i = max(0, y_i - y_player)
w_i = 1 / (h_i + 1)
x_target = sum(w_i * x_i) / sum(w_i)
```

A lower alien has greater influence over the horizontal target. The one-cell
offset keeps weights finite while giving lower aliens greater influence.
The ship moves one grid cell per action. With the current tolerance of 0.4 cells,
it can move back and forth when the target is near the midpoint between cells.

![Curves comparing height-based weights](figures/alien-height-weight-curves.png)

*Figure 1. Example weighting curves normalised to 1 at height 2 so their shapes
can be compared. Purple represents offset 2; blue gives equal weight.
The current offset 1 is not plotted. Pink emphasises low aliens more strongly,
while orange is flatter. The plot
clips the parts of the purple and pink curves above 1.6.*

The figure illustrates the more general family:

```text
w(h) = 1 / (h + c)^p
```

The current code uses `c = 1`, `p = 1`. Larger `p` emphasises lower aliens more;
larger positive `c` generally reduces their relative advantage. `p = 0` gives
equal weights. The plot normalises each curve by its weight at `h = 2`:
`[(2 + c) / (h + c)]^p`. That scaling does not change the centroid because the
same factor multiplies every alien's weight.

The ship holds position during a dive, so weighting affects where it moves
between attacks. The final paired-seed comparison found that it reached the
200-wave cap in all 100 standard runs; in hard mode it averaged 12.90 waves.
See the results table in the [README](../README.md#final-comparison-results).

## Selected parameters

| Parameter | Standard | Hard |
|---|---:|---:|
| Shooting distance | 1.9 cells | 2.2 cells |
| Centroid tolerance | 0.4 cells | 0.2 cells |
| Weight offset `c` | 1 | 4 |
| Weight exponent `p` | 1 (fixed) | 1 (fixed) |

The custom interface loads the matching selected JSON file when launching the
agent. Separate launches use standard settings unless given `--difficulty hard`.
Command-line parameters override the selected settings; `--equal-weight` uses
equal weights. The policy is deterministic; its accepted `--seed` is for launcher
compatibility. The game server's seed controls game randomness.

## Simple scripted baseline

A separate `agents/simple_centroid_agent.py` baseline gives every active alien
an equal weight and tracks their mean x position even during a dive. With no
diver, it shoots whenever shooting is legal; during a dive, it shoots only
when an attacker is within its selected distance (1.9 cells in both modes).
It continues tracking during attacks, including while waiting to shoot. Its
selected movement tolerance is 0.8 cells in both modes, and shooting takes priority over moving.
The two policies differ in several ways, so a comparison cannot show the effect
of weighting alone.

## Tuning

The selected parameters came from development tuning. The [tuning guide](../tuning_evaluation/README.md)
explains the search, evaluation method and seeds. A tolerance of 0.4 can cause
back-and-forth movement near cell boundaries.

## Remaining evaluation

Evaluate the selected agents on both standard and hard rules with the same game
seeds. Hard mode also fixes formation-motion jumps, so the comparison reflects
both changes. Full [hard-mode rules](../README.md#hard-mode).


- Compare the selected agent with the random and simple scripted baselines
  using the same seeds, game, timing and stopping rule. Report score, waves,
  lives lost and spread; identify cap hits, defeats and safety-limit hits.
- Use the reserved common final game seeds 2000–2099 only after agent and
  protocol decisions. Verify the final seeds have not influenced those decisions.
- Repeat selected games through the professor's real-time server and normal
  agent connection. Check reproducibility and report differences from the fast
  direct-logic runner. The comparison script stops its observed server runs at
  the selected cap without changing the professor's server.
- Analyse missed shots, cooldowns, overlapping divers and whether weighting
  helps. The custom starting-wave shortcut is not equivalent to reaching that
  wave naturally because score and checkpoint begin at zero.

See the [README](../README.md#remaining-work) for the full assignment checklist.


## PPO agent

PPO is a trained reinforcement-learning policy, implemented with
Stable-Baselines3. It learns from game rewards rather than copying the centroid
agent. The model uses a weighted centroid as one input, but the scripted
centroid's action rules are not imposed on PPO.

### Actions and decisions

The four actions are idle, move west, move east and shoot. The trained network
chooses an action deterministically when evaluated or played. A command that is
not in `valid_actions` becomes idle. In the fast runner it chooses once every
three game ticks; only the first tick receives that command. The live agent
chooses once every three received state messages. Network scheduling and pauses
can make those messages differ from exactly three simulation ticks.
This fixed interval reduces PPO's decision rate from 30 to 10 choices per
second and gives each action time to affect the game. It was chosen to limit
training and inference work; it has not been tuned against other intervals.

### Network inputs

The model receives the current observation only: no previous frame or estimated
velocity. The following 22 values come from the normal game observation:

| Values | Features and transformation |
|---:|---|
| 1 | Player x position divided by 10 |
| 1 | Lives divided by 3 |
| 1 | Shooting available: 1 or 0 |
| 1 | Wave divided by 20, capped at 1 |
| 1 | Active-alien count divided by 15 |
| 2 | Unweighted and height-weighted centroid x positions relative to the ship, each divided by 10 |
| 1 | Number of diving aliens divided by 3 |
| 8 | Two lowest divers, each with a presence flag, relative x divided by 10, y divided by 10 and distance from the ship divided by 15 |
| 6 | Two lowest lasers, each with relative x divided by 10, y divided by 10 and a presence flag |

Missing diver and laser slots contain zeros. The vector is clipped to `[-3, 3]`.
The PPO weighted-centroid feature uses weight `1 / (max(0.1, alien_y) + 1)`;
it gives the model information about the alien distribution, not a movement
command. The score is not a network input.
The agent does not enforce the scripted hold-during-dives or shooting-distance
rules; the learned policy chooses its own actions.

### Reward and network

On every simulation tick the training adapter adds:

- One reward point per 10 points of positive score increase, except on a tick
  when a life is lost. A wave-completion score bonus is included in this increase.
- One additional point for each wave cleared.
- A penalty of 15 per life lost and 0.001 per tick.

Negative score changes are not directly penalised. This shaped reward is for
training and is separate from the game's score.

The initial PPO model has separate policy and value networks, each with two
hidden layers of 64 neurons. Initial settings are learning rate 0.0003, discount
factor 0.995, entropy coefficient 0.01, 1,024 decisions per rollout, batch size
128 and five optimisation epochs. See the [tuning guide](../tuning_evaluation/README.md#ppo)
for training limits, candidate settings, seeds and results.

The current tuning workflow requests 500,000 PPO decisions per model. It evaluates
checkpoints every 50,000 decisions on the fixed development seeds 1030–1034 and
stores each game's outcome in the tuning JSON. The resulting learning curve is a
diagnostic only; candidate settings and the retained seed checkpoint are still
selected using the separate 1000–1029 development evaluations. Final performance
is measured later on the reserved 2000–2099 seeds.
