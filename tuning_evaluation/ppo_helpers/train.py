"""Train a PPO policy on the reference game."""

import argparse
import json
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from tuning_evaluation.ppo_helpers.environment import InvadersEnv
from tuning_evaluation.ppo_helpers.observation import DECISION_INTERVAL

DEFAULT_STEPS = 500_000
DEFAULT_SEED = 11
DEFAULT_LEARNING_RATE = 0.0003
DEFAULT_GAMMA = 0.995
DEFAULT_ENTROPY = 0.01
DEFAULT_HIDDEN_SIZE = 64
ROLLOUT_STEPS = 1024
BATCH_SIZE = 128
OPTIMIZATION_EPOCHS = 5
PROGRESS_INTERVAL = 20_000
DEFAULT_CURVE_INTERVAL = 50_000


def evaluate_checkpoint(model, seeds, difficulty):
    """Measure one checkpoint on fixed game seeds without changing its training environment."""
    games = []

    for seed in seeds:
        env = InvadersEnv(seed_value=seed, difficulty=difficulty)
        try:
            state, _ = env.reset()
            while True:
                action, _ = model.predict(state, deterministic=True)
                state, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            info['seed'] = seed
            games.append(info)
        finally:
            env.close()

    return games


class Progress(BaseCallback):
    """Print periodic progress while Stable-Baselines3 collects game decisions."""

    def __init__(self, total_steps):
        super().__init__()
        self.total_steps = total_steps
        self.last = 0

    def _on_step(self):
        if self.num_timesteps - self.last >= PROGRESS_INTERVAL:
            self.last = self.num_timesteps
            print(
                f'Training: {self.num_timesteps:,}/{self.total_steps:,} decisions',
                flush=True,
            )
        return True


class LearningCurve(BaseCallback):
    """Evaluate the current policy periodically and retain per-seed outcomes."""

    def __init__(self, seeds, interval, difficulty):
        super().__init__()
        self.seeds = tuple(seeds)
        self.interval = interval
        self.difficulty = difficulty
        self.next_evaluation = interval
        self.points = []

    def _on_step(self):
        if self.num_timesteps < self.next_evaluation:
            return True

        games = evaluate_checkpoint(self.model, self.seeds, self.difficulty)
        self.points.append({'decisions': self.num_timesteps, 'games': games})
        print(
            f'Learning curve: evaluated {self.num_timesteps:,} decisions '
            f'on {len(games)} fixed seeds',
            flush=True,
        )
        while self.next_evaluation <= self.num_timesteps:
            self.next_evaluation += self.interval
        return True


def train(
    output,
    *,
    steps=DEFAULT_STEPS,
    seed=DEFAULT_SEED,
    learning_rate=DEFAULT_LEARNING_RATE,
    gamma=DEFAULT_GAMMA,
    entropy=DEFAULT_ENTROPY,
    hidden=DEFAULT_HIDDEN_SIZE,
    difficulty='standard',
    curve_seeds=(),
    curve_interval=DEFAULT_CURVE_INTERVAL,
):
    """Train a model and save it alongside its settings without replacing existing files."""
    output = Path(output)
    if output.suffix != '.zip':
        raise ValueError('Model output must end in .zip')
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError(f'Model or settings file already exists for: {output}')
    if (
        steps < 1
        or seed < 0
        or hidden < 1
        or not all(math.isfinite(x) for x in (learning_rate, gamma, entropy))
        or not 0 < learning_rate
        or not 0 < gamma <= 1
        or entropy < 0
    ):
        raise ValueError('Invalid training settings')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = InvadersEnv(difficulty=difficulty)
    try:
        model = PPO(
            'MlpPolicy',
            env,
            seed=seed,
            learning_rate=learning_rate,
            gamma=gamma,
            n_steps=ROLLOUT_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=OPTIMIZATION_EPOCHS,
            ent_coef=entropy,
            policy_kwargs={
                'net_arch': {
                    'pi': [hidden, hidden],
                    'vf': [hidden, hidden],
                }
            },
            device='cpu',
        )

        # PPO completes whole rollouts, so the actual count can exceed the requested budget.
        print(f'Training PPO for at least {steps:,} decisions (whole PPO rollouts).', flush=True)
        callbacks = [Progress(steps)]
        learning_curve = None
        if curve_seeds:
            if curve_interval < 1:
                raise ValueError('Learning-curve interval must be positive')
            learning_curve = LearningCurve(curve_seeds, curve_interval, difficulty)
            callbacks.append(learning_curve)
        model.learn(total_timesteps=steps, callback=callbacks)
        model.save(output)
        config = build_metadata(
            model,
            steps=steps,
            seed=seed,
            learning_rate=learning_rate,
            gamma=gamma,
            entropy=entropy,
            hidden=hidden,
            difficulty=difficulty,
            learning_curve=learning_curve.points if learning_curve else [],
            curve_seeds=curve_seeds,
            curve_interval=curve_interval,
        )
        save_metadata(output, config)
    finally:
        env.close()

    print(f'Saved model: {output}\nSaved settings: {output.with_suffix(".json")}', flush=True)
    return config


def build_metadata(
    model,
    *,
    steps,
    seed,
    learning_rate,
    gamma,
    entropy,
    hidden,
    difficulty,
    learning_curve,
    curve_seeds,
    curve_interval,
):
    """Collect the settings needed to reproduce this training run."""
    return {
        'requested_decisions': steps,
        'actual_decisions': model.num_timesteps,
        'maximum_game_ticks': steps * DECISION_INTERVAL,
        'training_seed': seed,
        'difficulty': difficulty,
        'game_seeds': '0-999',
        'learning_rate': learning_rate,
        'gamma': gamma,
        'entropy': entropy,
        'hidden_layers': [hidden, hidden],
        'rollout': ROLLOUT_STEPS,
        'batch_size': BATCH_SIZE,
        'epochs': OPTIMIZATION_EPOCHS,
        'wave_cap': 50,
        'max_ticks': 200_000,
        'fps': 30,
        'decision_interval': 3,
        'learning_curve_seeds': list(curve_seeds),
        'learning_curve_interval': curve_interval if curve_seeds else None,
        'learning_curve': learning_curve,
    }


def save_metadata(model_path, config):
    """Write run settings next to the model without replacing an existing file."""
    metadata_path = model_path.with_suffix('.json')
    with metadata_path.open('x') as stream:
        json.dump(config, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--steps',
        type=int,
        default=DEFAULT_STEPS,
        help=f'PPO decisions (each advances up to {DECISION_INTERVAL} game ticks)',
    )
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--learning-rate', type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument('--gamma', type=float, default=DEFAULT_GAMMA)
    parser.add_argument('--entropy', type=float, default=DEFAULT_ENTROPY)
    parser.add_argument('--hidden', type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument('--difficulty', choices=('standard', 'hard'), default='standard')
    parser.add_argument(
        '--curve-seeds',
        type=int,
        nargs='*',
        default=[],
        help='Optional fixed game seeds for periodic checkpoint evaluations',
    )
    parser.add_argument('--curve-interval', type=int, default=DEFAULT_CURVE_INTERVAL)
    args = parser.parse_args()
    try:
        train(
            args.output,
            steps=args.steps,
            seed=args.seed,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            entropy=args.entropy,
            hidden=args.hidden,
            difficulty=args.difficulty,
            curve_seeds=args.curve_seeds,
            curve_interval=args.curve_interval,
        )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
