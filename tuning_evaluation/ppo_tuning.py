"""Tune PPO in both modes and train one final model for each."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO

from tuning_evaluation.ppo_helpers.environment import InvadersEnv
from tuning_evaluation.ppo_helpers.observation import DECISION_INTERVAL
from tuning_evaluation.ppo_helpers.train import DEFAULT_STEPS, train
from tuning_evaluation.common import INITIAL_SEEDS, MAX_STEPS, WAVE_CAP, rank_key, summarise


# Compare three fixed gamma/learning-rate settings as an initial PPO sweep.
PPO_CONFIGURATIONS = (
    {'gamma': 0.995, 'learning_rate': 0.0003},
    {'gamma': 0.990, 'learning_rate': 0.0003},
    {'gamma': 0.995, 'learning_rate': 0.0001},
)
DIFFICULTIES = ('standard', 'hard')
TRAINING_SEEDS = (11, 12, 13)
LEARNING_CURVE_SEEDS = tuple(range(1030, 1035))
LEARNING_CURVE_INTERVAL = 50_000
RESULTS_DIRECTORY = ROOT / 'tuning_evaluation' / 'results'
MODEL_DIRECTORY = ROOT / 'tuning_evaluation' / 'saved' / 'models'


def parse_arguments():
    """Read tuning options from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--training-decisions',
        type=int,
        default=DEFAULT_STEPS,
        help='PPO decisions per trained model (each decision advances up to three game ticks)',
    )
    parser.add_argument('--output', type=Path, help='Combined results JSON path')
    parser.add_argument('--smoke', action='store_true', help='Run a tiny workflow check, not an evaluation')
    args = parser.parse_args()

    if args.training_decisions < 1:
        parser.error('Training decisions must be positive')
    return args


def prepare_run(args):
    """Create the result path and shared metadata before any models are trained."""
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    results_path = args.output or RESULTS_DIRECTORY / f'ppo-{timestamp}.json'
    if results_path.exists():
        raise FileExistsError(f'Results file already exists: {results_path}')

    torch.set_num_threads(1)
    return results_path, {
        'created_at': datetime.now().astimezone().isoformat(),
        'agent': 'ppo',
        'difficulties': list(DIFFICULTIES),
        'training_seeds': list(TRAINING_SEEDS),
        'development_seeds': list(INITIAL_SEEDS),
        'learning_curve_seeds': [] if args.smoke else list(LEARNING_CURVE_SEEDS),
        'learning_curve_interval': LEARNING_CURVE_INTERVAL,
        'requested_training_decisions_per_model': 1_024 if args.smoke else args.training_decisions,
        'maximum_game_ticks_per_model': (1_024 if args.smoke else args.training_decisions) * DECISION_INTERVAL,
        'decision_interval_ticks': DECISION_INTERVAL,
        'development_wave_cap': 1 if args.smoke else WAVE_CAP,
        'development_tick_cap': 5_000 if args.smoke else MAX_STEPS,
        'smoke': args.smoke,
        'python': platform.python_version(),
        'numpy': np.__version__,
        'torch': torch.__version__,
        'stable_baselines3': stable_baselines3.__version__,
    }


def evaluate_model(model_path, seeds, wave_cap, tick_cap, difficulty, label):
    """Evaluate one saved model deterministically on fixed game seeds."""
    model = PPO.load(model_path, device='cpu')
    games = []

    for index, seed in enumerate(seeds, start=1):
        env = InvadersEnv(
            seed_value=seed,
            wave_cap=wave_cap,
            max_ticks=tick_cap,
            difficulty=difficulty,
        )
        try:
            state, _ = env.reset()
            while True:
                action, _ = model.predict(state, deterministic=True)
                state, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            info['seed'] = seed
            info['agent_seed'] = None
            games.append(info)
        finally:
            env.close()

        print(f'\r{label}: {index}/{len(seeds)} games', end='\n' if index == len(seeds) else '', flush=True)

    return games


def train_and_evaluate_candidate(settings, candidate_index, training_seeds, seeds, limits, difficulty, model_dir, steps):
    """Train one configuration across seeds and pool its development games."""
    wave_cap, tick_cap = limits
    training_runs = []

    for training_seed in training_seeds:
        model_path = model_dir / f'candidate-{candidate_index}-seed-{training_seed}.zip'
        print(f'  Training seed {training_seed}', flush=True)
        training_config = train(
            model_path,
            steps=steps,
            seed=training_seed,
            difficulty=difficulty,
            curve_seeds=LEARNING_CURVE_SEEDS if steps >= LEARNING_CURVE_INTERVAL else (),
            curve_interval=LEARNING_CURVE_INTERVAL,
            **settings,
        )
        games = evaluate_model(
            model_path,
            seeds,
            wave_cap,
            tick_cap,
            difficulty,
            f'Candidate {candidate_index}, seed {training_seed}',
        )
        run = summarise({}, games)
        run['training_seed'] = training_seed
        run['training'] = training_config
        run['model_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        run['temporary_model_path'] = str(model_path)
        training_runs.append(run)

    pooled_games = [game for run in training_runs for game in run['games']]
    candidate = summarise(dict(settings), pooled_games)
    candidate['training_runs'] = training_runs
    return candidate


def tune_difficulty(difficulty, seeds, limits, model_dir, steps):
    """Compare all fixed PPO configurations for one game mode."""
    candidates = []
    for index, settings in enumerate(PPO_CONFIGURATIONS, start=1):
        print(f'{difficulty}: candidate {index}/{len(PPO_CONFIGURATIONS)} {settings}', flush=True)
        candidates.append(
            train_and_evaluate_candidate(
                settings,
                index,
                TRAINING_SEEDS,
                seeds,
                limits,
                difficulty,
                model_dir / difficulty,
                steps,
            )
        )

    candidates.sort(key=rank_key)
    return candidates[0], candidates


def retain_best_checkpoint(difficulty, selected_candidate, smoke):
    """Keep the best seed's checkpoint from the selected configuration."""
    model_path = MODEL_DIRECTORY / f'ppo-{difficulty}.zip'
    if smoke:
        return {'model': 'not saved during smoke run'}

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    best_run = min(selected_candidate['training_runs'], key=rank_key)
    source_path = Path(best_run['temporary_model_path'])
    settings_path = model_path.with_suffix('.json')
    with tempfile.TemporaryDirectory(prefix='.ppo-final-', dir=MODEL_DIRECTORY) as temporary:
        staged_model = Path(temporary) / model_path.name
        staged_settings = staged_model.with_suffix('.json')
        shutil.copy2(source_path, staged_model)
        shutil.copy2(source_path.with_suffix('.json'), staged_settings)
        os.replace(staged_model, model_path)
        os.replace(staged_settings, settings_path)
    print(
        f"Selected {difficulty} checkpoint from training seed {best_run['training_seed']}: {model_path}",
        flush=True,
    )
    return {
        'model': str(model_path),
        'training_seed': best_run['training_seed'],
        'evaluation': best_run['summary'],
        'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }


def run_pipeline(args, results_path, metadata, started_at):
    """Tune both modes, train their final models and save one combined report."""
    seeds = INITIAL_SEEDS[:2] if args.smoke else INITIAL_SEEDS
    limits = (1, 5_000) if args.smoke else (WAVE_CAP, MAX_STEPS)
    steps = 1_024 if args.smoke else args.training_decisions
    results = {}

    with tempfile.TemporaryDirectory(prefix='ppo-tuning-candidates-') as temporary:
        candidate_root = Path(temporary)
        for difficulty in DIFFICULTIES:
            print(f'\nTuning {difficulty} mode', flush=True)
            selected_candidate, candidates = tune_difficulty(
                difficulty,
                seeds,
                limits,
                candidate_root,
                steps,
            )
            final_model = retain_best_checkpoint(difficulty, selected_candidate, args.smoke)
            results[difficulty] = {
                'selected_configuration': selected_candidate['configuration'],
                'candidates': candidates,
                'final_model': final_model,
            }

        # Candidate paths refer to the temporary training directory and are no
        # longer useful once the selected models have been copied to tuning_evaluation/saved/models/.
        for mode in results.values():
            for candidate in mode['candidates']:
                for run in candidate['training_runs']:
                    run.pop('temporary_model_path', None)

    report = {
        'metadata': {
            **metadata,
            'elapsed_seconds': time.monotonic() - started_at,
        },
        'modes': results,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    if not args.smoke:
        from tuning_evaluation.report_plots import create_ppo_learning_curve

        curve_path = ROOT / 'docs' / 'figures' / 'ppo-learning-curve.svg'
        create_ppo_learning_curve(report, curve_path)
        print(f'PPO learning curve saved: {curve_path}', flush=True)
    print(f'Combined tuning results saved: {results_path}', flush=True)


def main():
    """Run the complete two-mode tuning and final-model workflow."""
    args = parse_arguments()
    results_path, metadata = prepare_run(args)
    started_at = time.monotonic()
    run_pipeline(args, results_path, metadata, started_at)


if __name__ == '__main__':
    main()
