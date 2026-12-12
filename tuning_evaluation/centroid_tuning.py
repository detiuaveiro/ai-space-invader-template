"""Tune the centroid controller with paired development seeds."""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

# Permit `python tuning_evaluation/centroid_tuning.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from agents.centroid_agent import choose_action
from hard_game import game_class
from tuning_evaluation.common import (
    INITIAL_SEEDS,
    REFINEMENT_SEEDS,
    FPS,
    WAVE_CAP,
    MAX_STEPS,
    selected_configuration_path,
    save_selected_configuration,
)

SHOOT_DISTANCES = (1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6)
TOLERANCES = (0.3, 0.5, 0.7)
WEIGHTS = (1.0, 2.0, 4.0, None)  # None means equal weights.


def initial_grid():
    """Try every combination in the initial parameter grid."""
    return list(itertools.product(SHOOT_DISTANCES, TOLERANCES, WEIGHTS))


def refinement_grid(top):
    """Explore nearby distances and tolerances around the leading configurations."""
    configs = set()
    for distance, tolerance, weight in top:
        for d, t in itertools.product((-0.1, 0, 0.1), repeat=2):
            new_distance, new_tolerance = round(distance + d, 4), round(tolerance + t, 4)
            if new_distance > 0 and new_tolerance >= 0:
                configs.add((new_distance, new_tolerance, weight))
    return sorted(configs, key=config_key)


def config_key(config):
    distance, tolerance, weight = config
    return (distance, tolerance, -1 if weight is None else weight)


def config_dict(config):
    return dict(shoot_distance=config[0], centroid_tolerance=config[1], weight_offset=config[2])


def run_game(config, seed, wave_cap, max_steps, difficulty='standard'):
    """Run one seeded game using the professor's logic and the chosen controller."""
    game = game_class(difficulty)(seed=seed, fps=FPS)
    moves = shots = 0
    for step in range(1, max_steps + 1):
        state = game.get_state()
        action = choose_action(state, *config)
        if action:
            if action not in state['valid_actions']:
                raise RuntimeError(f'Illegal action {action} for seed {seed}')
            if action['action'] == 'move':
                game.move_player(action['direction'])
                moves += 1
            elif action['action'] == 'shoot':
                game.shoot_laser()
                shots += 1
            else:
                raise RuntimeError(f'Unexpected action {action}')
        game.update(1 / FPS)
        if game.game_over or game.wave >= wave_cap + 1:
            break
    ending = 'game_over' if game.game_over else 'wave_cap' if game.wave >= wave_cap + 1 else 'step_limit'
    return dict(
        seed=seed,
        score=game.score,
        waves_cleared=game.wave - 1,
        lives_lost=3 - game.lives,
        steps=step,
        moves=moves,
        shots=shots,
        ending=ending,
    )


def summarise(config, games):
    capped = [g for g in games if g['ending'] == 'wave_cap']

    def stats(key):
        values = [g[key] for g in games]
        return {
            'mean': statistics.mean(values),
            'sd': statistics.stdev(values) if len(values) > 1 else 0,
            'min': min(values),
            'max': max(values),
        }

    return {
        'configuration': config_dict(config),
        'games': games,
        'summary': {
            'runs': len(games),
            'capped': len(capped),
            'cap_rate': len(capped) / len(games),
            'game_over': sum(g['ending'] == 'game_over' for g in games),
            'step_limit': sum(g['ending'] == 'step_limit' for g in games),
            'no_lives_lost': sum(g['lives_lost'] == 0 for g in games),
            'mean_capped_steps': statistics.mean(g['steps'] for g in capped) if capped else None,
            **{key: stats(key) for key in ('score', 'waves_cleared', 'lives_lost', 'steps', 'moves', 'shots')},
        },
    }


def rank_key(result):
    """Prefer reaching the cap, then fewer lives lost and faster capped runs."""
    s = result['summary']
    capped_steps = s['mean_capped_steps'] if s['mean_capped_steps'] is not None else math.inf
    config = result['configuration']
    return (
        -s['cap_rate'],
        s['lives_lost']['mean'],
        -s['waves_cleared']['mean'] if s['capped'] == 0 else 0,
        -s['score']['mean'] if s['capped'] == 0 else 0,
        capped_steps,
        config_key((config['shoot_distance'], config['centroid_tolerance'], config['weight_offset'])),
    )


def evaluate_stage(pool, name, configs, seeds, wave_cap, max_steps, difficulty='standard'):
    """Evaluate all configurations on the same seeds and return ranked results."""
    total = len(configs) * len(seeds)
    print(f'{name}: {len(configs)} configurations × {len(seeds)} seeds = {total} games', flush=True)
    grouped = {config: [] for config in configs}
    futures = {
        pool.submit(run_game, config, seed, wave_cap, max_steps, difficulty): config
        for config in configs
        for seed in seeds
    }
    for done, future in enumerate(as_completed(futures), 1):
        grouped[futures[future]].append(future.result())
        if done == total or done % max(1, total // 100) == 0:
            bar = '#' * (done * 30 // total) + '-' * (30 - done * 30 // total)
            print(
                f'\r{name}: [{bar}] {done}/{total} ({done / total:.0%})', end='\n' if done == total else '', flush=True
            )
    return sorted((summarise(c, sorted(grouped[c], key=lambda x: x['seed'])) for c in configs), key=rank_key)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument('--output', type=Path, help='New results JSON file')
    parser.add_argument('--configuration-output', type=Path, help='New selected-configuration JSON file')
    parser.add_argument('--smoke', action='store_true', help='Run a tiny workflow check, not an evaluation')
    parser.add_argument('--difficulty', choices=('standard', 'hard'), default='standard')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.output = (
        args.output
        or ROOT
        / 'tuning'
        / 'results'
        / f'centroid-{args.difficulty}-{datetime.now().strftime("%Y%m%d-%H%M%S-%f")}.json'
    )
    args.configuration_output = args.configuration_output or selected_configuration_path('centroid', args.difficulty)
    if args.output.exists() or (not args.smoke and args.configuration_output.exists()):
        parser.error('Results or selected-configuration file already exists; choose new output paths')
    return args


def prepare_search(args):
    if args.smoke:
        return {
            'initial': [(1.2, 0.3, 1.0), (1.4, 0.5, None)],
            'initial_seeds': INITIAL_SEEDS[:1],
            'refinement_seeds': REFINEMENT_SEEDS[:1],
            'cap': 1,
            'max_steps': 5000,
            'finalists': 1,
        }
    return {
        'initial': initial_grid(),
        'initial_seeds': INITIAL_SEEDS,
        'refinement_seeds': REFINEMENT_SEEDS,
        'cap': WAVE_CAP,
        'max_steps': MAX_STEPS,
        'finalists': 5,
    }


def run_initial_search(pool, plan, difficulty):
    return evaluate_stage(
        pool, 'Initial', plan['initial'], plan['initial_seeds'], plan['cap'], plan['max_steps'], difficulty
    )


def run_refinement(pool, plan, difficulty, initial):
    top = [
        (
            entry['configuration']['shoot_distance'],
            entry['configuration']['centroid_tolerance'],
            entry['configuration']['weight_offset'],
        )
        for entry in initial[: plan['finalists']]
    ]
    refined = evaluate_stage(
        pool, 'Refinement', refinement_grid(top), plan['refinement_seeds'], plan['cap'], plan['max_steps'], difficulty
    )
    return top, refined


def build_results(args, plan, started, initial, top, refined):
    files = (
        'tuning_evaluation/centroid_tuning.py',
        'tuning_evaluation/common.py',
        'agents/centroid_agent.py',
        'professor_interface/server/logic.py',
    )
    if args.difficulty == 'hard':
        files += ('hard_game/__init__.py', 'hard_game/logic.py')
    return {
        'metadata': {
            'created_at': datetime.now().astimezone().isoformat(),
            'smoke': args.smoke,
            'difficulty': args.difficulty,
            'method': 'selected game logic; one action then one 1/30 second tick; no websocket',
            'fps': FPS,
            'wave_cap_cleared': plan['cap'],
            'max_steps': plan['max_steps'],
            'workers': args.workers,
            'python': platform.python_version(),
            'numpy': np.__version__,
            'platform': platform.platform(),
            'elapsed_seconds': time.monotonic() - started,
            'sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
            'seed_sets': {
                'initial': plan['initial_seeds'],
                'refinement': plan['refinement_seeds'],
            },
            'ranking': 'highest cap rate; lowest mean lives lost; if none reach cap, highest waves then score; lowest mean ticks among capped games; configuration order breaks exact ties',
        },
        'initial': initial,
        'selected_for_refinement': [config_dict(c) for c in top],
        'refinement': refined,
        'best_configuration': refined[0]['configuration'],
    }


def save_results(args, data):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Best: {data["best_configuration"]}\nResults saved to {args.output}', flush=True)
    if not args.smoke:
        save_selected_configuration(
            args.configuration_output,
            agent='centroid',
            difficulty=args.difficulty,
            parameters=data['best_configuration'],
        )


def main():
    args = parse_arguments()
    plan = prepare_search(args)
    started = time.monotonic()
    print(f'Output after all stages: {args.output}', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        initial = run_initial_search(pool, plan, args.difficulty)
        top, refined = run_refinement(pool, plan, args.difficulty, initial)
    data = build_results(args, plan, started, initial, top, refined)
    save_results(args, data)


if __name__ == '__main__':
    main()
