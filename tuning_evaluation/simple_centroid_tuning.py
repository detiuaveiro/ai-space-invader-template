"""Tune the simple centroid baseline using two development seed sets."""

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tuning_evaluation.common import (
    INITIAL_SEEDS,
    REFINEMENT_SEEDS,
    WAVE_CAP,
    MAX_STEPS,
    evaluate,
    metadata,
    selected_configuration_path,
    save_selected_configuration,
)

DISTANCES = (1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6)
TOLERANCES = (0.3, 0.5, 0.7)


def initial_grid():
    """Try each shooting distance with each movement tolerance."""
    return [dict(shoot_distance=d, centroid_tolerance=t) for d, t in itertools.product(DISTANCES, TOLERANCES)]


def refine(top):
    """Explore nearby valid values around the leading configurations."""
    choices = set()
    for config in top:
        for d, t in itertools.product((-0.1, 0, 0.1), repeat=2):
            distance = round(config['shoot_distance'] + d, 4)
            tolerance = round(config['centroid_tolerance'] + t, 4)
            if distance > 0 and tolerance >= 0:
                choices.add((distance, tolerance))
    return [dict(shoot_distance=d, centroid_tolerance=t) for d, t in sorted(choices)]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument('--output', type=Path, help='New results JSON file')
    parser.add_argument('--configuration-output', type=Path, help='New selected-configuration JSON file')
    parser.add_argument('--smoke', action='store_true', help='Small workflow check, not an evaluation')
    parser.add_argument('--difficulty', choices=('standard', 'hard'), default='standard')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.output = (
        args.output
        or ROOT
        / 'tuning'
        / 'results'
        / f'simple-centroid-{args.difficulty}-{datetime.now().strftime("%Y%m%d-%H%M%S-%f")}.json'
    )
    args.configuration_output = args.configuration_output or selected_configuration_path(
        'simple_centroid', args.difficulty
    )
    if args.output.exists() or (not args.smoke and args.configuration_output.exists()):
        parser.error('Results or selected-configuration file already exists; choose new output paths')
    return args


def prepare_search(args):
    if args.smoke:
        return {
            'initial': [
                {'shoot_distance': 1.2, 'centroid_tolerance': 0.3},
                {'shoot_distance': 2.0, 'centroid_tolerance': 0.5},
            ],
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
    return evaluate(
        pool,
        'Initial',
        'simple_centroid',
        plan['initial'],
        plan['initial_seeds'],
        plan['cap'],
        plan['max_steps'],
        difficulty,
    )


def run_refinement(pool, plan, difficulty, initial):
    top = [entry['configuration'] for entry in initial[: plan['finalists']]]
    refined = evaluate(
        pool,
        'Refinement',
        'simple_centroid',
        refine(top),
        plan['refinement_seeds'],
        plan['cap'],
        plan['max_steps'],
        difficulty,
    )
    return top, refined


def build_results(args, plan, started, initial, top, refined):
    seeds = {
        'initial': plan['initial_seeds'],
        'refinement': plan['refinement_seeds'],
    }
    return {
        'metadata': metadata(
            'simple_centroid',
            seeds,
            plan['cap'],
            plan['max_steps'],
            args.workers,
            time.monotonic() - started,
            args.smoke,
            'tuning_evaluation/simple_centroid_tuning.py',
            args.difficulty,
        ),
        'ranking': 'highest cap rate; highest mean waves cleared; lowest mean lives lost; highest mean score; lowest mean ticks among capped games; ascending parameter values break exact ties',
        'initial': initial,
        'selected_for_refinement': top,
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
            agent='simple_centroid',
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
