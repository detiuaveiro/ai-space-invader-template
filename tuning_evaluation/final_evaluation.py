"""Compare all selected agents on the reserved final seeds and make report figures."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from agents.centroid_agent import choose_action as choose_centroid_action, weighted_centroid
from agents.simple_centroid_agent import choose_action as choose_simple_action
from hard_game import game_class
from tuning_evaluation.ppo_helpers.observation import ACTIONS, DECISION_INTERVAL, encode
from tuning_evaluation.common import FINAL_COMPARISON_SEEDS, FINAL_SEEDS, FPS, MAX_STEPS, WAVE_CAP, summarise

AGENTS = ('random', 'simple_centroid', 'centroid', 'ppo')
DIFFICULTIES = ('standard', 'hard')
RESULTS_DIRECTORY = ROOT / 'tuning_evaluation' / 'results'
FIGURE_DIRECTORY = ROOT / 'docs' / 'figures'
SAVED_DIRECTORY = ROOT / 'tuning_evaluation' / 'saved'
MODEL_PATHS = {
    difficulty: SAVED_DIRECTORY / 'models' / f'ppo-{difficulty}.zip'
    for difficulty in DIFFICULTIES
}


def load_configurations():
    """Read the selected, version-controlled settings for both centroid agents."""
    configurations = {}
    for agent in ('centroid', 'simple_centroid'):
        configurations[agent] = {}
        for difficulty in DIFFICULTIES:
            path = SAVED_DIRECTORY / 'configurations' / f'{agent}_{difficulty}.json'
            configurations[agent][difficulty] = json.loads(path.read_text())['parameters']
    return configurations


@lru_cache(maxsize=2)
def load_model(path):
    """Load a PPO policy once in each evaluation worker."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    return PPO.load(path, device='cpu')


def choose_action(agent, state, configuration, rng, model, frame):
    """Return the selected agent's next action and its following frame counter."""
    if agent == 'random':
        options = [*state.get('valid_actions', []), None]
        return options[int(rng.integers(len(options)))], frame
    if agent == 'simple_centroid':
        return choose_simple_action(
            state,
            configuration['shoot_distance'],
            configuration['centroid_tolerance'],
        ), frame
    if agent == 'centroid':
        return choose_centroid_action(
            state,
            configuration['shoot_distance'],
            configuration['centroid_tolerance'],
            configuration['weight_offset'],
        ), frame

    action = None
    if frame % DECISION_INTERVAL == 0:
        choice, _ = model.predict(encode(state), deterministic=True)
        command = ACTIONS[int(choice)]
        if command in state.get('valid_actions', []):
            action = command
    return action, frame + 1


def apply_action(game, action):
    """Apply one legal command to the game and return its action category."""
    if not action:
        return None
    if action['action'] == 'move':
        game.move_player(action['direction'])
        return 'move'
    if action['action'] == 'shoot':
        game.shoot_laser()
        return 'shoot'
    raise ValueError(f'Unsupported agent action: {action}')


def run_game(agent, difficulty, seed, agent_seed, configuration, model_path, trace=False):
    """Run one reproducible game directly against the chosen game logic."""
    game = game_class(difficulty)(seed=seed, fps=FPS)
    rng = np.random.default_rng(agent_seed) if agent == 'random' else None
    model = load_model(model_path) if agent == 'ppo' else None
    frame = moves = shots = 0
    trace_rows = []

    for tick in range(1, MAX_STEPS + 1):
        state = game.get_state()
        action, frame = choose_action(agent, state, configuration, rng, model, frame)
        category = apply_action(game, action)
        moves += category == 'move'
        shots += category == 'shoot'
        game.update(1 / FPS)

        if trace and tick <= 1800:
            active = [alien for alien in state['aliens'] if alien.get('active', True)]
            divers = [alien for alien in active if alien.get('is_diving', False)]
            if active:
                player_y = state.get('player_y', 0.0)
                target_x = weighted_centroid(active, player_y, configuration['weight_offset'])
                mean_x = sum(alien['x'] for alien in active) / len(active)
                trace_rows.append({
                    'tick': tick,
                    'player_x': state['player_x'],
                    'weighted_centroid_x': target_x,
                    'mean_alien_x': mean_x,
                    'diver_x': divers[0]['x'] if divers else None,
                    'wave': state['wave'],
                })

        if game.game_over or game.wave >= WAVE_CAP + 1:
            break

    ending = 'game_over' if game.game_over else 'wave_cap' if game.wave >= WAVE_CAP + 1 else 'step_limit'
    result = {
        'seed': seed,
        'agent_seed': agent_seed,
        'score': game.score,
        'waves_cleared': game.wave - 1,
        'lives_lost': 3 - game.lives,
        'steps': tick,
        'moves': moves,
        'shots': shots,
        'ending': ending,
    }
    if trace:
        result['trace'] = trace_rows
    return result


def source_hashes():
    """Record the code and checkpoint versions used for the final results."""
    names = [
        'tuning_evaluation/final_evaluation.py',
        'tuning_evaluation/common.py',
        'professor_interface/server/logic.py',
        'hard_game/logic.py',
        'hard_game/__init__.py',
        'agents/dummy_agent.py',
        'agents/simple_centroid_agent.py',
        'agents/centroid_agent.py',
        'agents/ppo_agent.py',
        'agents/selected_config.py',
        'tuning_evaluation/ppo_helpers/observation.py',
        'tuning_evaluation/report_plots.py',
        'custom_interface/server.py',
        'tuning_evaluation/saved/configurations/centroid_standard.json',
        'tuning_evaluation/saved/configurations/centroid_hard.json',
        'tuning_evaluation/saved/configurations/simple_centroid_standard.json',
        'tuning_evaluation/saved/configurations/simple_centroid_hard.json',
        'tuning_evaluation/saved/models/ppo-standard.json',
        'tuning_evaluation/saved/models/ppo-hard.json',
    ]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    hashes.update({f'tuning_evaluation/saved/models/{path.name}': hashlib.sha256(path.read_bytes()).hexdigest() for path in MODEL_PATHS.values()})
    return hashes


def evaluate_all(seeds, workers):
    """Run every agent on identical seeds and keep per-game and summary results."""
    configurations = load_configurations()
    jobs = []
    for difficulty in DIFFICULTIES:
        for agent in AGENTS:
            for seed in seeds:
                agent_seed = seed if agent == 'random' else None
                config = configurations.get(agent, {}).get(difficulty, {})
                trace = agent == 'centroid' and difficulty == 'standard' and seed == seeds[0]
                jobs.append((agent, difficulty, seed, agent_seed, config, str(MODEL_PATHS[difficulty]), trace))

    results = {difficulty: {} for difficulty in DIFFICULTIES}
    traces = {}
    total = len(jobs)
    print(f'Final comparison: {total} games across {len(seeds)} seeds, {workers} workers', flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_game, *job): job for job in jobs}
        for completed, future in enumerate(as_completed(futures), start=1):
            agent, difficulty, seed, _, _, _, trace = futures[future]
            game = future.result()
            if trace:
                traces['standard_weighted_centroid'] = {
                    'seed': seed,
                    'games': game.pop('trace'),
                }
            results[difficulty].setdefault(agent, []).append(game)
            if completed == total or completed % max(1, total // 100) == 0:
                percent = completed / total
                print(f'\rEvaluated {completed}/{total} games ({percent:.0%})', end='\n' if completed == total else '', flush=True)

    summaries = {}
    for difficulty in DIFFICULTIES:
        summaries[difficulty] = {}
        for agent in AGENTS:
            games = sorted(results[difficulty][agent], key=lambda result: result['seed'])
            results[difficulty][agent] = games
            summaries[difficulty][agent] = summarise({}, games)['summary']

    return results, summaries, traces


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(FINAL_COMPARISON_SEEDS))
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--output', type=Path, help='Results JSON path; defaults to a timestamped file')
    parser.add_argument(
        '--figures',
        type=Path,
        help='Figure output directory; by default figures are written only for the full final seed set',
    )
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Provide one or more unique non-negative game seeds')
    if args.workers < 1:
        parser.error('--workers must be at least one')
    if any(seed not in FINAL_SEEDS for seed in args.seeds):
        parser.error('Final comparison seeds must come from the reserved range 2000–2999')
    for model_path in MODEL_PATHS.values():
        if not model_path.is_file():
            parser.error(f'Missing trained model: {model_path}')
    return args


def main():
    args = parse_arguments()
    timestamp = datetime.now().astimezone().isoformat()
    results_path = args.output or RESULTS_DIRECTORY / f'final-comparison-{datetime.now():%Y%m%d-%H%M%S}.json'
    if results_path.exists():
        raise FileExistsError(f'Results file already exists: {results_path}')
    started = time.monotonic()
    games, summaries, traces = evaluate_all(args.seeds, args.workers)
    import stable_baselines3
    import torch

    report = {
        'metadata': {
            'created_at': timestamp,
            'method': 'direct game logic; one action then one 1/30-second tick; PPO chooses once per three ticks',
            'difficulties': list(DIFFICULTIES),
            'agents': list(AGENTS),
            'game_seeds': args.seeds,
            'random_agent_seed_rule': 'random agent seed equals the game seed',
            'fps': FPS,
            'wave_cap_cleared': WAVE_CAP,
            'max_ticks': MAX_STEPS,
            'workers': args.workers,
            'elapsed_seconds': time.monotonic() - started,
            'python': platform.python_version(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'stable_baselines3': stable_baselines3.__version__,
            'code_and_model_sha256': source_hashes(),
        },
        'games': games,
        'summaries': summaries,
        'behavior_trace': traces,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    print(f'Results saved: {results_path}')
    is_full_final_set = set(args.seeds) == set(FINAL_COMPARISON_SEEDS)
    if is_full_final_set or args.figures is not None:
        from tuning_evaluation.report_plots import create_final_figures

        figure_directory = args.figures or FIGURE_DIRECTORY
        create_final_figures(report, figure_directory)
        print(f'Report figures saved: {figure_directory}')
    else:
        print('Report figures skipped; use all 100 final seeds or pass --figures explicitly.')


if __name__ == '__main__':
    main()
