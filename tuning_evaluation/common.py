"""Shared runners and summaries for agent tuning."""

import hashlib
import platform
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from agents.simple_centroid_agent import choose_action
from hard_game import game_class

ROOT = Path(__file__).resolve().parents[1]
# Three non-overlapping groups; the final comparison uses the first 100 final seeds.
TRAINING_SEEDS = tuple(range(0, 1000))
DEVELOPMENT_SEEDS = tuple(range(1000, 2000))
FINAL_SEEDS = tuple(range(2000, 3000))
FINAL_COMPARISON_SEEDS = FINAL_SEEDS[:100]
INITIAL_SEEDS = tuple(range(1000, 1030))
REFINEMENT_SEEDS = tuple(range(1100, 1130))
FPS, WAVE_CAP, MAX_STEPS = 30, 200, 200000


def run_game(agent, configuration, seed, wave_cap, max_steps, difficulty='standard'):
    """Run one baseline game directly against the professor's simulation."""
    game = game_class(difficulty)(seed=seed, fps=FPS)
    if agent != 'simple_centroid':
        raise ValueError(f'Unsupported agent: {agent}')
    moves = shots = 0
    for step in range(1, max_steps + 1):
        state = game.get_state()
        action = choose_action(state, configuration['shoot_distance'], configuration['centroid_tolerance'])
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
    return {
        'seed': seed,
        'agent_seed': None,
        'score': game.score,
        'waves_cleared': game.wave - 1,
        'lives_lost': 3 - game.lives,
        'steps': step,
        'moves': moves,
        'shots': shots,
        'ending': ending,
    }


def summarise(configuration, games):
    """Keep individual game results and the aggregate metrics used for ranking."""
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
        'configuration': configuration,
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
    """Rank results by cap rate, waves, lives, score and capped-game duration."""
    summary, config = result['summary'], result['configuration']
    capped_steps = summary['mean_capped_steps'] if summary['mean_capped_steps'] is not None else float('inf')
    return (
        -summary['cap_rate'],
        -summary['waves_cleared']['mean'],
        summary['lives_lost']['mean'],
        -summary['score']['mean'],
        capped_steps,
        config.get('shoot_distance', 0),
        config.get('centroid_tolerance', 0),
    )


def evaluate(pool, stage, agent, configs, seeds, cap, max_steps, difficulty='standard'):
    """Evaluate every configuration on the same seeds and show progress."""
    configs = [dict(config) for config in configs]
    total = len(configs) * len(seeds)
    print(f'{stage}: {len(configs)} configurations × {len(seeds)} seeds = {total} games', flush=True)
    grouped = [[] for _ in configs]
    futures = {
        pool.submit(run_game, agent, c, seed, cap, max_steps, difficulty): i
        for i, c in enumerate(configs)
        for seed in seeds
    }
    for done, future in enumerate(as_completed(futures), 1):
        grouped[futures[future]].append(future.result())
        if done == total or done % max(1, total // 100) == 0:
            filled = done * 30 // total
            print(
                f'\r{stage}: [{"#" * filled}{"-" * (30 - filled)}] {done}/{total} ({done / total:.0%})',
                end='\n' if done == total else '',
                flush=True,
            )
    return sorted(
        (summarise(c, sorted(grouped[i], key=lambda x: x['seed'])) for i, c in enumerate(configs)), key=rank_key
    )


def metadata(agent, seeds, cap, max_steps, workers, elapsed, smoke, script, difficulty='standard'):
    names = [
        script,
        'tuning_evaluation/common.py',
        'professor_interface/server/logic.py',
        'agents/simple_centroid_agent.py',
        'agents/base_agent.py',
    ]
    if difficulty == 'hard':
        names.extend(('hard_game/__init__.py', 'hard_game/logic.py'))
    if agent == 'simple_centroid':
        names.append('agents/centroid_agent.py')  # Supplies the shooting default.
    return {
        'created_at': datetime.now().astimezone().isoformat(),
        'agent': agent,
        'difficulty': difficulty,
        'smoke': smoke,
        'method': 'selected game logic; agent decision then 1/30 second tick; no websocket',
        'game_seed_policy': 'one game per listed seed',
        'agent_seed_policy': 'deterministic agent',
        'seed_sets': seeds,
        'fps': FPS,
        'wave_cap_cleared': cap,
        'max_steps': max_steps,
        'workers': workers,
        'elapsed_seconds': elapsed,
        'python': platform.python_version(),
        'numpy': np.__version__,
        'platform': platform.platform(),
        'sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names},
    }


def selected_configuration_path(agent, difficulty):
    """Return the version-controlled destination for a selected configuration."""
    return ROOT / 'tuning_evaluation' / 'saved' / 'configurations' / f'{agent}_{difficulty}.json'


def save_selected_configuration(path, *, agent, difficulty, parameters):
    """Save the selected agent parameters without overwriting an existing file."""
    import json

    data = {'agent': agent, 'difficulty': difficulty, 'parameters': parameters}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Selected configuration saved: {path}', flush=True)
