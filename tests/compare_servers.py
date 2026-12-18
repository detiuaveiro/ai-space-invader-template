"""Compare the same agent on both real-time servers via their WebSocket connections."""

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
AGENTS = {
    'ppo': 'agents.ppo_agent',
    'centroid': 'agents.centroid_agent',
    'simple_centroid': 'agents.simple_centroid_agent',
    'random': 'agents.dummy_agent',
}
SERVERS = {
    'professor': 'server.server',
    'custom': 'custom_interface.server',
}


def available_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


async def play(server_name, agent_name, seed, wave_cap, timeout, agent_args):
    port = available_port()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    server = subprocess.Popen(
        [sys.executable, '-m', SERVERS[server_name], '--host', '127.0.0.1', '--port', str(port), '--seed', str(seed)],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    agent = None
    started = time.monotonic()
    try:
        async with asyncio.timeout(timeout):
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError(f'{server_name} server exited before accepting connections')
                try:
                    frontend = await websockets.connect(f'ws://127.0.0.1:{port}/ws')
                    break
                except OSError:
                    await asyncio.sleep(0.1)
            else:
                raise RuntimeError(f'{server_name} server did not start')
            async with frontend:
                await frontend.send(json.dumps({'client': 'frontend'}))
                agent = subprocess.Popen(
                    [
                        sys.executable,
                        '-m',
                        AGENTS[agent_name],
                        '--uri',
                        f'ws://127.0.0.1:{port}/ws',
                        '--seed',
                        str(seed),
                        *agent_args,
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                connected = False
                async for message in frontend:
                    state = json.loads(message)
                    if state.get('player_id') is not None:
                        connected = True
                    if state.get('type') not in ('state', 'update') or not connected:
                        continue
                    if state.get('game_over') or state.get('wave', 1) >= wave_cap + 1:
                        return {
                            'server': server_name,
                            'game_seed': seed,
                            'agent_seed': seed if agent_name == 'random' else None,
                            'score': state['score'],
                            'waves_cleared': state['wave'] - 1,
                            'lives_lost': 3 - state['lives'],
                            'ending': 'game_over' if state.get('game_over') else 'wave_cap',
                            'elapsed_seconds': round(time.monotonic() - started, 3),
                        }
                raise RuntimeError(f'{server_name} connection closed before the game ended')
    finally:
        for process in (agent, server):
            if process and process.poll() is None:
                process.terminate()
                try:
                    await asyncio.to_thread(process.wait, 5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    await asyncio.to_thread(process.wait)


def compare_results(professor, custom):
    """Return the reported game-result fields that differ between servers."""
    keys = ('score', 'waves_cleared', 'lives_lost', 'ending')
    return {key: {'professor': professor[key], 'custom': custom[key]} for key in keys if professor[key] != custom[key]}


async def compare(agent_name, seeds, wave_cap, timeout, agent_args):
    comparisons = []
    for seed in seeds:
        print(f'Comparing {agent_name} with game seed {seed} (up to {wave_cap} waves)...', flush=True)
        professor, custom = await asyncio.gather(
            play('professor', agent_name, seed, wave_cap, timeout, agent_args),
            play('custom', agent_name, seed, wave_cap, timeout, agent_args),
        )
        differences = compare_results(professor, custom)
        comparison = {
            'agent': agent_name,
            'seed': seed,
            'professor': professor,
            'custom': custom,
            'match': not differences,
            'differences': differences,
        }
        print(json.dumps(comparison, indent=2), flush=True)
        comparisons.append(comparison)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=AGENTS, default='centroid')
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=[1000], help='Game seeds; defaults to a development seed'
    )
    parser.add_argument('--waves', type=int, default=1, help='Stop after this many cleared waves (default: 1)')
    parser.add_argument('--timeout', type=float, default=120, help='Maximum seconds per pair (default: 120)')
    parser.add_argument('--output', type=Path, help='Optional new JSON file; existing files are not overwritten')
    parser.add_argument('--shoot-distance', type=float, help='Override the selected centroid agent shooting distance')
    parser.add_argument(
        '--centroid-tolerance', type=float, help='Override the selected centroid agent movement tolerance'
    )
    parser.add_argument('--weight-offset', type=float, help='Override the weighted centroid offset')
    parser.add_argument('--equal-weight', action='store_true', help='Use equal weights for the weighted centroid agent')
    args = parser.parse_args()
    if (
        args.waves < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error('Use positive --waves and --timeout, and unique seeds')
    if any(seed < 0 for seed in args.seeds):
        parser.error('Seeds must be non-negative')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if args.agent in ('random', 'ppo') and (
        args.shoot_distance is not None
        or args.centroid_tolerance is not None
        or args.weight_offset is not None
        or args.equal_weight
    ):
        parser.error('Centroid parameters cannot be used with the selected agent')
    if args.agent != 'centroid' and (args.weight_offset is not None or args.equal_weight):
        parser.error('Weighting options are only available for the centroid agent')
    if args.weight_offset is not None and args.equal_weight:
        parser.error('Choose either --weight-offset or --equal-weight')
    for value, name, allow_zero in (
        (args.shoot_distance, '--shoot-distance', False),
        (args.centroid_tolerance, '--centroid-tolerance', True),
        (args.weight_offset, '--weight-offset', False),
    ):
        if value is not None and (not math.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
            parser.error(f'{name} must be finite and {"non-negative" if allow_zero else "positive"}')
    agent_args = []
    for name, value in (
        ('--shoot-distance', args.shoot_distance),
        ('--centroid-tolerance', args.centroid_tolerance),
        ('--weight-offset', args.weight_offset),
    ):
        if value is not None:
            agent_args.extend((name, str(value)))
    if args.equal_weight:
        agent_args.append('--equal-weight')
    outcomes = asyncio.run(compare(args.agent, args.seeds, args.waves, args.timeout, agent_args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(
                {
                    'created_at': datetime.now().astimezone().isoformat(),
                    'python': platform.python_version(),
                    'method': 'two independent real-time servers with agent WebSocket connections',
                    'wave_cap': args.waves,
                    'timeout_seconds': args.timeout,
                    'agent_arguments': agent_args,
                    'comparisons': outcomes,
                },
                stream,
                indent=2,
            )
            stream.write('\n')
        print(f'Saved to {args.output}')
    if not all(row['match'] for row in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
