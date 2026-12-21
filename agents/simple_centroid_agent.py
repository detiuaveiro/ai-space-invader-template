"""Simple baseline: track the mean alien x and shoot nearby divers."""

import argparse
import asyncio
import math
from typing import Any, Mapping

from agents.base_agent import BaseAgent
from agents.selected_config import load_selected_configuration
from agents.centroid_agent import DEFAULT_SHOOT_DISTANCE

DEFAULT_TOLERANCE = 0.5


def unweighted_centroid(aliens: list[Mapping[str, Any]]) -> float | None:
    active = [alien for alien in aliens if alien.get('active', True)]
    return math.fsum(alien['x'] for alien in active) / len(active) if active else None


def choose_action(
    state: Mapping[str, Any] | None,
    shoot_distance: float = DEFAULT_SHOOT_DISTANCE,
    centroid_tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, str] | None:
    if not state or state.get('game_over'):
        return None
    aliens = [alien for alien in state.get('aliens', []) if alien.get('active', True)]
    if not aliens:
        return None
    actions = state.get('valid_actions', [])
    shoot = {'action': 'shoot'}
    divers = [alien for alien in aliens if alien.get('is_diving', False)]
    player_y = state.get('player_y', 0.0)
    close_diver = any(
        math.hypot(alien['x'] - state['player_x'], alien['y'] - player_y) <= shoot_distance for alien in divers
    )
    if shoot in actions and (not divers or close_diver):
        return shoot
    target = unweighted_centroid(aliens)
    assert target is not None
    delta = target - state['player_x']
    # The ship moves in whole cells; a half-cell deadband avoids oscillation.
    if abs(delta) <= centroid_tolerance:
        return None
    move = {'action': 'move', 'direction': 'EAST' if delta > 0 else 'WEST'}
    return move if move in actions else None


class SimpleCentroidAgent(BaseAgent):
    def __init__(
        self,
        server_uri: str = 'ws://localhost:8765/ws',
        shoot_distance: float = DEFAULT_SHOOT_DISTANCE,
        centroid_tolerance: float = DEFAULT_TOLERANCE,
    ) -> None:
        if not math.isfinite(shoot_distance) or shoot_distance <= 0:
            raise ValueError('shoot_distance must be finite and positive')
        if not math.isfinite(centroid_tolerance) or centroid_tolerance < 0:
            raise ValueError('centroid_tolerance must be finite and non-negative')
        super().__init__(server_uri=server_uri)
        self.shoot_distance = shoot_distance
        self.centroid_tolerance = centroid_tolerance

    async def deliberate(self) -> dict[str, str] | None:
        return choose_action(self.current_state, self.shoot_distance, self.centroid_tolerance)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Follow the unweighted centroid and shoot nearby attackers')
    parser.add_argument('--uri', '-u', default='ws://localhost:8765/ws', help='Game WebSocket URI')
    parser.add_argument('--shoot-distance', type=float, default=None)
    parser.add_argument('--centroid-tolerance', type=float, default=None)
    parser.add_argument(
        '--seed',
        '-s',
        type=int,
        default=None,
        help='Accepted for launcher compatibility; this policy uses no randomness',
    )
    parser.add_argument('--difficulty', choices=('standard', 'hard'), default='standard')
    args = parser.parse_args(argv)
    try:
        selected = load_selected_configuration('simple_centroid', args.difficulty)
    except ValueError as error:
        parser.error(str(error))
    if args.shoot_distance is None:
        args.shoot_distance = selected['shoot_distance']
    if args.centroid_tolerance is None:
        args.centroid_tolerance = selected['centroid_tolerance']
    if not math.isfinite(args.shoot_distance) or args.shoot_distance <= 0:
        parser.error('--shoot-distance must be finite and positive')
    if not math.isfinite(args.centroid_tolerance) or args.centroid_tolerance < 0:
        parser.error('--centroid-tolerance must be finite and non-negative')
    return args


def main() -> None:
    args = parse_args()
    asyncio.run(
        SimpleCentroidAgent(
            server_uri=args.uri, shoot_distance=args.shoot_distance, centroid_tolerance=args.centroid_tolerance
        ).run()
    )


if __name__ == '__main__':
    main()
