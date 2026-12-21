"""Hold position during dives; otherwise track the wave centroid.

This policy deliberately uses proximity alone, without a firing-line check,
interception prediction or evasive movement. It reads only normal observations.
"""

import argparse
import asyncio
import math
from typing import Any, Mapping

from agents.base_agent import BaseAgent
from agents.selected_config import load_selected_configuration

DEFAULT_SHOOT_DISTANCE = 1.9
DEFAULT_CENTROID_TOLERANCE = 0.4
DEFAULT_WEIGHT_OFFSET = 1.0
Action = dict[str, str]


def weighted_centroid(
    aliens: list[Mapping[str, Any]], player_y: float, weight_offset: float | None = DEFAULT_WEIGHT_OFFSET
) -> float | None:
    """Horizontal target for active aliens, or None when none remain."""
    active = [alien for alien in aliens if alien.get("active", True)]
    if not active:
        return None
    if weight_offset is not None and (not math.isfinite(weight_offset) or weight_offset <= 0):
        raise ValueError("weight_offset must be finite and positive, or None for equal weights")
    weights = (
        [1.0] * len(active)
        if weight_offset is None
        else [1.0 / (max(0.0, alien["y"] - player_y) + weight_offset) for alien in active]
    )
    return math.fsum(alien["x"] * weight for alien, weight in zip(active, weights)) / math.fsum(weights)


def choose_action(
    state: Mapping[str, Any] | None,
    shoot_distance: float = DEFAULT_SHOOT_DISTANCE,
    centroid_tolerance: float = DEFAULT_CENTROID_TOLERANCE,
    weight_offset: float | None = DEFAULT_WEIGHT_OFFSET,
) -> Action | None:
    """Return one legal action, or None to idle. Parameters are in grid cells."""
    if not state or state.get("game_over"):
        return None
    aliens = [alien for alien in state.get("aliens", []) if alien.get("active", True)]
    if not aliens:
        return None

    valid_actions = state.get("valid_actions", [])
    player_x = state["player_x"]
    player_y = state.get("player_y", 0.0)
    shoot = {"action": "shoot"}
    divers = [alien for alien in aliens if alien.get("is_diving", False)]
    if divers:
        # Never reposition during an attack, including while the gun cools down.
        if shoot in valid_actions and any(
            (alien["x"] - player_x) ** 2 + (alien["y"] - player_y) ** 2 <= shoot_distance**2 for alien in divers
        ):
            return shoot
        return None

    centroid_x = weighted_centroid(aliens, player_y, weight_offset)
    assert centroid_x is not None
    difference = centroid_x - player_x
    if abs(difference) <= centroid_tolerance:
        return None
    move = {"action": "move", "direction": "EAST" if difference > 0 else "WEST"}
    return move if move in valid_actions else None


class CentroidAgent(BaseAgent):
    def __init__(
        self,
        server_uri: str = "ws://localhost:8765/ws",
        shoot_distance: float = DEFAULT_SHOOT_DISTANCE,
        centroid_tolerance: float = DEFAULT_CENTROID_TOLERANCE,
        weight_offset: float | None = DEFAULT_WEIGHT_OFFSET,
    ) -> None:
        if not math.isfinite(shoot_distance) or shoot_distance <= 0:
            raise ValueError("shoot_distance must be finite and greater than zero")
        if not math.isfinite(centroid_tolerance) or centroid_tolerance < 0:
            raise ValueError("centroid_tolerance must be finite and non-negative")
        if weight_offset is not None and (not math.isfinite(weight_offset) or weight_offset <= 0):
            raise ValueError("weight_offset must be finite and positive, or None for equal weights")
        super().__init__(server_uri=server_uri)
        self.shoot_distance = shoot_distance
        self.centroid_tolerance = centroid_tolerance
        self.weight_offset = weight_offset

    async def deliberate(self) -> Action | None:
        return choose_action(self.current_state, self.shoot_distance, self.centroid_tolerance, self.weight_offset)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Centroid tracking and proximity shooting agent")
    parser.add_argument("--uri", "-u", default="ws://localhost:8765/ws", help="Game WebSocket URI")
    parser.add_argument(
        "--shoot-distance",
        type=float,
        default=None,
        help="Override the selected shooting distance",
    )
    parser.add_argument(
        "--centroid-tolerance",
        type=float,
        default=None,
        help="Override the selected movement tolerance",
    )
    parser.add_argument(
        "--weight-offset",
        type=float,
        default=None,
        help="Override the selected height-weighting offset",
    )
    parser.add_argument("--equal-weight", action="store_true", help="Use equal alien weights")
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Accepted for launcher compatibility; this policy uses no randomness",
    )
    parser.add_argument("--difficulty", choices=("standard", "hard"), default="standard")
    args = parser.parse_args(argv)
    try:
        selected = load_selected_configuration('centroid', args.difficulty)
    except ValueError as error:
        parser.error(str(error))
    if args.shoot_distance is None:
        args.shoot_distance = selected['shoot_distance']
    if args.centroid_tolerance is None:
        args.centroid_tolerance = selected['centroid_tolerance']
    if args.weight_offset is None:
        args.weight_offset = selected['weight_offset']
        if args.weight_offset is None:
            args.equal_weight = True
    if not math.isfinite(args.shoot_distance) or args.shoot_distance <= 0:
        parser.error("--shoot-distance must be finite and greater than zero")
    if not math.isfinite(args.centroid_tolerance) or args.centroid_tolerance < 0:
        parser.error("--centroid-tolerance must be finite and non-negative")
    if args.weight_offset is not None and (not math.isfinite(args.weight_offset) or args.weight_offset <= 0):
        parser.error("--weight-offset must be finite and greater than zero")
    return args


def main() -> None:
    args = parse_args()
    asyncio.run(
        CentroidAgent(
            server_uri=args.uri,
            shoot_distance=args.shoot_distance,
            centroid_tolerance=args.centroid_tolerance,
            weight_offset=None if args.equal_weight else args.weight_offset,
        ).run()
    )


if __name__ == "__main__":
    main()
