"""Play Space Invaders using simple dodge, shoot, and movement rules."""

import asyncio
from typing import Any

from agents.base_agent import BaseAgent


def choose_action(state: dict[str, Any], target: dict[str, Any] | None = None) -> dict[str, str] | None:
    """Prioritize dodging, shooting, then moving toward the nearest target."""
    if state["game_over"] or not state["aliens"]:
        return None

    player_x = state["player_x"]
    aliens = state["aliens"]
    valid_actions = state["valid_actions"]
    moves = [action for action in valid_actions if action["action"] == "move"]
    divers = [alien for alien in aliens if alien["is_diving"] and alien["y"] <= 3]
    threats = [alien for alien in divers if abs(alien["x"] - player_x) <= 1]
    if threats and moves:
        threat = min(threats, key=lambda alien: alien["y"])

        def distance_after_move(move: dict[str, str]) -> float:
            step = -1 if move["direction"] == "WEST" else 1
            return abs(player_x + step - threat["x"])

        escape = max(moves, key=distance_after_move)
        if distance_after_move(escape) > abs(player_x - threat["x"]):
            return escape

    if target is None:
        target = min(aliens, key=lambda alien: abs(alien["x"] - player_x))
    offset = target["x"] - player_x
    if abs(offset) <= 0.5:
        shoot = {"action": "shoot"}
        return shoot if shoot in valid_actions else None

    direction = "WEST" if offset < 0 else "EAST"
    move = {"action": "move", "direction": direction}
    next_x = player_x + (-1 if direction == "WEST" else 1)
    if any(abs(next_x - alien["x"]) <= 1 for alien in divers):
        return None
    return move if move in valid_actions else None


class ScriptedAgent(BaseAgent):
    def __init__(self, server_uri: str = "ws://localhost:8765/ws") -> None:
        super().__init__(server_uri)
        self.target_index: int | None = None
        self.round_state: tuple[int, int] | None = None

    async def deliberate(self) -> dict[str, str] | None:
        """Keep tracking the current target until another is clearly closer."""
        state = self.current_state
        if not state or state["game_over"] or not state["aliens"]:
            self.target_index = None
            self.round_state = None
            return None

        round_state = (state["wave"], state["lives"])
        aliens = state["aliens"]
        player_x = state["player_x"]
        nearest = min(aliens, key=lambda alien: abs(alien["x"] - player_x))
        target = nearest
        if round_state == self.round_state:
            current = next((alien for alien in aliens if alien["index"] == self.target_index), None)
            if current is not None and abs(current["x"] - player_x) <= abs(nearest["x"] - player_x) + 0.25:
                target = current

        self.target_index = target["index"]
        self.round_state = round_state
        return choose_action(state, target)


if __name__ == "__main__":
    asyncio.run(ScriptedAgent().run())
