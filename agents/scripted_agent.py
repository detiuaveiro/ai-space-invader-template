"""Play Space Invaders using simple dodge, shoot, and movement rules."""

import asyncio
from typing import Any

from agents.base_agent import BaseAgent


def choose_action(state: dict[str, Any]) -> dict[str, str] | None:
    """Prioritize dodging, shooting, then moving toward the nearest target."""
    if state["game_over"] or not state["aliens"]:
        return None

    player_x = state["player_x"]
    aliens = state["aliens"]
    valid_actions = state["valid_actions"]
    moves = [action for action in valid_actions if action["action"] == "move"]
    threats = [
        alien for alien in aliens
        if alien["is_diving"] and alien["y"] <= 3 and abs(alien["x"] - player_x) <= 1
    ]
    if threats and moves:
        threat = min(threats, key=lambda alien: alien["y"])

        def distance_after_move(move: dict[str, str]) -> float:
            """Return the horizontal distance to the threat after moving."""
            step = -1 if move["direction"] == "WEST" else 1
            return abs(player_x + step - threat["x"])

        escape = max(moves, key=distance_after_move)
        if distance_after_move(escape) > abs(player_x - threat["x"]):
            return escape

    target = min(aliens, key=lambda alien: abs(alien["x"] - player_x))
    offset = target["x"] - player_x
    if abs(offset) <= 0.5:
        shoot = {"action": "shoot"}
        return shoot if shoot in valid_actions else None

    direction = "WEST" if offset < 0 else "EAST"
    move = {"action": "move", "direction": direction}
    return move if move in valid_actions else None


class ScriptedAgent(BaseAgent):
    async def deliberate(self) -> dict[str, str] | None:
        if self.current_state is None:
            return None
        return choose_action(self.current_state)


if __name__ == "__main__":
    asyncio.run(ScriptedAgent().run())
