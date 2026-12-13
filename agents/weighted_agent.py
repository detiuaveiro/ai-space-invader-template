"""Choose actions using a weighted sum of four game features."""

import asyncio
from dataclasses import dataclass
from typing import Any

from agents.base_agent import BaseAgent


@dataclass(frozen=True)
class Weights:
    danger: float = 8.0
    shoot_opportunity: float = 2.0
    alignment: float = 1.0
    movement_cost: float = 0.35


class WeightedAgent(BaseAgent):
    def __init__(self, weights: Weights = Weights(), server_uri: str = "ws://localhost:8765/ws") -> None:
        super().__init__(server_uri)
        self.weights = weights
        self.dive_targets: dict[int, float] = {}

    async def deliberate(self) -> dict[str, Any] | None:
        """Track diving aliens and choose the highest-scoring valid action or wait."""
        state = self.current_state
        if not state or state["game_over"] or not state["aliens"]:
            self.dive_targets.clear()
            return None

        player_x = state["player_x"]
        aliens = state["aliens"]
        threats = [alien for alien in aliens if alien["is_diving"] and alien["y"] <= 3]
        self.dive_targets = {
            alien["index"]: self.dive_targets.get(alien["index"], player_x)
            for alien in threats
        }

        def target_distance(x: float) -> float:
            return min(abs(x - alien["x"]) for alien in aliens)

        current_distance = target_distance(player_x)

        def score(action: dict[str, Any] | None) -> float:
            """Rate a candidate action using the four weighted features."""
            candidate = action or {}
            direction = candidate.get("direction")
            step = {"WEST": -1, "EAST": 1}.get(direction, 0)
            next_x = player_x + step
            danger = 0.0
            for alien in threats:
                target_x = self.dive_targets[alien["index"]]
                distance = min(abs(next_x - target_x), abs(next_x - alien["x"]))
                proximity = max(0.0, 1.0 - distance / 1.5)
                danger = max(danger, proximity / (1.0 + alien["y"]))

            shoot_opportunity = 0.0
            if candidate.get("action") == "shoot":
                shoot_opportunity = max(0.0, 1.0 - current_distance / 0.8)

            alignment = current_distance - target_distance(next_x)
            return (
                -self.weights.danger * danger
                + self.weights.shoot_opportunity * shoot_opportunity
                + self.weights.alignment * alignment
                - self.weights.movement_cost * abs(step)
            )

        return max([None, *state["valid_actions"]], key=score)


if __name__ == "__main__":
    asyncio.run(WeightedAgent().run())
