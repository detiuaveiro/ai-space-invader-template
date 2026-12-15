"""Simulate one Space Invaders episode and report the results."""

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from agents.base_agent import BaseAgent
from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, load_weights
from server.logic import SpaceInvaders


@dataclass
class EpisodeResult:
    game_seed: int
    score: int
    waves_cleared: int
    lives_lost: int
    steps: int
    stop_reason: str
    first_life_lost_step: int | None = None
    life_lost_steps: tuple[int, ...] = ()


async def run_episode(
    agent: BaseAgent,
    game_seed: int,
    max_steps: int = 3600,
) -> EpisodeResult:
    """Simulate a seeded game until game over or the step limit and return its results."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    game = SpaceInvaders(seed=game_seed, fps=30)
    initial_lives = game.lives
    dt = 1 / game.fps
    lives_before = initial_lives
    life_lost_steps = []

    for step in range(1, max_steps + 1):
        state = game.get_state()
        agent.current_state = state
        action = await agent.deliberate()

        if action is not None:
            if action not in state["valid_actions"]:
                raise ValueError(f"Invalid action at step {step}: {action}")

            if action["action"] == "move":
                game.move_player(action["direction"])
            elif action["action"] == "shoot":
                game.shoot_laser()

        game.update(dt)
        life_lost_steps.extend([step] * (lives_before - game.lives))
        lives_before = game.lives

        if game.game_over:
            break

    return EpisodeResult(
        game_seed=game_seed,
        score=game.score,
        waves_cleared=game.wave - 1,
        lives_lost=initial_lives - game.lives,
        steps=step,
        stop_reason="game_over" if game.game_over else "max_steps",
        first_life_lost_step=life_lost_steps[0] if life_lost_steps else None,
        life_lost_steps=tuple(life_lost_steps),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an agent for one episode.")
    parser.add_argument("--agent", choices=["dummy", "scripted", "weighted"], default="dummy")
    parser.add_argument("--game-seed", type=int, default=42)
    parser.add_argument("--agent-seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--weights", type=Path, help="JSON weights for the weighted agent.")
    args = parser.parse_args()

    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")

    if args.weights and args.agent != "weighted":
        parser.error("--weights requires --agent weighted")

    logging.getLogger().setLevel(logging.WARNING)

    if args.agent == "dummy":
        agent = DummyAgent(seed=args.agent_seed)
    elif args.agent == "scripted":
        agent = ScriptedAgent()
    else:
        agent = WeightedAgent(load_weights(args.weights)) if args.weights else WeightedAgent()
    result = asyncio.run(run_episode(agent, args.game_seed, args.max_steps))

    summary = {
        "agent": args.agent,
        "max_steps": args.max_steps,
        **asdict(result),
    }
    if args.agent == "dummy":
        summary["agent_seed"] = args.agent_seed
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
