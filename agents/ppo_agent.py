"""Connect a trained PPO policy to either Space Invaders server."""

import argparse
import asyncio
from pathlib import Path

import torch
from stable_baselines3 import PPO

from agents.base_agent import BaseAgent
from tuning_evaluation.ppo_helpers.observation import ACTIONS, DECISION_INTERVAL, encode

MODEL_DIRECTORY = Path(__file__).resolve().parents[1] / 'tuning_evaluation' / 'saved' / 'models'


def default_model_for_difficulty(difficulty):
    """Return the tuned checkpoint selected for a game mode."""
    if difficulty not in ('standard', 'hard'):
        raise ValueError(f'Unknown difficulty: {difficulty}')
    return MODEL_DIRECTORY / f'ppo-{difficulty}.zip'


class PPOAgent(BaseAgent):
    """Use a trained policy to respond to public server observations."""

    def __init__(self, server_uri='ws://localhost:8765/ws', model_path=None, difficulty='standard'):
        super().__init__(server_uri=server_uri)
        torch.set_num_threads(1)
        self.model_path = Path(model_path) if model_path else default_model_for_difficulty(difficulty)
        self.model = PPO.load(self.model_path, device='cpu')
        self.frame = 0

    async def deliberate(self):
        """Choose an available action every third state message."""
        state = self.current_state
        if not state or state.get('game_over'):
            return None
        frame = self.frame
        self.frame += 1
        if frame % DECISION_INTERVAL:
            return None
        action, _ = self.model.predict(encode(state), deterministic=True)
        command = ACTIONS[int(action)]
        return command if command in state['valid_actions'] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', '-u', default='ws://localhost:8765/ws')
    parser.add_argument('--model', type=Path, help='Override the tuned model selected by difficulty')
    parser.add_argument('--difficulty', choices=('standard', 'hard'), default='standard')
    parser.add_argument(
        '--seed', '-s', type=int, help='Accepted for launcher compatibility; inference is deterministic'
    )
    args = parser.parse_args()
    model_path = args.model or default_model_for_difficulty(args.difficulty)
    if not model_path.is_file():
        parser.error(f'Model not found: {model_path}. Run python tuning_evaluation/ppo_tuning.py first.')
    asyncio.run(PPOAgent(args.uri, model_path, args.difficulty).run())


if __name__ == '__main__':
    main()
