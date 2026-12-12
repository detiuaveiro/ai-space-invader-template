"""Gymnasium adapter around the unchanged professor game logic."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from hard_game import game_class
from tuning_evaluation.ppo_helpers.observation import ACTIONS, DECISION_INTERVAL, encode

FPS = 30


class InvadersEnv(gym.Env):
    """Advance the reference game between PPO decisions at the normal simulation rate."""

    def __init__(self, *, seed_value=None, wave_cap=50, max_ticks=200000, difficulty='standard'):
        self.seed_value, self.wave_cap, self.max_ticks = seed_value, wave_cap, max_ticks
        self.difficulty = difficulty
        self.game_type = game_class(difficulty)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(-3, 3, shape=(22,), dtype=np.float32)
        self.game = None
        self.ticks = self.moves = self.shots = 0

    def reset(self, *, seed=None, options=None):
        """Start a fixed-seed evaluation game or sample a training seed."""
        super().reset(seed=seed)
        game_seed = self.seed_value if self.seed_value is not None else int(self.np_random.integers(0, 1000))
        self.game = self.game_type(seed=game_seed, fps=FPS)
        self.ticks = self.moves = self.shots = 0
        return encode(self.game.get_state()), {'game_seed': game_seed}

    def step(self, action):
        """Apply one action, then advance up to three ticks and accumulate reward."""
        game = self.game
        if game is None:
            raise RuntimeError('Reset the environment before stepping')
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action: {action}')
        reward = 0.0

        # Only the first tick receives an action; the rest let the game advance.
        for tick in range(DECISION_INTERVAL):
            previous_score, previous_wave, previous_lives = game.score, game.wave, game.lives
            if tick == 0 and ACTIONS[action] in game.get_state()['valid_actions']:
                if action in (1, 2):
                    game.move_player(ACTIONS[action]['direction'])
                    self.moves += 1
                elif action == 3:
                    game.shoot_laser()
                    self.shots += 1
            game.update(1 / FPS)
            self.ticks += 1
            # A death resets score to the checkpoint, so do not reward that score change.
            lost = previous_lives - game.lives
            if not lost:
                reward += max(0, game.score - previous_score) / 10
            reward += game.wave - previous_wave - 15 * lost - 0.001
            if game.game_over or game.wave > self.wave_cap or self.ticks >= self.max_ticks:
                break
        terminated = game.game_over
        truncated = not terminated and (game.wave > self.wave_cap or self.ticks >= self.max_ticks)
        if terminated:
            ending = 'game_over'
        elif game.wave > self.wave_cap:
            ending = 'wave_cap'
        elif truncated:
            ending = 'step_limit'
        else:
            ending = None
        info = {
            'score': game.score,
            'waves_cleared': game.wave - 1,
            'lives_lost': 3 - game.lives,
            'steps': self.ticks,
            'moves': self.moves,
            'shots': self.shots,
            'ending': ending,
        }
        return encode(game.get_state()), reward, terminated, truncated, info
