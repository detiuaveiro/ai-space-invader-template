"""Checks for the PPO observation, environment, reward and decision schedule."""

import asyncio
import unittest
from unittest.mock import Mock, patch
import numpy as np

try:
    import gymnasium  # noqa: F401
    import stable_baselines3  # noqa: F401

    HAS_PPO = True
except ImportError:
    HAS_PPO = False


@unittest.skipUnless(HAS_PPO, 'Install the optional PPO dependencies')
class PPOTests(unittest.TestCase):
    def test_observation_uses_public_game_state_and_expected_shape(self):
        from tuning_evaluation.ppo_helpers.environment import InvadersEnv
        from tuning_evaluation.ppo_helpers.observation import encode

        env = InvadersEnv(seed_value=1000)
        state, _ = env.reset()
        self.assertEqual(state.shape, (22,))
        self.assertEqual(state.dtype, np.float32)
        np.testing.assert_array_equal(state, encode(env.game.get_state()))
        self.assertEqual(state[0], 0.5)
        self.assertEqual(state[2], 1)

    def test_same_seed_and_actions_produce_same_game(self):
        from tuning_evaluation.ppo_helpers.environment import InvadersEnv

        first, second = InvadersEnv(seed_value=1000), InvadersEnv(seed_value=1000)
        first.reset()
        second.reset()
        for action in [0, 3, 1, 0, 2, 3] * 30:
            a = first.step(action)
            b = second.step(action)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])
            if a[2] or a[3]:
                break

    def test_interval_tick_limit_and_reward(self):
        from tuning_evaluation.ppo_helpers.environment import InvadersEnv

        env = InvadersEnv(seed_value=1000, max_ticks=2)
        env.reset()
        _, reward, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertAlmostEqual(reward, -0.002)
        self.assertEqual(info['steps'], 2)
        self.assertEqual(info['ending'], 'step_limit')

    def test_agent_decides_every_three_messages_and_filters_illegal_actions(self):
        from agents.ppo_agent import PPOAgent
        from tuning_evaluation.ppo_helpers.environment import InvadersEnv

        env = InvadersEnv(seed_value=1000)
        env.reset()
        state = env.game.get_state()
        with patch('agents.ppo_agent.PPO.load') as load:
            load.return_value = Mock(predict=Mock(return_value=(np.array(3), None)))
            agent = PPOAgent(model_path='unused.zip')
        agent.current_state = state
        actions = [asyncio.run(agent.deliberate()) for _ in range(4)]
        self.assertEqual(actions, [{'action': 'shoot'}, None, None, {'action': 'shoot'}])
        state['valid_actions'] = []
        agent.frame = 0
        self.assertIsNone(asyncio.run(agent.deliberate()))


if __name__ == '__main__':
    unittest.main()
