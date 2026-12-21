"""Checks for the professor's supplied random agent."""

import unittest
from agents.dummy_agent import DummyAgent


class RandomAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_seed_repeats_decisions_and_only_selects_available_actions(self):
        actions = [{'action': 'move', 'direction': 'WEST'}, {'action': 'shoot'}]
        state = {'valid_actions': actions, 'game_over': False}
        a, b = DummyAgent(seed=123), DummyAgent(seed=123)
        a.current_state = b.current_state = state
        left, right = [], []
        for _ in range(100):
            left.append(await a.deliberate())
            right.append(await b.deliberate())
        self.assertEqual(left, right)
        self.assertTrue(all(action is None or action in actions for action in left))
        self.assertIn(None, left)
        self.assertIn(actions[0], left)
        self.assertIn(actions[1], left)

    async def test_missing_state_and_game_over_idle(self):
        agent = DummyAgent(seed=123)
        self.assertIsNone(await agent.deliberate())
        agent.current_state = {'game_over': True, 'valid_actions': [{'action': 'shoot'}]}
        self.assertIsNone(await agent.deliberate())
