"""Behavioural and server compatibility checks for the simple baseline."""

import unittest

from agents.simple_centroid_agent import choose_action
from custom_interface.server import AUTOMATIC_AGENTS, BrowserGameServer
from server.server import SpaceInvadersGameServer

WEST = {'action': 'move', 'direction': 'WEST'}
EAST = {'action': 'move', 'direction': 'EAST'}
SHOOT = {'action': 'shoot'}


def observation(aliens, actions, player_x=5):
    return {'aliens': aliens, 'player_x': player_x, 'valid_actions': actions}


class SimpleCentroidTests(unittest.TestCase):
    def test_free_fire_and_diving_attack_behaviour(self):
        self.assertEqual(choose_action(observation([{'x': 9, 'y': 8}], [SHOOT, EAST])), SHOOT)
        far = observation([{'x': 9, 'y': 8, 'is_diving': True}], [SHOOT, EAST])
        self.assertEqual(choose_action(far), EAST)
        close = observation([{'x': 5, 'y': 0.1, 'is_diving': True}], [SHOOT, EAST])
        self.assertEqual(choose_action(close), SHOOT)

    def test_tracks_unweighted_centroid_during_cooldown_including_divers(self):
        aliens = [{'x': 2, 'y': 2, 'is_diving': True}, {'x': 6, 'y': 9}]
        self.assertEqual(choose_action(observation(aliens, [WEST, EAST])), WEST)
        self.assertEqual(choose_action(observation([{'x': 8}], [WEST, EAST])), EAST)
        self.assertIsNone(choose_action(observation([{'x': 5.5}], [WEST, EAST])))

    def test_configured_parameters_control_shooting_and_movement(self):
        diver = observation([{'x': 5, 'y': 1, 'is_diving': True}], [SHOOT, EAST])
        self.assertIsNone(choose_action(diver, shoot_distance=0.5))
        self.assertEqual(choose_action(diver, shoot_distance=1.5), SHOOT)
        formation = observation([{'x': 5.4, 'y': 8}], [WEST, EAST])
        self.assertIsNone(choose_action(formation, centroid_tolerance=0.5))
        self.assertEqual(choose_action(formation, centroid_tolerance=0.3), EAST)

    def test_ignores_inactive_and_unavailable_moves_and_game_over(self):
        self.assertIsNone(choose_action(None))
        self.assertIsNone(choose_action(observation([{'x': 9, 'active': False}], [SHOOT])))
        self.assertIsNone(choose_action(observation([{'x': 9}], [WEST])))
        self.assertIsNone(choose_action({**observation([{'x': 9}], [SHOOT]), 'game_over': True}))
        self.assertEqual(AUTOMATIC_AGENTS['simple_centroid'][1], 'agents.simple_centroid_agent')


class SimpleCentroidCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_actions_and_gameplay_across_servers(self):
        reference, custom = SpaceInvadersGameServer(seed=42), BrowserGameServer(seed=42)
        await reference.on_player_connect(1)
        await custom.on_player_connect(1)
        for _ in range(600):
            action = choose_action(reference.get_agent_state(1))
            self.assertEqual(action, choose_action(custom.get_agent_state(1)))
            if action:
                self.assertIn(action, reference.game.get_state()['valid_actions'])
                await reference.process_action(1, action)
                await custom.process_action(1, action)
            await reference.tick(1 / 30)
            await custom.tick(1 / 30)
            self.assertEqual(reference.game.get_state(), custom.game.get_state())


class SimpleOverlayTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlay_tracks_unweighted_centroid_without_changing_observation(self):
        server = BrowserGameServer(seed=42)
        await server.on_player_connect(1)
        server.control_mode = 'automatic'
        server.agent_name = 'Simple centroid agent'
        before = server.get_agent_state(1)
        server.overlay_enabled = True
        overlay = server.get_state()['overlay']
        self.assertEqual(overlay['kind'], 'simple')
        self.assertAlmostEqual(overlay['centroid_x'], sum(a['x'] for a in before['aliens']) / len(before['aliens']))
        self.assertEqual(server.get_agent_state(1), before)
