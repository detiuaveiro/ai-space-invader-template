"""Behavioural checks for the proposed centroid-and-proximity controller."""

import copy
import unittest
from agents.centroid_agent import CentroidAgent, choose_action, parse_args
from custom_interface.server import AUTOMATIC_AGENTS, BrowserGameServer
from server.server import SpaceInvadersGameServer

WEST = {"action": "move", "direction": "WEST"}
EAST = {"action": "move", "direction": "EAST"}
SHOOT = {"action": "shoot"}


def state(aliens, player_x=5, valid_actions=None, wave=1):
    return {
        "player_x": player_x,
        "player_y": 0,
        "aliens": aliens,
        "wave": wave,
        "valid_actions": [WEST, EAST, SHOOT] if valid_actions is None else valid_actions,
    }


def alien(x, y=8, diving=False, active=True):
    return {"x": x, "y": y, "is_diving": diving, "active": active}


class TestCentroidPolicy(unittest.TestCase):
    def test_tracks_centroid_in_both_directions_for_equal_heights(self):
        self.assertEqual(choose_action(state([alien(2), alien(4)], valid_actions=[WEST, EAST])), WEST)
        self.assertEqual(choose_action(state([alien(6), alien(8)], valid_actions=[WEST, EAST])), EAST)
        self.assertIsNone(choose_action(state([alien(2), alien(8)], valid_actions=[WEST, EAST])))

    def test_lower_alien_has_more_centroid_influence(self):
        # Equal horizontal offsets cancel under equal weights; the lower alien
        # should pull the target west of the ship when no diver is active.
        observation = state([alien(2, 2), alien(8, 10)], valid_actions=[WEST, EAST], wave=4)
        self.assertEqual(choose_action(observation), WEST)
        observation['aliens'][0]['y'] = 10
        observation['aliens'][1]['y'] = 2
        self.assertEqual(choose_action(observation), EAST)

    def test_any_attacker_blocks_movement_even_when_far_away_or_on_cooldown(self):
        self.assertIsNone(choose_action(state([alien(9, 8, True), alien(9)])))
        self.assertIsNone(choose_action(state([alien(3, 2, True)], valid_actions=[WEST, EAST])))
        self.assertIsNone(choose_action(state([alien(5, 2, True)], valid_actions=[WEST, EAST])))

    def test_without_attackers_tracks_centroid_in_all_waves(self):
        for wave in (1, 2, 3, 4, 10):
            with self.subTest(wave=wave):
                self.assertEqual(choose_action(state([alien(8), alien(10)], wave=wave)), EAST)
                self.assertEqual(choose_action(state([alien(0), alien(2)], wave=wave)), WEST)
                self.assertIsNone(choose_action(state([alien(2), alien(8)], wave=wave)))

    def test_configured_distance_and_tolerance_change_decisions(self):
        diver = state([alien(5, 1, True)])
        self.assertIsNone(choose_action(diver, shoot_distance=0.5))
        self.assertEqual(choose_action(diver, shoot_distance=1.5), SHOOT)
        formation = state([alien(5.4)], valid_actions=[WEST, EAST])
        self.assertIsNone(choose_action(formation, centroid_tolerance=0.5))
        self.assertEqual(choose_action(formation, centroid_tolerance=0.3), EAST)

    def test_inactive_targets_are_ignored_and_do_not_create_an_attack(self):
        observation = state([alien(7), alien(0, 1, True, active=False)], valid_actions=[WEST, EAST])
        self.assertEqual(choose_action(observation), EAST)
        self.assertIsNone(choose_action(state([alien(5, 1, True, active=False)])))

    def test_tracking_resumes_only_when_the_last_attacker_is_gone(self):
        observation = state([alien(9), alien(8, 8, True)], valid_actions=[WEST, EAST])
        self.assertIsNone(choose_action(observation))
        observation['aliens'][1]['active'] = False
        self.assertEqual(choose_action(observation), EAST)

    def test_game_over_missing_state_empty_wave_and_blocked_actions_idle(self):
        self.assertIsNone(choose_action(None))
        self.assertIsNone(choose_action(state([])))
        observation = state([alien(7)])
        observation['game_over'] = True
        self.assertIsNone(choose_action(observation))
        self.assertIsNone(choose_action(state([alien(0)], valid_actions=[EAST])))

    def test_deterministic_policy_does_not_mutate_observations(self):
        observation = state([alien(2), alien(6)])
        before = copy.deepcopy(observation)
        self.assertEqual(choose_action(observation), choose_action(observation))
        self.assertEqual(observation, before)

    def test_configuration_validation_and_launcher_seed_compatibility(self):
        args = parse_args(['--seed', '42', '--shoot-distance', '2.5'])
        self.assertEqual(args.shoot_distance, 2.5)
        for distance in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                CentroidAgent(shoot_distance=distance)
        with self.assertRaises(ValueError):
            CentroidAgent(centroid_tolerance=-0.1)
        self.assertEqual(AUTOMATIC_AGENTS['centroid'][1], 'agents.centroid_agent')


class TestCentroidServerCompatibility(unittest.IsolatedAsyncioTestCase):
    async def test_policy_generates_same_actions_and_gameplay_in_both_versions(self):
        reference = SpaceInvadersGameServer(seed=42)
        custom = BrowserGameServer(seed=42)
        await reference.on_player_connect(1)
        await custom.on_player_connect(1)
        try:
            for _ in range(600):
                observation = reference.get_agent_state(1)
                action = choose_action(observation)
                if any(alien['is_diving'] for alien in observation['aliens']):
                    self.assertTrue(action is None or action == SHOOT)
                elif not any(a['is_diving'] for a in observation['aliens']):
                    self.assertNotEqual(action, SHOOT)
                self.assertEqual(action, choose_action(custom.get_agent_state(1)))
                if action:
                    self.assertIn(action, reference.game.get_state()['valid_actions'])
                    await reference.process_action(1, action)
                    await custom.process_action(1, action)
                await reference.tick(1 / 30)
                await custom.tick(1 / 30)
                self.assertEqual(reference.game.get_state(), custom.game.get_state())
                if reference.game.game_over:
                    break
        finally:
            await custom.shutdown()
