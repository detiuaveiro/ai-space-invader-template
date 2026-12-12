"""Hard-mode progression and continuity without changing the reference game."""

import copy
import math
import unittest

from hard_game import game_class
from hard_game.logic import HardSpaceInvaders
from professor_interface.server.logic import SpaceInvaders
from custom_interface.server import BrowserGameServer


class HardModeTests(unittest.TestCase):
    def test_selects_independent_game_class(self):
        self.assertIs(game_class('standard'), SpaceInvaders)
        self.assertIs(game_class('hard'), HardSpaceInvaders)
        with self.assertRaises(ValueError):
            game_class('invalid')

    def test_progression_matches_proposal(self):
        game = HardSpaceInvaders(seed=1000)
        for wave, speed, interval, divers in (
            (5, 14, 1, 3),
            (10, 15.25, 0.75, 4),
            (15, 16.5, 0.5, 5),
            (19, 17.5, 0.3, 5),
            (21, 18, 0.3, 5),
            (200, 18, 0.3, 5),
        ):
            with self.subTest(wave=wave):
                game.wave, game.score = wave, 400
                self.assertAlmostEqual(game.dive_speed(), speed)
                self.assertAlmostEqual(game.dive_cooldown_now(), interval)
                self.assertEqual(game.max_divers(), divers)

    def test_first_five_waves_use_reference_difficulty(self):
        original, hard = SpaceInvaders(seed=1000), HardSpaceInvaders(seed=1000)
        for wave in range(1, 6):
            for score in (0, 10, 100, 400):
                original.wave = hard.wave = wave
                original.score = hard.score = score
                self.assertEqual(original.dive_speed(), hard.dive_speed())
                self.assertEqual(original.dive_cooldown_now(), hard.dive_cooldown_now())
                self.assertEqual(original.max_divers(), hard.max_divers())

    def test_score_change_does_not_rewrite_formation_phase(self):
        game = HardSpaceInvaders(seed=1000)
        game.time_since_last_dive = -10000
        for _ in range(600):
            game.update(1 / 30)
        previous_phase = game.formation_phase
        before = copy.deepcopy(game)
        game.score += 10
        game.update(1 / 30)
        before.update(1 / 30)
        self.assertAlmostEqual(game.formation_phase - previous_phase, game.dive_speed() / 8 / 30)
        # Same phase so far; a different speed changes only this tick's movement.
        for hard_alien, unchanged_alien in zip(game.aliens, before.aliens):
            self.assertLess(math.hypot(hard_alien.x - unchanged_alien.x, hard_alien.y - unchanged_alien.y), 0.02)

    def test_elapsed_time_and_phase_reset(self):
        game = HardSpaceInvaders(seed=1000)
        for _ in range(10):
            game.update(1 / 30)
        self.assertAlmostEqual(game.time_elapsed, 10 / 30)
        self.assertGreater(game.formation_phase, 0)
        game.reset_game()
        self.assertEqual(game.formation_phase, 0)
        self.assertEqual(game.time_elapsed, 0)

    def test_custom_server_and_ppo_environment_select_same_hard_game(self):
        custom = BrowserGameServer(seed=1000, difficulty='hard')
        self.assertIsInstance(custom.game, HardSpaceInvaders)
        self.assertEqual(custom.get_state()['difficulty'], 'hard')
        self.assertNotIn('difficulty', custom.get_agent_state(1))

    def test_ppo_environment_selects_hard_game(self):
        try:
            from tuning_evaluation.ppo_helpers.environment import InvadersEnv
        except ImportError:
            self.skipTest('Install the optional PPO dependencies')
        env = InvadersEnv(seed_value=1000, difficulty='hard')
        env.reset()
        self.assertIsInstance(env.game, HardSpaceInvaders)

    def test_hard_rules_are_deterministic_for_same_seed_and_actions(self):
        first, second = HardSpaceInvaders(seed=1000), HardSpaceInvaders(seed=1000)
        for tick in range(800):
            if tick % 20 == 0:
                first.shoot_laser()
                second.shoot_laser()
            first.update(1 / 30)
            second.update(1 / 30)
            self.assertEqual(first.get_state(), second.get_state())
            if first.game_over:
                break


class HardRunnerCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_custom_server_matches_direct_hard_game(self):
        from agents.centroid_agent import choose_action

        server = BrowserGameServer(seed=1000, difficulty='hard')
        await server.on_player_connect(1)
        direct = HardSpaceInvaders(seed=1000)
        for _ in range(3000):
            action = choose_action(direct.get_state())
            if action:
                await server.process_action(1, action)
                if action['action'] == 'move':
                    direct.move_player(action['direction'])
                else:
                    direct.shoot_laser()
            await server.tick(1 / 30)
            direct.update(1 / 30)
            self.assertEqual(server.game.get_state(), direct.get_state())
            self.assertEqual(server.game.formation_phase, direct.formation_phase)
            if direct.game_over:
                break
        self.assertGreater(direct.wave, 5)


if __name__ == '__main__':
    unittest.main()
