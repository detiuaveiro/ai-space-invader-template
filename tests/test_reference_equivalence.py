"""Integrity and deterministic action-replay checks against the frozen template."""

import hashlib
from pathlib import Path
import random
import unittest
from server.server import SpaceInvadersGameServer
from server.logic import Laser
from custom_interface.server import BrowserGameServer


class TestReferenceIntegrity(unittest.TestCase):
    def test_original_game_server_agents_and_configuration_are_unchanged(self):
        root = Path(__file__).resolve().parents[1]
        manifest = {
            'LICENSE': '2dc009470166ccd35339ee11b7737836ca817bc8ecb6593fbfbdc7c9c8b26cb2',
            'agents/__init__.py': '820665d202c769c10c30ac5c686ce93d03ede81ea7936f9e66f48449b8bc38eb',
            'agents/base_agent.py': '216fa350a540da5d0eb06f7c6a749dc3988ad07ee1a50da77543d2f22b367845',
            'agents/dummy_agent.py': 'd355837e2bf9008e2c49f9d21a81a29821d3b3beaee2565fa5526f9793a3739f',
            'agents/manual_agent.py': 'b47a52067dbc32e2232dd26f340a15b877c7c71a1090ce0a127add1afea2a480',
            'assets/logo.svg': '8f2590d3f4989e7246773291f71bf81f8bc1975160683eb78ac310f6bcc5c9d7',
            'server/__init__.py': '8691eb64891ac26382af3734cccbc3f9ea1a84b8a98417f993b57a6e5ebe556f',
            'server/logic.py': '1510b92ea9a694b768e0125f5524275a00aeb76cb74220d0290e16c888e98b54',
            'server/server.py': '7b2bec6e5007dc4fcdaf4be7592091871aec8968fa01314374468252ef072a01',
            'server/viewer/favicon.svg': '8f2590d3f4989e7246773291f71bf81f8bc1975160683eb78ac310f6bcc5c9d7',
            'server/viewer/index.html': '65812cb840a863d0c3bb1e2d9f3f4a1b53f5c6bb34b1fbcfffbe1dd9415bd32e',
            'server/viewer/script.js': '088109aca6e96211b1ec98fc6511f6365f78d00b0331fb61ef25de4b4712fab0',
            'server/viewer/styles.css': 'fb2c5c026d30a08f0cab0d1dd8b7ade3e4958a5806cd2cd9e6d68f9cd74d8910',
            'tests/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
            'tests/test_logic.py': '5fba4ebe88ad8a8d593c222e213de797339f819b5ef2c6ce79a4c41054290f4e',
            'tests/test_server.py': '31341446c2453ed77ca405cc7ccda21ae258c119bdf0bb84cb1d082f4cc7e506',
        }
        for name, expected in manifest.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)


class TestReferenceEquivalence(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_action_traces_have_identical_states_observations_and_rng(self):
        for seed in (0, 1, 42, 137083):
            with self.subTest(seed=seed):
                reference = SpaceInvadersGameServer(seed=seed)
                browser = BrowserGameServer(seed=seed)
                await reference.on_player_connect(1)
                await browser.on_player_connect(1)
                await browser.on_handshake(1, {'name': 'Browser keyboard'})
                actions = random.Random(seed)
                choices = [
                    None,
                    {'action': 'move', 'direction': 'WEST'},
                    {'action': 'move', 'direction': 'EAST'},
                    {'action': 'shoot'},
                ]
                for frame in range(1200):
                    action = choices[actions.randrange(len(choices))]
                    if action:
                        await reference.process_action(1, action)
                        await browser.process_action(1, action)
                    await reference.tick(1 / 30)
                    await browser.tick(1 / 30)
                    # Polling the viewer must not consume RNG or mutate physics.
                    browser.get_state()
                    self.assertEqual(browser.game.get_state(), reference.game.get_state(), (seed, frame))
                    self.assertEqual(browser.game.rng.bit_generator.state, reference.game.rng.bit_generator.state)
                    if reference.game.game_over:
                        # Browser-only owner release happens after the run ends.
                        break
                    self.assertEqual(browser.get_agent_state(1), reference.get_agent_state(1), (seed, frame))
                await browser.shutdown()


class TestRulesAndControls(unittest.IsolatedAsyncioTestCase):
    async def pair(self, fps=30):
        reference = SpaceInvadersGameServer(seed=42, fps=fps)
        custom = BrowserGameServer(seed=42, fps=fps)
        await reference.on_player_connect(1)
        await custom.on_player_connect(1)
        return reference, custom

    def assert_full_state_equal(self, reference, custom):
        def snapshot(game):
            return {
                **{k: v for k, v in vars(game).items() if k not in {'aliens', 'lasers', 'rng'}},
                'aliens': [vars(a).copy() for a in game.aliens],
                'lasers': [vars(laser).copy() for laser in game.lasers],
                'rng': game.rng.bit_generator.state,
            }

        before = snapshot(custom.game)
        custom.get_state()
        self.assertEqual(snapshot(custom.game), before, 'Viewer polling changed the game')
        self.assertEqual(snapshot(reference.game), snapshot(custom.game))
        if not reference.game.game_over:
            self.assertEqual(reference.get_agent_state(1), custom.get_agent_state(1))

    async def test_action_bounds_invalid_commands_and_shoot_cooldown(self):
        reference, custom = await self.pair()
        for direction, expected in [('WEST', 0), ('EAST', 10)]:
            for _ in range(25):
                for server in (reference, custom):
                    await server.process_action(1, {'action': 'move', 'direction': direction})
                self.assert_full_state_equal(reference, custom)
            self.assertEqual(custom.game.player_x, expected)
        for action in (
            {'action': 'move', 'direction': 'NORTH'},
            {'action': 'move', 'direction': 1},
            {'action': 'unknown'},
            {},
        ):
            for server in (reference, custom):
                await server.process_action(1, action)
            self.assert_full_state_equal(reference, custom)
        for _ in range(4):
            for server in (reference, custom):
                await server.process_action(1, {'action': 'shoot'})
            self.assert_full_state_equal(reference, custom)
        self.assertEqual(len(custom.game.lasers), 1)
        for server in (reference, custom):
            await server.tick(0.6)
            await server.process_action(1, {'action': 'shoot'})
        self.assert_full_state_equal(reference, custom)
        self.assertEqual(len(custom.game.lasers), 2)
        # An action from another player cannot affect the run.
        for server in (reference, custom):
            await server.process_action(999, {'action': 'move', 'direction': 'WEST'})
        self.assert_full_state_equal(reference, custom)
        await custom.shutdown()

    async def test_tick_timing_matches_at_15_30_and_60_fps(self):
        for fps in (15, 30, 60):
            with self.subTest(fps=fps):
                reference, custom = await self.pair(fps)
                for frame in range(180):
                    action = (
                        {'action': 'shoot'}
                        if frame % 3 == 0
                        else {'action': 'move', 'direction': 'WEST' if frame % 2 else 'EAST'}
                    )
                    for server in (reference, custom):
                        await server.process_action(1, action)
                        await server.tick(1 / fps)
                    self.assert_full_state_equal(reference, custom)
                    if reference.game.game_over:
                        break
                await custom.shutdown()

    async def test_wave_rewards_checkpoints_and_difficulty_match(self):
        reference, custom = await self.pair()
        for target_wave in range(2, 7):
            for server in (reference, custom):
                for alien in server.game.aliens:
                    alien.active = False
                await server.tick(1 / 30)
            self.assert_full_state_equal(reference, custom)
            self.assertEqual(custom.game.wave, target_wave)
            self.assertEqual(custom.game.score, 100 * (target_wave - 1))
            self.assertEqual(custom.game.checkpoint_score, custom.game.score)
            self.assertEqual(custom.game.dive_speed(), reference.game.dive_speed())
            self.assertEqual(custom.game.dive_cooldown_now(), reference.game.dive_cooldown_now())
            self.assertEqual(custom.game.max_divers(), reference.game.max_divers())
        await custom.shutdown()

    async def test_laser_collision_awards_same_score_and_removes_same_entities(self):
        reference, custom = await self.pair()
        for server in (reference, custom):
            server.game.lasers = [Laser(5, 7.5)]
            for i, alien in enumerate(server.game.aliens):
                alien.active = i in (0, 2)
                alien.amp_x = alien.amp_y = 0
            server.game.aliens[2].base_x = 5
            server.game.aliens[2].base_y = 8.3
            await server.tick(0.1)
        self.assert_full_state_equal(reference, custom)
        self.assertEqual(custom.game.score, 10)
        self.assertFalse(custom.game.aliens[2].active)
        await custom.shutdown()

    async def test_player_collision_and_bottom_miss_apply_same_penalties(self):
        for collision in (True, False):
            with self.subTest(player_collision=collision):
                reference, custom = await self.pair()
                for server in (reference, custom):
                    server.game.score = 50
                    server.game.checkpoint_score = 20
                    alien = server.game.aliens[0]
                    alien.start_dive(server.game.player_x, speed=5)
                    alien.x = 5 if collision else 2
                    alien.y = 0.5 if collision else 0.05
                    if not collision:
                        alien.update(0.05, 0)
                    await server.tick(0.1 if collision else 0.01)
                self.assert_full_state_equal(reference, custom)
                self.assertEqual(custom.game.score, 20 if collision else 40)
                self.assertEqual(custom.game.lives, 2 if collision else 3)
                await custom.shutdown()


class TestSameAgentResults(unittest.IsolatedAsyncioTestCase):
    """Compare complete runs with identical decisions and fixed simulation timing.

    This exercises the actual agent classes and both server classes. It does not
    prove that independently scheduled real-time WebSocket runs are identical.
    """

    async def test_complete_games_for_each_agent_on_both_servers(self):
        import asyncio
        import logging
        from agents.centroid_agent import CentroidAgent
        from agents.simple_centroid_agent import SimpleCentroidAgent
        from agents.dummy_agent import DummyAgent
        from agents.selected_config import load_selected_configuration

        # A long deterministic simulation does not await wall-clock I/O.
        asyncio.get_running_loop().set_debug(False)
        previous_disable = logging.root.manager.disable
        logging.disable(logging.INFO)
        try:
            for name in ('weighted', 'simple', 'random'):
                for seed in range(1000, 1005):  # Development seeds; never the reserved final set.
                    with self.subTest(agent=name, seed=seed):
                        reference = SpaceInvadersGameServer(seed=seed, fps=30)
                        custom = BrowserGameServer(seed=seed, fps=30)
                        await reference.on_player_connect(1)
                        await custom.on_player_connect(1)
                        factory = (
                            (lambda: CentroidAgent(**load_selected_configuration('centroid', 'standard')))
                            if name == 'weighted'
                            else (
                                (
                                    lambda: SimpleCentroidAgent(
                                        **load_selected_configuration('simple_centroid', 'standard')
                                    )
                                )
                                if name == 'simple'
                                else (lambda: DummyAgent(seed=seed))
                            )
                        )
                        agents = (factory(), factory())
                        action_counts = [0, 0]
                        try:
                            for frame in range(1, 200001):
                                observations = (reference.get_agent_state(1), custom.get_agent_state(1))
                                self.assertEqual(observations[0], observations[1], (name, seed, frame))
                                decisions = []
                                for agent, observation in zip(agents, observations):
                                    agent.current_state = observation
                                    decisions.append(await agent.deliberate())
                                self.assertEqual(decisions[0], decisions[1], (name, seed, frame))
                                for i, (server, action) in enumerate(zip((reference, custom), decisions)):
                                    if action is not None:
                                        self.assertIn(action, server.game.get_state()['valid_actions'])
                                        await server.process_action(1, action)
                                        action_counts[i] += 1
                                    await server.tick(1 / 30)
                                ref_state, custom_state = reference.game.get_state(), custom.game.get_state()
                                self.assertEqual(ref_state, custom_state, (name, seed, frame))
                                if frame % 1000 == 0:
                                    self.assertEqual(
                                        reference.game.rng.bit_generator.state, custom.game.rng.bit_generator.state
                                    )
                                    before = custom.game.rng.bit_generator.state
                                    custom.get_state()
                                    self.assertEqual(custom.game.rng.bit_generator.state, before)
                                if ref_state['game_over'] or ref_state['wave'] >= 201:
                                    break
                            else:
                                self.fail(f'{name} seed {seed} hit the 200,000-tick safety limit')
                            # Full game state includes score, lives, wave, lasers and aliens.
                            self.assertEqual(action_counts[0], action_counts[1])
                            self.assertEqual(
                                reference.game.rng.bit_generator.state, custom.game.rng.bit_generator.state
                            )
                        finally:
                            await custom.shutdown()
        finally:
            logging.disable(previous_disable)


class TestComparisonReporting(unittest.TestCase):
    def test_comparison_flags_each_result_difference(self):
        from compare_servers import compare_results

        original = {'score': 200, 'waves_cleared': 1, 'lives_lost': 0, 'ending': 'wave_cap'}
        self.assertEqual(compare_results(original, dict(original)), {})
        changed = {'score': 190, 'waves_cleared': 0, 'lives_lost': 3, 'ending': 'game_over'}
        difference = compare_results(original, changed)
        self.assertEqual(set(difference), set(original))
        self.assertEqual(difference['score'], {'professor': 200, 'custom': 190})
