"""Selected settings are validated and used by both agent launch paths."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents import selected_config
from agents.centroid_agent import parse_args as weighted_args, weighted_centroid
from agents.simple_centroid_agent import parse_args as simple_args
from custom_interface.server import BrowserGameServer
from test_play_modes import FakeProcess


class SelectedConfigurationTests(unittest.TestCase):
    def test_agent_cli_selects_difficulty_and_allows_overrides(self):
        weighted = weighted_args(['--difficulty', 'hard'])
        self.assertEqual((weighted.shoot_distance, weighted.centroid_tolerance, weighted.weight_offset), (2.2, 0.2, 4))
        simple = simple_args(['--difficulty', 'standard'])
        self.assertEqual((simple.shoot_distance, simple.centroid_tolerance), (1.9, 0.8))
        override = weighted_args(['--difficulty', 'hard', '--shoot-distance', '1.7', '--equal-weight'])
        self.assertEqual(override.shoot_distance, 1.7)
        self.assertTrue(override.equal_weight)

    def test_missing_and_invalid_configs_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(selected_config, 'CONFIGURATION_DIR', Path(directory)):
                with self.assertRaisesRegex(ValueError, 'Cannot read selected configuration'):
                    selected_config.load_selected_configuration('centroid', 'hard')
                path = Path(directory) / 'centroid_hard.json'
                path.write_text(
                    json.dumps(
                        {
                            'agent': 'centroid',
                            'difficulty': 'hard',
                            'parameters': {'shoot_distance': -1, 'centroid_tolerance': 0.2, 'weight_offset': 4},
                        }
                    )
                )
                with self.assertRaisesRegex(ValueError, 'shoot_distance'):
                    selected_config.load_selected_configuration('centroid', 'hard')


class SelectedWebConfigurationTests(unittest.IsolatedAsyncioTestCase):
    async def test_hard_weighted_agent_gets_settings_and_overlay_matches(self):
        server = BrowserGameServer(seed=1000, difficulty='hard')
        process = FakeProcess()
        with patch('custom_interface.server.asyncio.create_subprocess_exec', return_value=process) as spawn:
            await server.process_action(0, {'action': 'play_automatic', 'agent': 'centroid'})
            args = spawn.call_args.args
            self.assertIn('--difficulty', args)
            self.assertEqual(args[args.index('--difficulty') + 1], 'hard')
            self.assertEqual(args[args.index('--shoot-distance') + 1], '2.2')
            self.assertEqual(args[args.index('--centroid-tolerance') + 1], '0.2')
            self.assertEqual(args[args.index('--weight-offset') + 1], '4.0')
            await server.on_player_connect(1)
            server.overlay_enabled = True
            state = server.game.get_state()
            overlay = server.get_state()['overlay']
            self.assertEqual(overlay['shoot_distance'], 2.2)
            self.assertEqual(overlay['centroid_tolerance'], 0.2)
            self.assertEqual(overlay['centroid_x'], weighted_centroid(state['aliens'], state['player_y'], 4))
            await server.shutdown()

    async def test_simple_agent_uses_selected_tolerance_in_each_mode(self):
        for difficulty in ('standard', 'hard'):
            with self.subTest(difficulty=difficulty):
                server = BrowserGameServer(seed=1000, difficulty=difficulty)
                process = FakeProcess()
                with patch('custom_interface.server.asyncio.create_subprocess_exec', return_value=process) as spawn:
                    await server.process_action(0, {'action': 'play_automatic', 'agent': 'simple_centroid'})
                    args = spawn.call_args.args
                    self.assertEqual(args[args.index('--difficulty') + 1], difficulty)
                    self.assertEqual(args[args.index('--centroid-tolerance') + 1], '0.8')
                    await server.on_player_connect(1)
                    server.overlay_enabled = True
                    self.assertEqual(server.get_state()['overlay']['centroid_tolerance'], 0.8)
                    await server.shutdown()

    async def test_equal_weight_configuration_is_forwarded(self):
        server = BrowserGameServer(seed=1000)
        settings = {'shoot_distance': 1.9, 'centroid_tolerance': 0.4, 'weight_offset': None}
        with patch('custom_interface.server.load_selected_configuration', return_value=settings):
            with patch('custom_interface.server.asyncio.create_subprocess_exec', return_value=FakeProcess()) as spawn:
                await server.process_action(0, {'action': 'play_automatic', 'agent': 'centroid'})
                self.assertIn('--equal-weight', spawn.call_args.args)
                await server.on_player_connect(1)
                server.overlay_enabled = True
                state = server.game.get_state()
                self.assertEqual(
                    server.get_state()['overlay']['centroid_x'],
                    weighted_centroid(state['aliens'], state['player_y'], None),
                )
                await server.shutdown()

    async def test_missing_config_is_reported_without_starting_agent(self):
        server = BrowserGameServer(seed=1000, difficulty='hard')
        with patch(
            'custom_interface.server.load_selected_configuration', side_effect=ValueError('Missing configuration')
        ):
            with patch('custom_interface.server.asyncio.create_subprocess_exec') as spawn:
                await server.process_action(0, {'action': 'play_automatic', 'agent': 'centroid'})
                spawn.assert_not_called()
                self.assertEqual(server.control_error, 'Missing configuration')
                self.assertFalse(server._starting)
        await server.shutdown()
