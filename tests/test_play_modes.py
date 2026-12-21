"""Browser-only lifecycle; agent launch is mocked so tests never leave child processes."""

import asyncio
import unittest
from unittest.mock import AsyncMock, patch
from aigf import interface
from custom_interface.server import BrowserGameServer


class FakeProcess:
    def __init__(self):
        self.returncode = None
        self.exited = asyncio.Event()

    def terminate(self):
        self.returncode = -15
        self.exited.set()

    def kill(self):
        self.terminate()

    async def wait(self):
        await self.exited.wait()
        return self.returncode


class TestPlayModes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = BrowserGameServer(seed=42)
        self.process = FakeProcess()
        self.spawn = AsyncMock(return_value=self.process)
        self.patch = patch('custom_interface.server.asyncio.create_subprocess_exec', self.spawn)
        self.patch.start()

    async def asyncTearDown(self):
        await self.server.shutdown()
        self.patch.stop()

    async def start_auto(self):
        await self.server.process_action(0, {"action": "play_automatic", "agent": "random"})
        await self.server.on_player_connect(1)

    def assert_board_reset(self):
        state = self.server.game.get_state()
        self.assertEqual((state['player_x'], state['score'], state['wave'], state['lives']), (5.0, 0, 1, 3))
        self.assertFalse(state['game_over'])
        self.assertEqual(state['lasers'], [])
        self.assertEqual(self.server.game.time_elapsed, 0)
        self.assertTrue(all(not alien.is_diving for alien in self.server.game.aliens))
        self.assertIsNone(self.server.player_id)
        self.assertEqual(self.server.state, interface.GameState.LOBBY)

    async def test_manual_pause_preserves_board_and_resume_continues(self):
        server = self.server
        await server.on_player_connect(1)
        await server.on_handshake(1, {"name": "Browser keyboard"})
        server.game.player_x = 0
        server.game.shoot_laser()
        await server.tick(1 / 30)
        before = server.game.get_state()
        elapsed = server.game.time_elapsed
        rng = server.game.rng.bit_generator.state
        await server.process_action(0, {"action": "pause_play", "run_id": 1})
        for _ in range(60):
            await server.tick(1 / 30)
            await server.process_action(1, {"action": "move", "direction": "EAST"})
        self.assertTrue(server.paused)
        self.assertEqual(server.game.get_state(), before)
        self.assertEqual(server.game.time_elapsed, elapsed)
        self.assertEqual(server.game.rng.bit_generator.state, rng)
        self.assertEqual(server.player_id, 1)
        await server.process_action(0, {"action": "resume_play", "run_id": 1})
        self.assertFalse(server.paused)
        await server.tick(1 / 30)
        self.assertGreater(server.game.time_elapsed, elapsed)
        await server.on_reset_sim()
        self.assert_board_reset()

    async def test_automatic_pause_preserves_process_and_reset_cleans_up(self):
        await self.start_auto()
        await self.server.process_action(0, {"action": "pause_play", "run_id": 1})
        self.assertTrue(self.server.paused)
        self.assertIs(self.server.agent_process, self.process)
        self.assertIsNone(self.process.returncode)
        await self.server.process_action(0, {"action": "resume_play", "run_id": 1})
        self.assertFalse(self.server.paused)
        self.assertEqual(self.server.run_id, 1)
        self.assertIs(self.server.agent_process, self.process)
        await self.server.on_reset_sim()
        self.assert_board_reset()
        self.assertEqual(self.process.returncode, -15)

    async def test_launcher_uses_normal_agent_entrypoint_and_seed(self):
        await self.start_auto()
        arguments = self.spawn.call_args.args
        self.assertEqual(arguments[1:4], ('-m', 'agents.dummy_agent', '--uri'))
        self.assertEqual(arguments[-2:], ('--seed', '42'))
        self.assertEqual(self.server.control_mode, 'automatic')
        # A browser launch cannot replace the policy with an in-process object.
        self.assertFalse(hasattr(self.server, 'automatic_agent'))

    async def test_game_over_keeps_score_but_releases_manual_owner(self):
        server = self.server
        await server.on_player_connect(1)
        await server.on_handshake(1, {"name": "Browser keyboard"})
        server.game.score = 123
        server.game.lives = 0
        server.game.game_over = True
        await server.tick(0)
        await server.on_player_disconnect(1)
        self.assertIsNone(server.player_id)
        self.assertEqual(server.game.score, 123)
        self.assertTrue(server.game.game_over)
        await server.on_player_connect(2)
        self.assertEqual(server.game.lives, 3)
        self.assertFalse(server.game.game_over)

    async def test_reset_releases_owner_and_managed_process(self):
        await self.start_auto()
        await self.server.on_reset_sim()
        self.assert_board_reset()
        self.assertIsNone(self.server.agent_process)

    async def test_unknown_or_busy_launch_is_ignored(self):
        await self.server.process_action(0, {"action": "play_automatic", "agent": "unknown"})
        self.spawn.assert_not_called()
        await self.server.on_player_connect(1)
        await self.server.process_action(0, {"action": "play_automatic", "agent": "random"})
        self.spawn.assert_not_called()
        self.assertEqual(self.server.player_id, 1)

    async def test_stale_pause_cannot_affect_new_run(self):
        await self.start_auto()
        await self.server.process_action(0, {"action": "pause_play", "run_id": 0})
        self.assertFalse(self.server.paused)
        self.assertEqual(self.server.player_id, 1)

    async def test_automatic_start_failure_returns_to_idle(self):
        self.spawn.side_effect = OSError('unavailable')
        await self.server.process_action(0, {"action": "play_automatic", "agent": "random"})
        await self.server.tick(1 / 30)
        self.assertEqual(self.server.state, interface.GameState.LOBBY)
        self.assertIsNotNone(self.server.control_error)

    async def test_agent_exit_while_paused_clears_pause_and_releases_owner(self):
        await self.start_auto()
        await self.server.process_action(0, {"action": "pause_play", "run_id": 1})
        self.process.terminate()
        await self.server._process_task
        await self.server.tick(1 / 30)
        self.assertFalse(self.server.paused)
        self.assertIsNone(self.server.player_id)
        self.assertIsNone(self.server.agent_process)
        self.assertEqual(self.server.state, interface.GameState.LOBBY)
        self.assertIsNotNone(self.server.control_error)

    async def test_start_wave_is_applied_and_preserved_on_reset(self):
        await self.server.process_action(0, {"action": "set_start_wave", "wave": 5})
        self.assertEqual(self.server.game.wave, 5)
        self.assertEqual(len(self.server.game.aliens), 15)
        self.assertEqual(self.server.game.score, 0)
        await self.server.on_player_connect(1)
        self.assertEqual(self.server.game.wave, 5)
        await self.server.process_action(0, {"action": "set_start_wave", "wave": 2})
        self.assertEqual(self.server.start_wave, 5)
        await self.server.on_reset_sim()
        self.assertEqual(self.server.game.wave, 5)
        self.assertEqual(self.server.game.score, 0)

    async def test_invalid_start_wave_does_not_change_selection(self):
        for wave in (0, 100, -1, True, 2.5, '4'):
            await self.server.process_action(0, {"action": "set_start_wave", "wave": wave})
            self.assertEqual(self.server.start_wave, 1)

    async def test_overlay_is_opt_in_and_does_not_change_agent_observation(self):
        from agents.centroid_agent import weighted_centroid, DEFAULT_SHOOT_DISTANCE, DEFAULT_CENTROID_TOLERANCE

        await self.server.process_action(0, {"action": "play_automatic", "agent": "centroid"})
        await self.server.on_player_connect(1)
        before = self.server.get_agent_state(1)
        self.assertIsNone(self.server.get_state()['overlay'])
        await self.server.process_action(0, {"action": "set_overlay", "enabled": True})
        displayed = self.server.get_state()['overlay']
        self.assertEqual(displayed['centroid_x'], weighted_centroid(before['aliens'], before['player_y']))
        self.assertEqual(displayed['shoot_distance'], DEFAULT_SHOOT_DISTANCE)
        self.assertEqual(displayed['centroid_tolerance'], DEFAULT_CENTROID_TOLERANCE)
        self.assertEqual(self.server.get_agent_state(1), before)
        await self.server.process_action(0, {"action": "set_overlay", "enabled": False})
        self.assertIsNone(self.server.get_state()['overlay'])

    async def test_optional_cap_counts_cleared_waves_from_selected_start_and_preserves_result(self):
        await self.server.process_action(0, {"action": "set_start_wave", "wave": 5})
        await self.server.process_action(0, {"action": "set_wave_cap", "cap": 2})
        await self.server.on_player_connect(1)
        for _ in range(2):
            for alien in self.server.game.aliens:
                alien.active = False
            await self.server.tick(1 / 30)
        result = self.server.get_state()
        self.assertEqual(result['wave'], 7)
        self.assertEqual(result['waves_cleared'], 2)
        self.assertTrue(result['cap_reached'])
        self.assertFalse(result['game_over'])
        self.assertEqual(result['lives'], 3)
        self.assertIsNone(self.server.player_id)
        await self.server.on_player_disconnect(1)
        self.assertEqual(self.server.game.wave, 7)
        await self.server.on_reset_sim()
        self.assertEqual(self.server.game.wave, 5)
        self.assertFalse(self.server.cap_reached)
        self.assertEqual(self.server.wave_cap, 2)

    async def test_cap_validation_and_unlimited_default(self):
        self.assertIsNone(self.server.wave_cap)
        for invalid in (0, -1, 10000, 1.5, True, '100'):
            await self.server.process_action(0, {"action": "set_wave_cap", "cap": invalid})
            self.assertIsNone(self.server.wave_cap)
        await self.server.process_action(0, {"action": "set_wave_cap", "cap": 100})
        await self.server.on_player_connect(1)
        await self.server.process_action(0, {"action": "set_wave_cap", "cap": None})
        self.assertEqual(self.server.wave_cap, 100)
        await self.server.on_reset_sim()
        await self.server.process_action(0, {"action": "set_wave_cap", "cap": None})
        self.assertIsNone(self.server.wave_cap)
