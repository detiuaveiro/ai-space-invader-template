"""Optional browser controls. Use professor_interface.server.server unchanged for formal evaluation."""

import argparse
import asyncio
import contextlib
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from aigf import interface
from agents.centroid_agent import weighted_centroid, DEFAULT_SHOOT_DISTANCE, DEFAULT_CENTROID_TOLERANCE
from agents.simple_centroid_agent import unweighted_centroid
from agents.selected_config import load_selected_configuration
from professor_interface.server.server import DEFAULT_FPS, DEFAULT_HOST, DEFAULT_PORT, SpaceInvadersGameServer
from hard_game import game_class

VIEWER_DIR = Path(__file__).resolve().parent / "viewer"

# Explicit modules only: never execute a command supplied by the browser.
AUTOMATIC_AGENTS = {
    "random": ("Random agent", "agents.dummy_agent"),
    "ppo": ("PPO agent", "agents.ppo_agent"),
    "centroid": ("Centroid agent", "agents.centroid_agent"),
    "simple_centroid": ("Simple centroid agent", "agents.simple_centroid_agent"),
}


class BrowserGameServer(SpaceInvadersGameServer):
    """Add browser controls while leaving game updates to the reference server."""

    def __init__(
        self,
        seed: int | None = None,
        fps: int = DEFAULT_FPS,
        agent_uri: str = "ws://127.0.0.1:8765/ws",
        difficulty: str = "standard",
    ) -> None:
        super().__init__(seed=seed, fps=fps)
        self.difficulty = difficulty
        if difficulty != "standard":
            self.game = game_class(difficulty)(seed=seed, fps=fps)
        self.static_dirs = [str(VIEWER_DIR)]
        self.agent_uri = agent_uri
        self.overlay_enabled = False
        self.start_wave = 1
        self.wave_cap: int | None = None
        self.cap_reached = False
        self.run_id = 0
        self.server_instance_id = uuid.uuid4().hex
        self.control_mode: str | None = None
        self.agent_name: str | None = None
        self.agent_parameters: dict[str, Any] | None = None
        self.control_error: str | None = None
        self.agent_process: asyncio.subprocess.Process | None = None
        self._process_task: asyncio.Task | None = None
        self._connected = asyncio.Event()
        self._starting = False
        self.paused = False
        self._idle_pending = False
        self._cleanup_tasks: set[asyncio.Task] = set()

    def _reset_start_wave(self) -> None:
        self.game.reset_game()
        self.game.wave = self.start_wave
        self.game._init_aliens()

    async def on_player_connect(self, player_id: int) -> None:
        if self.player_id is None:
            self._reset_start_wave()
            self.cap_reached = False
            self.run_id += 1
            self.control_mode = "automatic" if self._starting else "external"
            if not self._starting:
                self.agent_name = "External agent"
            self._starting = False
            self._connected.set()
        await super().on_player_connect(player_id)

    async def on_handshake(self, player_id: int, data: dict[str, Any]) -> None:
        if player_id == self.player_id and data.get("name") == "Browser keyboard":
            self.control_mode = "manual"
            self.agent_name = "Manual"

    async def on_player_disconnect(self, player_id: int) -> None:
        if self.player_id == player_id:
            if self.game.game_over:
                self.player_id = None
                self.state = interface.GameState.LOBBY
            else:
                await self.on_reset_sim()

    async def _reap(self, process: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()

    def _release_process(self) -> None:
        process = self.agent_process
        self.agent_process = None
        self._starting = False
        if process is not None:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
            task = asyncio.create_task(self._reap(process))
            self._cleanup_tasks.add(task)
            task.add_done_callback(self._cleanup_tasks.discard)

    async def _watch_process(self, process: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=5)
            await process.wait()
            message = "Automatic agent exited. Choose a play mode to try again."
        except asyncio.TimeoutError:
            message = "Automatic agent did not connect. Check its environment and try again."
        if self.agent_process is process:
            self._release_process()
            self.player_id = None
            self.paused = False
            self.control_error = message
            # Let the framework broadcast the failure on its next normal tick.
            self._idle_pending = True
            self.state = interface.GameState.RUNNING

    async def on_reset_sim(self) -> None:
        self._release_process()
        self.player_id = None
        self.control_mode = None
        self.agent_name = None
        self.agent_parameters = None
        self.control_error = None
        self.cap_reached = False
        self.paused = False
        self._idle_pending = False
        await super().on_reset_sim()
        self._reset_start_wave()

    async def process_action(self, player_id: int, action: dict[str, Any]) -> None:
        """Handle viewer controls or pass player actions to the reference server."""
        if player_id == 0:
            command = action.get("action")
            if command == "set_overlay" and isinstance(action.get("enabled"), bool):
                self.overlay_enabled = action["enabled"]
                return
            if command == "set_wave_cap" and self.player_id is None and not self._starting:
                cap = action.get("cap")
                if cap is None or (type(cap) is int and 1 <= cap <= 9999):
                    self.wave_cap = cap
                return
            if command == "set_start_wave" and self.player_id is None and not self._starting:
                wave = action.get("wave")
                if type(wave) is int and 1 <= wave <= 99:
                    self.start_wave = wave
                    self._reset_start_wave()
                return
            if command == "play_automatic" and self.player_id is None and not self._starting:
                selected = action.get("agent")
                if selected not in AUTOMATIC_AGENTS:
                    return
                await self.on_reset_sim()
                label, module = AUTOMATIC_AGENTS[selected]
                if selected in ("centroid", "simple_centroid"):
                    try:
                        self.agent_parameters = load_selected_configuration(selected, self.difficulty)
                    except ValueError as error:
                        self.control_error = str(error)
                        return
                self.agent_name = label
                self.control_mode = "automatic"
                self._starting = True
                self._connected.clear()
                arguments = [sys.executable, "-m", module, "--uri", self.agent_uri]
                if selected == "ppo":
                    arguments += ["--difficulty", self.difficulty]
                if self.agent_parameters is not None:
                    settings = self.agent_parameters
                    arguments += [
                        "--difficulty",
                        self.difficulty,
                        "--shoot-distance",
                        str(settings["shoot_distance"]),
                        "--centroid-tolerance",
                        str(settings["centroid_tolerance"]),
                    ]
                    if selected == "centroid":
                        if settings["weight_offset"] is None:
                            arguments.append("--equal-weight")
                        else:
                            arguments += ["--weight-offset", str(settings["weight_offset"])]
                if self.game.seed is not None:
                    arguments += ["--seed", str(self.game.seed)]
                try:
                    self.agent_process = await asyncio.create_subprocess_exec(
                        *arguments,
                        cwd=str(Path(__file__).resolve().parents[1]),
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                except OSError:
                    self._starting = False
                    self.control_error = "Could not launch the selected agent."
                else:
                    self._process_task = asyncio.create_task(self._watch_process(self.agent_process))
                # No physics advance until a real agent connects.
                self.state = interface.GameState.RUNNING
                return
            if (
                command in {"pause_play", "resume_play"}
                and self.player_id is not None
                and not self.game.game_over
                and self.control_mode in {"manual", "automatic"}
                and action.get("run_id") == self.run_id
            ):
                self.paused = command == "pause_play"
                self.state = interface.GameState.LOBBY if self.paused else interface.GameState.RUNNING
                return
        await super().process_action(player_id, action)

    async def tick(self, dt: float) -> None:
        if self._idle_pending or (self.control_error and self.player_id is None):
            self._idle_pending = False
            self.state = interface.GameState.LOBBY
            return
        # All active-game physics and action processing use the reference server.
        await super().tick(dt)
        # A cap is a number of waves cleared during this run, independent of start wave.
        if (
            not self.game.game_over
            and self.player_id is not None
            and self.wave_cap is not None
            and self.game.wave - self.start_wave >= self.wave_cap
        ):
            self.cap_reached = True
            self.paused = False
            self.state = interface.GameState.LOBBY
            self._release_process()
            self.player_id = None
        if self.game.game_over:
            self.paused = False
            self._release_process()
            self.player_id = None

    def get_agent_state(self, player_id: int) -> dict[str, Any]:
        # Return the original observation schema, without viewer-only metadata.
        return super().get_state()

    def get_state(self) -> dict[str, Any]:
        state = super().get_state()
        overlay = None
        if (
            self.overlay_enabled
            and self.control_mode == "automatic"
            and self.agent_name in ("Centroid agent", "Simple centroid agent")
            and self.player_id is not None
        ):
            weighted = self.agent_name == "Centroid agent"
            settings = self.agent_parameters or {
                "shoot_distance": DEFAULT_SHOOT_DISTANCE,
                "centroid_tolerance": DEFAULT_CENTROID_TOLERANCE if weighted else 0.5,
                "weight_offset": 1.0,
            }
            overlay = {
                "centroid_x": (
                    weighted_centroid(state["aliens"], state["player_y"], settings["weight_offset"])
                    if weighted
                    else unweighted_centroid(state["aliens"])
                ),
                "kind": "weighted" if weighted else "simple",
                "centroid_tolerance": settings["centroid_tolerance"],
                "shoot_distance": settings["shoot_distance"],
                "holding": any(alien.get("is_diving") for alien in state["aliens"]),
            }
        return {
            **state,
            "ui_controls": True,
            "difficulty": self.difficulty,
            "run_id": self.run_id,
            "server_instance_id": self.server_instance_id,
            "paused": self.paused,
            "start_wave": self.start_wave,
            "wave_cap": self.wave_cap,
            "cap_reached": self.cap_reached,
            "waves_cleared": self.game.wave - self.start_wave,
            "control_mode": self.control_mode,
            "agent_name": self.agent_name,
            "run_seed": self.game.seed,
            "automatic_pending": self._starting,
            "control_error": self.control_error,
            "overlay": overlay,
            "available_agents": [{"id": key, "name": name} for key, (name, _) in AUTOMATIC_AGENTS.items()],
        }

    async def shutdown(self) -> None:
        self._release_process()
        if self._process_task is not None:
            self._process_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._process_task
        if self._cleanup_tasks:
            await asyncio.gather(*self._cleanup_tasks)


def main() -> None:
    from aigf.main import serve_game_instance

    parser = argparse.ArgumentParser(description="Custom Space Invaders server")
    parser.add_argument("--host", "-H", default=DEFAULT_HOST)
    parser.add_argument("--port", "-p", type=int, default=DEFAULT_PORT)
    parser.add_argument("--seed", "-s", type=int, default=None)
    parser.add_argument("--fps", "-f", type=int, default=DEFAULT_FPS)
    parser.add_argument("--difficulty", choices=("standard", "hard"), default="standard")
    args = parser.parse_args()
    host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    if ":" in host:
        host = f"[{host}]"
    game = BrowserGameServer(
        seed=args.seed,
        fps=args.fps,
        agent_uri=f"ws://{host}:{args.port}/ws",
        difficulty=args.difficulty,
    )

    async def serve() -> None:
        try:
            await serve_game_instance(game, args.host, args.port)
        finally:
            await game.shutdown()

    # Keep macOS from entering idle system sleep while this server is running.
    # The display may still sleep or lock. The assertion ends with this process.
    keep_awake = None
    if sys.platform == "darwin":
        try:
            keep_awake = subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logging.info("Preventing idle system sleep while the custom server runs.")
        except OSError as exc:
            logging.warning("Could not prevent idle sleep: %s", exc)
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logging.info("Browser play server stopped.")
    finally:
        if keep_awake is not None:
            keep_awake.terminate()
            keep_awake.wait()


if __name__ == "__main__":
    main()
