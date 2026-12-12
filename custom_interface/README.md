# Custom interface

The custom interface adds browser controls and a redesigned viewer around the
shared agents. Standard mode uses the professor's original game logic; hard
mode uses the separate progression in `hard_game/`.

From the repository root, with the virtual environment active:

```bash
python -m custom_interface.server --host 127.0.0.1 --seed 42
```

Add `--difficulty hard` to run hard mode. Open <http://localhost:8765/> and
choose Manual or an automatic agent.

See the [root README](../README.md) for setup, controls, agent details and the
evaluation protocol.
