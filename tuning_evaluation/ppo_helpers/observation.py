"""Encode the public server observation for the trained PPO model."""

import math

import numpy as np

ACTIONS = (None, {'action': 'move', 'direction': 'WEST'}, {'action': 'move', 'direction': 'EAST'}, {'action': 'shoot'})
DECISION_INTERVAL = 3


def encode(state):
    """Convert a server state into the fixed 22-value vector used for training."""
    aliens = [a for a in state['aliens'] if a.get('active', True)]
    divers = sorted((a for a in aliens if a['is_diving']), key=lambda a: a['y'])
    x = state['player_x']
    # Lower aliens carry more weight. Keep the formula consistent with the trained model.
    weights = [1 / (max(0.1, a['y']) + 1) for a in aliens]
    weighted = sum(a['x'] * w for a, w in zip(aliens, weights)) / sum(weights) if aliens else x
    centroid = sum(a['x'] for a in aliens) / len(aliens) if aliens else x
    values = [
        x / 10,
        state['lives'] / 3,
        float(ACTIONS[3] in state['valid_actions']),
        min(state['wave'] / 20, 1),
        len(aliens) / 15,
        (centroid - x) / 10,
        (weighted - x) / 10,
        len(divers) / 3,
    ]
    # Each slot includes a presence flag so a missing diver is distinguishable.
    for i in range(2):
        if i < len(divers):
            d = divers[i]
            values.extend((1, (d['x'] - x) / 10, d['y'] / 10, math.hypot(d['x'] - x, d['y']) / 15))
        else:
            values.extend((0, 0, 0, 0))
    # The lowest laser occupies the first slot; missing slots are padded with zeros.
    lasers = sorted(state['lasers'], key=lambda laser: laser['y'])
    for i in range(2):
        if i < len(lasers):
            laser = lasers[i]
            values.extend(((laser['x'] - x) / 10, laser['y'] / 10, 1))
        else:
            values.extend((0, 0, 0))
    return np.clip(np.asarray(values, dtype=np.float32), -3, 3)
