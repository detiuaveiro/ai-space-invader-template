"""Load and validate the selected centroid settings for a game difficulty."""

import json
import math
from pathlib import Path

CONFIGURATION_DIR = Path(__file__).resolve().parents[1] / 'tuning_evaluation' / 'saved' / 'configurations'


def load_selected_configuration(agent, difficulty):
    """Return validated settings; never silently replace a missing selection."""
    if agent not in ('centroid', 'simple_centroid') or difficulty not in ('standard', 'hard'):
        raise ValueError('Unknown agent or difficulty')
    path = CONFIGURATION_DIR / f'{agent}_{difficulty}.json'
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'Cannot read selected configuration: {path}') from error
    if not isinstance(data, dict) or data.get('agent') != agent or data.get('difficulty') != difficulty:
        raise ValueError(f'Agent or difficulty does not match configuration: {path}')
    parameters = data.get('parameters')
    keys = {'shoot_distance', 'centroid_tolerance'}
    if agent == 'centroid':
        keys.add('weight_offset')
    if not isinstance(parameters, dict) or set(parameters) != keys:
        raise ValueError(f'Invalid parameters in configuration: {path}')
    for key, value in parameters.items():
        if key == 'weight_offset' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'Invalid {key} in configuration: {path}')
        if value < 0 or (key != 'centroid_tolerance' and value == 0):
            raise ValueError(f'Invalid {key} in configuration: {path}')
    return dict(parameters)
