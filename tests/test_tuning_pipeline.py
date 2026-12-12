"""Checks for selected-configuration output and hard-mode ranking."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from tuning_evaluation.centroid_tuning import rank_key, prepare_search as weighted_search
from tuning_evaluation.simple_centroid_tuning import prepare_search as simple_search
from tuning_evaluation.common import save_selected_configuration


class TuningPipelineTests(unittest.TestCase):
    def test_weighted_rank_prefers_waves_when_no_configuration_reaches_cap(self):
        def result(waves, score):
            return {
                'summary': {
                    'capped': 0,
                    'cap_rate': 0,
                    'lives_lost': {'mean': 3},
                    'waves_cleared': {'mean': waves},
                    'score': {'mean': score},
                    'mean_capped_steps': None,
                },
                'configuration': {'shoot_distance': 1.2, 'centroid_tolerance': 0.3, 'weight_offset': 1},
            }

        self.assertLess(rank_key(result(8, 1000)), rank_key(result(3, 400)))

    def test_centroid_searches_have_only_initial_and_refinement_seed_sets(self):
        for prepare in (weighted_search, simple_search):
            plan = prepare(SimpleNamespace(smoke=False))
            self.assertEqual(list(plan['initial_seeds']), list(range(1000, 1030)))
            self.assertEqual(list(plan['refinement_seeds']), list(range(1100, 1130)))
            self.assertNotIn('check_seeds', plan)

    def test_selected_configuration_contains_only_agent_difficulty_and_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'centroid_hard.json'
            parameters = {'shoot_distance': 2, 'centroid_tolerance': 0.5, 'weight_offset': None}
            save_selected_configuration(path, agent='centroid', difficulty='hard', parameters=parameters)
            saved = json.loads(path.read_text())
            self.assertEqual(saved, {'agent': 'centroid', 'difficulty': 'hard', 'parameters': parameters})
            with self.assertRaises(FileExistsError):
                save_selected_configuration(path, agent='centroid', difficulty='hard', parameters=parameters)


if __name__ == '__main__':
    unittest.main()
