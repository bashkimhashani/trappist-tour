"""Checkpoint continuation tests with a deterministic lightweight evaluator."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
sys.modules["trappist_tour"].udp = types.SimpleNamespace()
import run_experiments as experiment


class Problem:
    def example(self):
        return [0.5] * 27 + list(range(7))

    def fitness(self, vector):
        return [sum(vector[:27]) * 10, 1000 + sum(x * x for x in vector[:27]), 0, -1]


class CheckpointTests(unittest.TestCase):
    def test_experimental_operators_resume_with_matching_settings(self):
        lower, upper = [0] * 34, [1] * 27 + [6] * 7
        options = {"crossover_mode": "route_aware", "diversity_selection": "route_diverse",
                   "initialization_mode": "example_neighborhood", "prioritize_scoring": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            full, full_stats = experiment.run_once(Problem(), lower, upper, 7, 6, 4, **options)
            experiment.run_once(Problem(), lower, upper, 7, 6, 2, path, every_generations=1, **options)
            resumed, resumed_stats = experiment.run_once(Problem(), lower, upper, 7, 6, 4, resume=path, **options)
            self.assertEqual([experiment.individual_state(x) for x in full],
                             [experiment.individual_state(x) for x in resumed])
            self.assertEqual(full_stats, resumed_stats)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                experiment.run_once(Problem(), lower, upper, 7, 6, 4, resume=path)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                experiment.run_once(Problem(), lower, upper, 7, 6, 4, resume=path,
                                    **{**options, "initialization_mode": "random"})
            with self.assertRaisesRegex(ValueError, "settings differ"):
                experiment.run_once(Problem(), lower, upper, 7, 6, 4, resume=path,
                                    **{**options, "prioritize_scoring": False})

    def test_resumed_run_matches_uninterrupted(self):
        lower, upper = [0] * 34, [1] * 27 + [6] * 7
        problem = Problem()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            full, full_stats = experiment.run_once(problem, lower, upper, 7, 6, 4)
            experiment.run_once(problem, lower, upper, 7, 6, 2, path, every_generations=1)
            resumed, resumed_stats = experiment.run_once(problem, lower, upper, 7, 6, 4, resume=path)
            self.assertEqual([experiment.individual_state(x) for x in full],
                             [experiment.individual_state(x) for x in resumed])
            self.assertEqual(full_stats, resumed_stats)
            with self.assertRaisesRegex(ValueError, "settings differ"):
                experiment.run_once(problem, lower, upper, 8, 6, 4, resume=path)
            state = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(state["generation"], 2)
            self.assertTrue(state["archive"])

    def test_atomic_replace_failure_preserves_checkpoint(self):
        lower, upper = [0] * 34, [1] * 27 + [6] * 7
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text("previous", encoding="utf-8")
            with patch.object(experiment.os, "replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    experiment.run_once(Problem(), lower, upper, 1, 4, 1, path, every_evaluations=1)
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
