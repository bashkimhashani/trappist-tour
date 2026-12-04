"""Hybrid checkpoints resume the same run at completed generation boundaries."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
if not hasattr(sys.modules["trappist_tour"], "udp"):
    sys.modules["trappist_tour"].udp = types.SimpleNamespace()

import hybrid_nsga2 as hybrid
import run_nsga2 as search

LOWER = [0.0] * 27 + [0.0] * 7
UPPER = [1.0] * 27 + [6.0] * 7
EXAMPLE = [0.5] * 27 + list(range(7))


class Problem:
    def example(self):
        return list(EXAMPLE)

    def fitness(self, vector):
        return [sum(vector[:27]) * 50, 1000 + sum(vector[:10]) * 20, 0, -1]


class HybridCheckpointTests(unittest.TestCase):
    def run_search(self, **kwargs):
        return hybrid.run(Problem(), LOWER, UPPER, 9, 52, 6, 1, 3,
                          local_search_mode="adaptive", restarts=True,
                          stagnation_limit=1, cache_enabled=True, cache_size=4,
                          step_size_mode="adaptive", **kwargs)

    def test_interrupted_and_resumed_runs_match_including_cache_and_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid.json"
            # Force repeated requests so the cache state and its counters matter.
            with patch.object(search, "crossover_and_mutate", return_value=list(EXAMPLE)):
                expected_archive, expected = self.run_search()
                original_save = hybrid._save_hybrid_checkpoint

                def save_then_interrupt(path, state):
                    original_save(path, state)
                    raise KeyboardInterrupt()

                with patch.object(hybrid, "_save_hybrid_checkpoint", side_effect=save_then_interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_search(checkpoint_path=path, checkpoint_every_generations=1)
                actual_archive, actual = self.run_search(resume_path=path)

            self.assertEqual([hybrid._checkpoint_individual(x) for x in expected_archive],
                             [hybrid._checkpoint_individual(x) for x in actual_archive])
            for key in ("evaluations", "requested_evaluations", "evaluator_calls", "cache_hits",
                        "evaluator_failures", "operator_history", "restarts", "step_size_state"):
                self.assertEqual(expected[key], actual[key], key)
            if "progress" in expected:
                self.assertEqual(expected["progress"], actual["progress"])
            self.assertGreater(actual["cache_hits"], 0)

    def test_incompatible_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid.json"
            self.run_search(checkpoint_path=path)
            with self.assertRaisesRegex(ValueError, "settings"):
                hybrid.run(Problem(), LOWER, UPPER, 10, 52, 6, 1, 3,
                           local_search_mode="adaptive", restarts=True,
                           stagnation_limit=1, cache_enabled=True, cache_size=4,
                           step_size_mode="adaptive", resume_path=path)

    def test_resume_with_route_aware_operators_and_diverse_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid.json"
            options = {"crossover_mode": "route_aware", "diversity_selection": "route_diverse"}
            expected_archive, expected = self.run_search(**options)
            original_save = hybrid._save_hybrid_checkpoint

            def save_then_interrupt(path, state):
                original_save(path, state)
                raise KeyboardInterrupt()

            with patch.object(hybrid, "_save_hybrid_checkpoint", side_effect=save_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_search(checkpoint_path=path, checkpoint_every_generations=1, **options)
            actual_archive, actual = self.run_search(resume_path=path, **options)
            self.assertEqual([hybrid._checkpoint_individual(x) for x in expected_archive],
                             [hybrid._checkpoint_individual(x) for x in actual_archive])
            for key in ("progress", "operator_history", "restarts", "step_size_state", "evaluator_calls"):
                self.assertEqual(expected[key], actual[key], key)


if __name__ == "__main__":
    unittest.main()
