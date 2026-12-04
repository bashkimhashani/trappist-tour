"""Tests for budget-aligned progress and paired comparison summaries."""
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
if not hasattr(sys.modules["trappist_tour"], "udp"):
    sys.modules["trappist_tour"].udp = types.SimpleNamespace()

import compare_algorithms as compare
from fitness_cache import FitnessCache


class Problem:
    def fitness(self, vector):
        if vector[0] == 0.1:
            return [1000, 1000, 0, -1]
        if vector[0] == 0.2:
            return [3000, 1000, 0, -1]
        if vector[0] == 0.3:
            return [900, 1500, 0, -1]
        raise ValueError("failure")


class ComparisonDiagnosticsTests(unittest.TestCase):
    def test_feasibility_front_progress_and_cache_calls(self):
        lower, upper = [0.0] * 27 + [0.0] * 7, [1.0] * 27 + [6.0] * 7
        base = [0.0] * 27 + list(range(7))
        problem = FitnessCache(Problem(), enabled=True)
        stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0}
        for value in (0.1, 0.2, 0.1, 0.3, 0.4):
            vector = list(base)
            vector[0] = value
            compare.evaluate(problem, vector, lower, upper, stats)
        progress = stats["progress"]
        self.assertEqual([row["evaluator_calls"] for row in progress], [1, 2, 2, 3, 4])
        self.assertEqual(progress[-1]["constraint_feasible_evaluations"], 4)
        self.assertEqual(progress[-1]["scoring_eligible_evaluations"], 3)
        self.assertEqual(progress[-1]["front_size"], 2)
        self.assertEqual(progress[-1]["distinct_routes"], 1)
        self.assertEqual(progress[-1]["hypervolume"], 1500 * 3000 + 100 * 2500)
        self.assertEqual(stats["failures"], 1)

    def test_pairs_match_seeds_not_order(self):
        rows = [
            {"algorithm": "hybrid", "seed": 8, "hypervolume": 5, "constraint_feasible_evaluations": 4, "feasible_evaluations": 2},
            {"algorithm": "nsga2", "seed": 7, "hypervolume": 100, "constraint_feasible_evaluations": 1, "feasible_evaluations": 1},
            {"algorithm": "nsga2", "seed": 8, "hypervolume": 2, "constraint_feasible_evaluations": 3, "feasible_evaluations": 3},
        ]
        self.assertEqual(compare.paired_differences(rows), [{"seed": 8, "hypervolume_difference": 3, "constraint_feasible_difference": 1, "scoring_eligible_difference": -1}])


if __name__ == "__main__":
    unittest.main()
