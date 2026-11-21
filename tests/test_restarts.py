"""Tests for restart budget, candidate validity, and preserved elites."""
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
sys.modules["trappist_tour"].udp = types.SimpleNamespace()
import hybrid_nsga2 as hybrid


class FlatProblem:
    def __init__(self, feasible):
        self.feasible = feasible
        self.vectors = []

    def example(self):
        return [0.5] * 27 + list(range(7))

    def fitness(self, vector):
        self.vectors.append(vector)
        return [100, 1000, 0, -1 if self.feasible else 1]


class RestartTests(unittest.TestCase):
    def test_restart_budget_and_valid_candidates(self):
        lower, upper = [0] * 34, [1] * 27 + [6] * 7
        for feasible in (True, False):
            problem = FlatProblem(feasible)
            archive, stats = hybrid.run(problem, lower, upper, 3, 30, 4, 2, 0,
                                        restarts=True, stagnation_limit=1,
                                        replacement_fraction=1, elite_count=2)
            self.assertEqual(stats["evaluations"], 30)
            self.assertTrue(stats["restarts"])
            self.assertTrue(all(event["attempted"] <= 2 for event in stats["restarts"]))
            self.assertTrue(all(hybrid.valid_vector(v, lower, upper) for v in problem.vectors))
            self.assertEqual(bool(archive), feasible)
            if not feasible:
                self.assertIn("feasibility", stats["restarts"][0]["reason"])

    def test_disabled_does_not_sample_restart_candidates(self):
        lower, upper = [0] * 34, [1] * 27 + [6] * 7
        problem = FlatProblem(True)
        _, stats = hybrid.run(problem, lower, upper, 3, 20, 4, 2, 0)
        self.assertEqual(stats["evaluations"], 20)
        self.assertEqual(stats["restarts"], [])


if __name__ == "__main__":
    unittest.main()
