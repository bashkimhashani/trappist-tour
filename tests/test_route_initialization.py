"""Route-diverse initialization and comparison-run integration tests."""
import random
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
sys.modules["trappist_tour"].udp = types.SimpleNamespace()

import compare_algorithms as compare
import hybrid_nsga2 as hybrid
import run_nsga2 as search


LOWER = [0.0] * 27 + [0.0] * 7
UPPER = [1.0] * 27 + [6.0] * 7
EXAMPLE = [0.5] * 27 + list(range(7))


class FlatProblem:
    def __init__(self):
        self.vectors = []

    def example(self):
        return list(EXAMPLE)

    def fitness(self, vector):
        self.vectors.append(list(vector))
        return [100.0, 1000.0, 0.0, -1.0]


class RouteInitializationTests(unittest.TestCase):
    def test_unique_valid_routes_and_reproducibility(self):
        first = search.initial_candidates(EXAMPLE, LOWER, UPPER, 100, random.Random(12), "route_diverse")
        second = search.initial_candidates(EXAMPLE, LOWER, UPPER, 100, random.Random(12), "route_diverse")
        self.assertEqual(first, second)
        self.assertEqual(first[0], EXAMPLE)
        self.assertEqual(len({tuple(vector[27:]) for vector in first}), 100)
        self.assertTrue(all(compare.valid_vector(vector, LOWER, UPPER) for vector in first))

    def test_routes_repeat_after_all_5040_orders_are_used(self):
        vectors = search.initial_candidates(EXAMPLE, LOWER, UPPER, 5042, random.Random(2), "route_diverse")
        self.assertEqual(len(vectors), 5042)
        self.assertEqual(len({tuple(vector[27:]) for vector in vectors}), 5040)
        self.assertTrue(all(compare.valid_vector(vector, LOWER, UPPER) for vector in vectors))

    def test_existing_random_mode_keeps_seeded_sequence(self):
        rng = random.Random(3)
        expected = [EXAMPLE] + [search.random_candidate(LOWER, UPPER, rng) for _ in range(4)]
        actual = search.initial_candidates(EXAMPLE, LOWER, UPPER, 5, random.Random(3), "random")
        self.assertEqual(actual, expected)

    def test_both_optimizers_record_initial_routes_under_budget(self):
        for run in (
            lambda problem: compare.nsga2_run(problem, LOWER, UPPER, 4, 10, 6, "route_diverse"),
            lambda problem: hybrid.run(problem, LOWER, UPPER, 4, 10, 6, 2, 0,
                                       initialization_mode="route_diverse"),
        ):
            problem = FlatProblem()
            _, stats = run(problem)
            self.assertEqual(stats["evaluations"], 10)
            self.assertEqual(stats["initialization_mode"], "route_diverse")
            self.assertEqual(stats["initial_distinct_routes"], 6)
            self.assertEqual(len({tuple(vector[27:]) for vector in problem.vectors[:6]}), 6)


if __name__ == "__main__":
    unittest.main()
