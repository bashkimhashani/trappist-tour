"""Population initialization and comparison-run integration tests."""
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
import run_experiments as experiments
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

    def test_example_neighborhood_seeds_half_the_population(self):
        vectors = search.initial_candidates(EXAMPLE, LOWER, UPPER, 40, random.Random(12), "example_neighborhood")
        replay = search.initial_candidates(EXAMPLE, LOWER, UPPER, 40, random.Random(12), "example_neighborhood")
        self.assertEqual(vectors, replay)
        self.assertEqual(len(vectors), 40)
        self.assertEqual(vectors[0], EXAMPLE)
        self.assertTrue(all(compare.valid_vector(vector, LOWER, UPPER) for vector in vectors))
        for neighbor in vectors[1:20]:
            self.assertEqual(neighbor[27:], EXAMPLE[27:])
            changes = [abs(a - b) for a, b in zip(neighbor[:27], EXAMPLE[:27]) if a != b]
            self.assertIn(len(changes), (1, 2))
            self.assertLessEqual(max(changes), 0.02)
        self.assertGreater(len({tuple(vector[27:]) for vector in vectors[20:]}), 1)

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

    def test_scoring_priority_keeps_pareto_and_constraint_ranks_within_groups(self):
        faster_outside = search.Individual(EXAMPLE, 2500, 1000, 0, -1)
        better = search.Individual(EXAMPLE, 2000, 3500, 0, -1)
        worse = search.Individual(EXAMPLE, 2200, 3600, 0, -1)
        unsafe = search.Individual(EXAMPLE, 100, 500, 0, 1)
        population = [faster_outside, better, worse, unsafe]
        self.assertEqual(experiments.rank_population(population, False)[0], [faster_outside, better])
        self.assertEqual(experiments.rank_population(population, True), [[better], [worse], [faster_outside], [unsafe]])
        self.assertEqual([item.rank for item in population], [2, 0, 1, 3])


if __name__ == "__main__":
    unittest.main()
