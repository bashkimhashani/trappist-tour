"""Exact fitness caching and candidate-budget integration tests."""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
sys.modules["trappist_tour"].udp = types.SimpleNamespace()

import compare_algorithms as compare
import hybrid_nsga2 as hybrid
import run_nsga2 as search
import run_experiments as experiment
from fitness_cache import FitnessCache


LOWER = [0.0] * 27 + [0.0] * 7
UPPER = [1.0] * 27 + [6.0] * 7
EXAMPLE = [0.5] * 27 + list(range(7))


class Problem:
    def __init__(self):
        self.calls = []

    def example(self):
        return list(EXAMPLE)

    def fitness(self, vector):
        self.calls.append(list(vector))
        return [sum(vector[:27]), 1000.0, 0.0, -7.0]


class FitnessCacheTests(unittest.TestCase):
    def test_command_line_cache_options(self):
        for parse in (compare.parse_args, search.parse_args, experiment.arguments):
            with patch.object(sys, "argv", ["runner", "--fitness-cache", "--fitness-cache-size", "3"]):
                args = parse()
                self.assertTrue(args.fitness_cache)
                self.assertEqual(args.fitness_cache_size, 3)
            with patch.object(sys, "argv", ["runner", "--no-fitness-cache"]):
                self.assertFalse(parse().fitness_cache)

    def test_exact_keys_and_complete_result(self):
        problem = Problem()
        cache = FitnessCache(problem, enabled=True, max_size=5)
        near = list(EXAMPLE)
        near[0] += 2 ** -40
        first = cache.fitness(EXAMPLE)
        self.assertEqual(tuple(first), (13.5, 1000.0, 0.0, -7.0))
        self.assertEqual(tuple(cache.fitness(list(EXAMPLE))), tuple(first))
        self.assertNotEqual(tuple(cache.fitness(near)), tuple(first))
        stats = cache.stats()
        self.assertEqual(stats["requested_evaluations"], 3)
        self.assertEqual(stats["evaluator_calls"], 2)
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["evaluator_failures"], 0)
        self.assertGreaterEqual(stats["elapsed_seconds"], 0)

    def test_lru_hit_refreshes_recency(self):
        problem = Problem()
        cache = FitnessCache(problem, enabled=True, max_size=2)
        a = list(EXAMPLE)
        b = list(EXAMPLE)
        c = list(EXAMPLE)
        b[0], c[0] = 0.6, 0.7
        for vector in (a, b, a, c, a, b):
            cache.fitness(vector)
        self.assertEqual(problem.calls, [a, b, c, b])
        self.assertEqual(cache.stats()["cache_hits"], 2)

    def test_signed_zero_and_last_gene_are_distinct(self):
        problem = Problem()
        cache = FitnessCache(problem, enabled=True)
        a = list(EXAMPLE)
        a[0] = 0.0
        b = list(a)
        b[0] = -0.0
        c = list(a)
        c[-1] = 5
        for vector in (a, b, c, a):
            cache.fitness(vector)
        self.assertEqual(cache.stats()["evaluator_calls"], 3)
        self.assertEqual(cache.stats()["cache_hits"], 1)

    def test_input_and_result_mutation_do_not_corrupt_cache(self):
        problem = Problem()
        cache = FitnessCache(problem, enabled=True, max_size=2)
        vector = list(EXAMPLE)
        result = cache.fitness(vector)
        vector[0] = 0.7
        if isinstance(result, list):
            result[2] = 99
        self.assertEqual(tuple(cache.fitness(EXAMPLE)), (13.5, 1000.0, 0.0, -7.0))
        self.assertEqual(cache.stats()["evaluator_calls"], 1)

    def test_disabled_cache_always_calls_evaluator(self):
        problem = Problem()
        cache = FitnessCache(problem, enabled=False, max_size=2)
        self.assertEqual(tuple(cache.fitness(EXAMPLE)), tuple(cache.fitness(EXAMPLE)))
        stats = cache.stats()
        self.assertEqual(stats["requested_evaluations"], 2)
        self.assertEqual(stats["evaluator_calls"], 2)
        self.assertEqual(stats["cache_hits"], 0)

    def test_exceptions_and_malformed_results_are_not_cached(self):
        class FailingProblem:
            def __init__(self):
                self.calls = 0

            def fitness(self, vector):
                self.calls += 1
                if self.calls <= 2:
                    raise RuntimeError("failure")
                if self.calls <= 4:
                    return [1, 2, 3]
                if self.calls <= 6:
                    return [1, 2, 3, float("nan")]
                return [1, 2, 3, 4]

        problem = FailingProblem()
        cache = FitnessCache(problem, enabled=True, max_size=2)
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                cache.fitness(EXAMPLE)
        for _ in range(4):
            cache.fitness(EXAMPLE)
        self.assertEqual(tuple(cache.fitness(EXAMPLE)), (1, 2, 3, 4))
        self.assertEqual(tuple(cache.fitness(EXAMPLE)), (1, 2, 3, 4))
        stats = cache.stats()
        self.assertEqual(stats["requested_evaluations"], 8)
        self.assertEqual(stats["evaluator_calls"], 7)
        self.assertEqual(stats["evaluator_failures"], 6)
        self.assertEqual(stats["cache_hits"], 1)

    def test_both_optimizers_charge_each_duplicate_request(self):
        def initial(example, lower, upper, count, rng, mode):
            return [list(EXAMPLE) for _ in range(count)]

        runs = (
            lambda problem: compare.nsga2_run(problem, LOWER, UPPER, 4, 12, 4,
                                               cache_enabled=True, cache_size=2),
            lambda problem: hybrid.run(problem, LOWER, UPPER, 4, 12, 4, 1, 2,
                                       cache_enabled=True, cache_size=2),
        )
        with patch.object(search, "initial_candidates", side_effect=initial), \
             patch.object(search, "crossover_and_mutate", return_value=list(EXAMPLE)), \
             patch.object(hybrid, "apply_operator", return_value=list(EXAMPLE)):
            for run in runs:
                problem = Problem()
                _, stats = run(problem)
                self.assertEqual(stats["evaluations"], 12)
                self.assertEqual(stats["requested_evaluations"], 12)
                self.assertEqual(stats["evaluator_calls"], 1)
                self.assertEqual(stats["cache_hits"], 11)
                self.assertEqual(stats["evaluator_failures"], 0)
                self.assertEqual(len(problem.calls), 1)


if __name__ == "__main__":
    unittest.main()
