"""Focused tests for optional route-aware and adaptive-step operators."""
import random
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.modules.setdefault("trappist_tour", types.ModuleType("trappist_tour"))
sys.modules["trappist_tour"].udp = types.SimpleNamespace()

import run_nsga2 as search
import hybrid_nsga2 as hybrid


def parent(route, offset):
    values = [offset] * 3
    for leg in range(6):
        values.extend([offset + leg + 1] * 4)
    return search.Individual(values + list(route), 1.0, 1.0, 0.0, -1.0)


class OperatorImprovementTests(unittest.TestCase):
    def test_leg_blocks_follow_directed_edges_not_positions(self):
        first = parent([0, 1, 2, 3, 4, 5, 6], 10)
        second = parent([3, 4, 0, 2, 6, 1, 5], 30)
        route = [3, 4, 5, 6, 0, 1, 2]
        values = search.route_aware_real_values(route, [first, second], [0] * 34, [100] * 34, random.Random(2))
        self.assertEqual(values[:3], [30] * 3)
        self.assertIn(values[3:7], ([14] * 4, [31] * 4))  # both parents have 3 -> 4
        self.assertEqual(values[7:11], [15] * 4)  # first parent 4 -> 5
        self.assertEqual(values[11:15], [16] * 4)  # first parent 5 -> 6
        self.assertEqual(values[19:23], [11] * 4)  # first parent 0 -> 1
        self.assertEqual(values[23:27], [12] * 4)  # first parent 1 -> 2
        self.assertTrue(all(0 <= value <= 100 for value in values[15:19]))

    def test_route_aware_children_are_bounded_permutations(self):
        first = parent([0, 1, 2, 3, 4, 5, 6], 10)
        second = parent([6, 4, 2, 0, 1, 3, 5], 20)
        lower = [0] * 34
        upper = [100] * 27 + [6] * 7
        rng = random.Random(5)
        for _ in range(100):
            child = search.crossover_and_mutate(first, second, lower, upper, rng, crossover_mode="route_aware")
            self.assertEqual(sorted(child[27:]), list(range(7)))
            self.assertTrue(all(lower[i] <= child[i] <= upper[i] for i in range(27)))

    def test_recent_success_adjusts_only_real_step_scale(self):
        state = hybrid.new_step_size_state()
        for _ in range(10):
            hybrid.update_step_size(state, "swap", True)
        self.assertEqual(state["attempts"], 0)
        for _ in range(10):
            hybrid.update_step_size(state, "real_perturbation", False)
        self.assertAlmostEqual(state["scale"], 0.8)
        for _ in range(10):
            hybrid.update_step_size(state, "combined", True)
        self.assertAlmostEqual(state["scale"], 0.96)
        self.assertEqual(state["attempts"], 20)
        self.assertEqual(state["successes"], 10)
        self.assertEqual(state["window_attempts"], 0)

    def test_route_diverse_selection_prefers_less_represented_routes(self):
        repeated = parent([0, 1, 2, 3, 4, 5, 6], 10)
        another = parent([0, 1, 2, 3, 4, 5, 6], 20)
        novel = parent([6, 5, 4, 3, 2, 1, 0], 30)
        repeated.crowding, another.crowding, novel.crowding = 10, 9, 1
        self.assertEqual(search.select_partial_front([repeated, another, novel], 2, [], "crowding"),
                         [repeated, another])
        self.assertEqual(search.select_partial_front([repeated, another, novel], 2, [], "route_diverse"),
                         [repeated, novel])
        self.assertEqual(search.select_partial_front([another, novel], 1, [repeated], "route_diverse"),
                         [novel])

    def test_diversity_does_not_override_front_rank(self):
        superior = parent([0, 1, 2, 3, 4, 5, 6], 10)
        inferior = parent([6, 5, 4, 3, 2, 1, 0], 20)
        superior.dv, superior.mission_time = 1, 1
        inferior.dv, inferior.mission_time = 2, 2
        self.assertEqual(hybrid.select_population([inferior, superior], 1, "route_diverse"), [superior])


if __name__ == "__main__":
    unittest.main()
