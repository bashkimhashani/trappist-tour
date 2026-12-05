"""A small, reproducible NSGA-II optimizer for the TRAPPIST Tour problem."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from fitness_cache import FitnessCache, add_cache_arguments


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trappist_tour import udp as udp_module  # noqa: E402


REAL_VARIABLES = 27
PLANETS = 7
MAX_SUBMISSIONS = 100
DV_REFERENCE = 2500.0
TIME_REFERENCE = 4000.0
INITIALIZATION_MODES = ("random", "route_diverse", "example_neighborhood")


@dataclass
class Individual:
    """A decision vector together with the evaluator information we need."""

    vector: List[float]
    dv: float
    mission_time: float
    eq_constraint: float
    ineq_constraint: float
    rank: int = 0
    crowding: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.eq_constraint == 0 and self.ineq_constraint <= 0

    @property
    def objectives(self) -> Tuple[float, float]:
        return self.dv, self.mission_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--initialization-mode", choices=INITIALIZATION_MODES, default="random")
    parser.add_argument("--crossover-mode", choices=("standard", "route_aware"), default="standard")
    parser.add_argument("--diversity-selection", choices=("crowding", "route_diverse"), default="crowding")
    add_cache_arguments(parser)
    args = parser.parse_args()
    if args.population_size < 2:
        parser.error("--population-size must be at least 2")
    if args.generations < 0:
        parser.error("--generations cannot be negative")
    return args


def random_candidate(
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    rng: random.Random,
) -> List[float]:
    """Create a bounded real part followed by a valid random permutation."""
    real_part = [
        rng.uniform(lower, upper)
        for lower, upper in zip(lower_bounds[:REAL_VARIABLES], upper_bounds[:REAL_VARIABLES])
    ]
    sequence = list(range(PLANETS))
    rng.shuffle(sequence)
    return real_part + [float(value) for value in sequence]


def initial_candidates(
    example: Sequence[float],
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    count: int,
    rng: random.Random,
    mode: str = "random",
) -> List[List[float]]:
    """Keep the example, then fill the population with bounded candidates."""
    if mode not in INITIALIZATION_MODES:
        raise ValueError("initialization mode must be one of " + ", ".join(INITIALIZATION_MODES))
    if count < 1:
        return []
    candidates = [list(example)]
    if mode == "example_neighborhood":
        # Use half the slots for the example and nearby trajectories on its route.
        for _ in range(1, count // 2):
            neighbor = list(example)
            coordinate_count = 1 if rng.random() < 0.85 else 2
            for index in rng.sample(range(REAL_VARIABLES), coordinate_count):
                lower, upper = lower_bounds[index], upper_bounds[index]
                step = rng.choice((0.001, 0.005, 0.02)) * (upper - lower)
                neighbor[index] = min(upper, max(lower, neighbor[index] + rng.uniform(-step, step)))
            candidates.append(neighbor)
    if mode in ("random", "example_neighborhood"):
        candidates.extend(random_candidate(lower_bounds, upper_bounds, rng) for _ in range(count - len(candidates)))
        return candidates

    example_route = tuple(int(value) for value in example[REAL_VARIABLES:])
    routes = [route for route in itertools.permutations(range(PLANETS)) if route != example_route]
    distinct = rng.sample(routes, min(count - 1, len(routes)))
    # Once all 7! routes have been used, further slots reuse routes with new real values.
    selected = distinct + [rng.choice(routes) for _ in range(count - 1 - len(distinct))]
    for route in selected:
        real_part = [rng.uniform(lower_bounds[i], upper_bounds[i]) for i in range(REAL_VARIABLES)]
        candidates.append(real_part + [float(planet) for planet in route])
    return candidates


def distinct_route_count(population: Sequence[Individual]) -> int:
    return len({tuple(item.vector[REAL_VARIABLES:]) for item in population})


def order_crossover(
    first: Sequence[float], second: Sequence[float], rng: random.Random
) -> List[float]:
    """Use order crossover (OX), which always returns a permutation."""
    left, right = sorted(rng.sample(range(PLANETS), 2))
    child: List[Optional[float]] = [None] * PLANETS
    child[left : right + 1] = first[left : right + 1]
    remaining = [gene for gene in second if gene not in child]
    position = (right + 1) % PLANETS
    for gene in remaining:
        while child[position] is not None:
            position = (position + 1) % PLANETS
        child[position] = gene
        position = (position + 1) % PLANETS
    return [float(gene) for gene in child]


def crossover_and_mutate(
    parent_a: Individual,
    parent_b: Individual,
    lower_bounds: Sequence[float],
    upper_bounds: Sequence[float],
    rng: random.Random,
    crossover_mode: str = "standard",
) -> List[float]:
    """Create one child using bounded real operators and permutation operators."""
    if crossover_mode not in ("standard", "route_aware"):
        raise ValueError("crossover_mode must be standard or route_aware")
    if crossover_mode == "route_aware":
        return route_aware_crossover_and_mutate(parent_a, parent_b, lower_bounds, upper_bounds, rng)
    child_real = []
    for index in range(REAL_VARIABLES):
        low = min(parent_a.vector[index], parent_b.vector[index])
        high = max(parent_a.vector[index], parent_b.vector[index])
        value = rng.uniform(low, high)

        # Gaussian mutation is clipped to the evaluator's bounds.
        if rng.random() < 1.0 / REAL_VARIABLES:
            span = upper_bounds[index] - lower_bounds[index]
            value += rng.gauss(0.0, 0.10 * span)
        child_real.append(min(upper_bounds[index], max(lower_bounds[index], value)))

    if rng.random() < 0.9:
        child_sequence = order_crossover(
            parent_a.vector[REAL_VARIABLES:], parent_b.vector[REAL_VARIABLES:], rng
        )
    else:
        child_sequence = [float(value) for value in parent_a.vector[REAL_VARIABLES:]]

    if rng.random() < 1.0 / PLANETS:
        first, second = rng.sample(range(PLANETS), 2)
        child_sequence[first], child_sequence[second] = (
            child_sequence[second],
            child_sequence[first],
        )
    return child_real + child_sequence


def route_aware_real_values(
    route: Sequence[float], parents: Sequence[Individual], lower: Sequence[float],
    upper: Sequence[float], rng: random.Random,
) -> List[float]:
    """Inherit blocks for matching directed legs; initialize new legs uniformly."""
    routes = [parent.vector[REAL_VARIABLES:] for parent in parents]
    matching_initial = [parent for parent, sequence in zip(parents, routes) if sequence[0] == route[0]]
    if matching_initial:
        values = list(rng.choice(matching_initial).vector[:3])
    else:
        values = [rng.uniform(lower[i], upper[i]) for i in range(3)]

    for leg in range(PLANETS - 1):
        matches = []
        for parent, sequence in zip(parents, routes):
            for source_leg in range(PLANETS - 1):
                if sequence[source_leg:source_leg + 2] == list(route[leg:leg + 2]):
                    matches.append(parent.vector[3 + 4 * source_leg:3 + 4 * source_leg + 4])
        start = 3 + 4 * leg
        block = rng.choice(matches) if matches else [rng.uniform(lower[i], upper[i]) for i in range(start, start + 4)]
        values.extend(min(upper[i], max(lower[i], value)) for i, value in enumerate(block, start))
    return values


def route_aware_crossover_and_mutate(
    parent_a: Individual, parent_b: Individual, lower: Sequence[float],
    upper: Sequence[float], rng: random.Random,
) -> List[float]:
    """Build the final route first, then map continuous values to its legs."""
    if rng.random() < 0.9:
        route = order_crossover(parent_a.vector[REAL_VARIABLES:], parent_b.vector[REAL_VARIABLES:], rng)
    else:
        route = list(parent_a.vector[REAL_VARIABLES:])
    if rng.random() < 1.0 / PLANETS:
        first, second = rng.sample(range(PLANETS), 2)
        route[first], route[second] = route[second], route[first]
    values = route_aware_real_values(route, (parent_a, parent_b), lower, upper, rng)
    for index in range(REAL_VARIABLES):
        if rng.random() < 1.0 / REAL_VARIABLES:
            values[index] += rng.gauss(0.0, 0.10 * (upper[index] - lower[index]))
        values[index] = min(upper[index], max(lower[index], values[index]))
    return values + route


def evaluate(problem: Any, vector: List[float]) -> Optional[Individual]:
    """Evaluate one candidate, ignoring evaluator failures and malformed results."""
    try:
        result = problem.fitness(vector)
    except Exception as error:  # A bad trajectory must not stop the optimization.
        print(f"Skipping evaluator failure: {error}")
        return None

    if not isinstance(result, (list, tuple)) or len(result) != 4:
        return None
    try:
        dv, mission_time, eq_constraint, ineq_constraint = (
            float(result[0]),
            float(result[1]),
            float(result[2]),
            float(result[3]),
        )
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (dv, mission_time, eq_constraint, ineq_constraint)):
        return None
    return Individual(list(vector), dv, mission_time, eq_constraint, ineq_constraint)


def constraint_key(individual: Individual) -> Tuple[int, int, float]:
    """Order infeasible candidates after feasible ones by constraint violation."""
    if individual.feasible:
        return 0, 0, 0.0
    invalid_permutation = int(individual.eq_constraint != 0)
    positive_inequality = max(0.0, individual.ineq_constraint)
    return 1, invalid_permutation, positive_inequality


def dominates(first: Individual, second: Individual) -> bool:
    """Constraint-aware Pareto dominance for minimization objectives."""
    first_key = constraint_key(first)
    second_key = constraint_key(second)
    if first_key != second_key:
        return first_key < second_key
    if not first.feasible:
        return first_key[2] < second_key[2]
    return (
        all(a <= b for a, b in zip(first.objectives, second.objectives))
        and any(a < b for a, b in zip(first.objectives, second.objectives))
    )


def fast_nondominated_sort(population: List[Individual]) -> List[List[Individual]]:
    """Return NSGA-II fronts using constraint-aware dominance."""
    dominated_by = {id(individual): 0 for individual in population}
    dominates_list = {id(individual): [] for individual in population}
    fronts: List[List[Individual]] = [[]]

    for first in population:
        for second in population:
            if first is second:
                continue
            if dominates(first, second):
                dominates_list[id(first)].append(second)
            elif dominates(second, first):
                dominated_by[id(first)] += 1
        if dominated_by[id(first)] == 0:
            first.rank = 0
            fronts[0].append(first)

    front_index = 0
    while front_index < len(fronts) and fronts[front_index]:
        next_front: List[Individual] = []
        for first in fronts[front_index]:
            for second in dominates_list[id(first)]:
                dominated_by[id(second)] -= 1
                if dominated_by[id(second)] == 0:
                    second.rank = front_index + 1
                    next_front.append(second)
        if next_front:
            fronts.append(next_front)
        front_index += 1
    return fronts


def assign_crowding_distance(front: List[Individual]) -> None:
    """Measure how isolated each point is in objective space."""
    if not front:
        return
    for individual in front:
        individual.crowding = 0.0
    if len(front) <= 2:
        for individual in front:
            individual.crowding = math.inf
        return

    for objective_index in range(2):
        ordered = sorted(front, key=lambda individual: individual.objectives[objective_index])
        ordered[0].crowding = math.inf
        ordered[-1].crowding = math.inf
        minimum = ordered[0].objectives[objective_index]
        maximum = ordered[-1].objectives[objective_index]
        if maximum == minimum:
            continue
        for index in range(1, len(ordered) - 1):
            if math.isinf(ordered[index].crowding):
                continue
            previous_value = ordered[index - 1].objectives[objective_index]
            next_value = ordered[index + 1].objectives[objective_index]
            ordered[index].crowding += (next_value - previous_value) / (maximum - minimum)


def rank_and_crowding(population: List[Individual]) -> List[List[Individual]]:
    fronts = fast_nondominated_sort(population)
    for front in fronts:
        assign_crowding_distance(front)
    return fronts


def select_partial_front(
    front: Sequence[Individual], count: int, selected: Sequence[Individual],
    diversity_selection: str = "crowding",
) -> List[Individual]:
    """Fill a partial front by crowding, optionally preferring less represented routes."""
    if diversity_selection not in ("crowding", "route_diverse"):
        raise ValueError("diversity_selection must be crowding or route_diverse")
    remaining = sorted(front, key=lambda individual: individual.crowding, reverse=True)
    if diversity_selection == "crowding":
        return remaining[:count]
    route_counts = {}
    for individual in selected:
        route = tuple(individual.vector[REAL_VARIABLES:])
        route_counts[route] = route_counts.get(route, 0) + 1
    chosen = []
    for _ in range(min(count, len(remaining))):
        # Stable crowding order breaks ties among equally represented routes.
        best = min(range(len(remaining)), key=lambda i: route_counts.get(tuple(remaining[i].vector[REAL_VARIABLES:]), 0))
        item = remaining.pop(best)
        chosen.append(item)
        route = tuple(item.vector[REAL_VARIABLES:])
        route_counts[route] = route_counts.get(route, 0) + 1
    return chosen


def tournament(population: List[Individual], rng: random.Random) -> Individual:
    first, second = rng.sample(population, 2)
    if first.rank != second.rank:
        return first if first.rank < second.rank else second
    if first.crowding != second.crowding:
        return first if first.crowding > second.crowding else second
    return first if rng.random() < 0.5 else second


def update_archive(archive: List[Individual], population: List[Individual]) -> List[Individual]:
    """Keep only nondominated feasible points inside the scoring reference box."""
    eligible = archive + [
        individual
        for individual in population
        if individual.feasible
        and individual.dv < DV_REFERENCE
        and individual.mission_time < TIME_REFERENCE
    ]
    unique = {}
    for individual in eligible:
        unique[tuple(individual.vector)] = individual
    feasible = list(unique.values())
    front = [
        individual
        for individual in feasible
        if not any(dominates(other, individual) for other in feasible if other is not individual)
    ]
    if len(front) > MAX_SUBMISSIONS:
        rank_and_crowding(front)
        front.sort(key=lambda individual: individual.crowding, reverse=True)
        front = front[:MAX_SUBMISSIONS]
    return front


def save_archive(archive: List[Individual]) -> None:
    output = [
        {
            "decisionVector": [[float(value) for value in individual.vector] for individual in archive],
            "problem": "trappist-tour",
            "challenge": "spoc-trappist-tour",
        }
    ]
    output_path = PROJECT_ROOT / "results" / "nsga2_front.json"
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


def save_progress(rows: List[dict]) -> None:
    output_path = PROJECT_ROOT / "results" / "nsga2_progress.csv"
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(archive: List[Individual]) -> None:
    import matplotlib.pyplot as plt

    output_path = PROJECT_ROOT / "results" / "nsga2_frontier.png"
    figure, axis = plt.subplots()
    if archive:
        axis.scatter(
            [individual.dv for individual in archive],
            [individual.mission_time for individual in archive],
            color="tab:blue",
        )
    axis.set_xlabel("Delta V (m/s)")
    axis.set_ylabel("Mission time (days)")
    axis.set_title("NSGA-II nondominated feasible archive")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    problem = udp_module.udp
    evaluator = FitnessCache(problem, enabled=args.fitness_cache, max_size=args.fitness_cache_size)
    lower_bounds, upper_bounds = problem.get_bounds()

    initial_vectors = initial_candidates(problem.example(), lower_bounds, upper_bounds,
                                         args.population_size, rng, args.initialization_mode)
    population = [
        individual
        for vector in initial_vectors
        if (individual := evaluate(evaluator, vector)) is not None
    ]
    initial_distinct_routes = distinct_route_count(population)
    archive: List[Individual] = []
    progress = []

    for generation in range(args.generations + 1):
        if population:
            rank_and_crowding(population)
        archive = update_archive(archive, population)
        feasible = [individual for individual in population if individual.feasible]
        progress.append(
            {
                "generation": generation,
                "evaluated": len(population),
                "feasible": len(feasible),
                "archive_size": len(archive),
                "best_dv": min((individual.dv for individual in feasible), default=""),
                "best_mission_time": min(
                    (individual.mission_time for individual in feasible), default=""
                ),
            }
        )
        if generation == args.generations or len(population) < 2:
            break

        offspring: List[Individual] = []
        attempts = 0
        max_attempts = args.population_size * 20
        while len(offspring) < args.population_size and attempts < max_attempts:
            attempts += 1
            parent_a = tournament(population, rng)
            parent_b = tournament(population, rng)
            vector = crossover_and_mutate(parent_a, parent_b, lower_bounds, upper_bounds, rng,
                                          crossover_mode=args.crossover_mode)
            child = evaluate(evaluator, vector)
            if child is not None:
                offspring.append(child)

        if not offspring:
            break

        combined = population + offspring
        fronts = rank_and_crowding(combined)
        next_population: List[Individual] = []
        for front in fronts:
            if len(next_population) + len(front) <= args.population_size:
                next_population.extend(front)
            else:
                next_population.extend(select_partial_front(front, args.population_size - len(next_population),
                                                            next_population, args.diversity_selection))
                break
        population = next_population

    cache_stats = evaluator.stats()
    save_archive(archive)
    save_progress(progress)
    save_plot(archive)
    (results_dir / "nsga2_evaluation_stats.json").write_text(
        json.dumps(cache_stats, indent=2) + "\n", encoding="utf-8"
    )
    print("Evaluation statistics: {}".format(json.dumps(cache_stats)))
    print(f"Saved {len(archive)} archive vectors to results/nsga2_front.json")
    print(f"Initialization: {args.initialization_mode}; distinct initial routes: {initial_distinct_routes}")
    print("Saved results/nsga2_progress.csv and results/nsga2_frontier.png")


if __name__ == "__main__":
    main()
