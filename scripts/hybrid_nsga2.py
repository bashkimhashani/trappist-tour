"""Problem-specific local search and a budgeted hybrid NSGA-II runner."""

from __future__ import annotations

import math
import random
from numbers import Real
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_nsga2 as search


REFERENCE = (2500.0, 4000.0)
VECTOR_LENGTH = search.REAL_VARIABLES + search.PLANETS


def eligible(individual: search.Individual) -> bool:
    return (
        individual.feasible
        and individual.dv < REFERENCE[0]
        and individual.mission_time < REFERENCE[1]
    )


def valid_vector(vector: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> bool:
    if len(vector) != VECTOR_LENGTH:
        return False
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in vector):
        return False
    values = [float(value) for value in vector]
    return (
        all(math.isfinite(value) for value in values)
        and all(lower[i] <= values[i] <= upper[i] for i in range(search.REAL_VARIABLES))
        and sorted(values[search.REAL_VARIABLES:]) == list(range(search.PLANETS))
    )


def evaluate(
    problem: Any,
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    stats: Dict[str, int],
) -> Optional[search.Individual]:
    """Evaluate one valid-or-invalid candidate and charge exactly one call."""
    stats["evaluations"] += 1
    if not valid_vector(vector, lower, upper):
        stats["invalid_vectors"] += 1
        return None
    try:
        result = problem.fitness(list(vector))
        if not isinstance(result, (list, tuple)) or len(result) != 4:
            raise ValueError("unexpected evaluator result")
        values = [float(value) for value in result]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("non-finite evaluator result")
    except Exception:
        stats["failures"] += 1
        return None
    item = search.Individual([float(value) for value in vector], *values)
    if eligible(item):
        stats["feasible_evaluations"] += 1
    return item


def route_neighbor(vector: Sequence[float], rng: random.Random) -> List[float]:
    """Apply one permutation-preserving swap, insertion, or reversal move."""
    child = list(vector)
    route = child[search.REAL_VARIABLES:]
    move = rng.choice(("swap", "insertion", "reversal"))
    first, second = sorted(rng.sample(range(search.PLANETS), 2))
    if move == "swap":
        route[first], route[second] = route[second], route[first]
    elif move == "insertion":
        value = route.pop(second)
        route.insert(first, value)
    else:
        route[first:second + 1] = reversed(route[first:second + 1])
    return child[:search.REAL_VARIABLES] + route


def real_neighbor(
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
) -> List[float]:
    """Perturb one or two real values by a fraction of their allowed range."""
    child = list(vector)
    count = 1 if rng.random() < 0.8 else 2
    for index in rng.sample(range(search.REAL_VARIABLES), count):
        span = upper[index] - lower[index]
        child[index] = min(upper[index], max(lower[index], child[index] + rng.uniform(-0.12, 0.12) * span))
    return child


def make_neighbor(
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
) -> List[float]:
    """Sample a bounded mixed-vector move without enumerating all neighbors."""
    if rng.random() < 0.25:
        return real_neighbor(route_neighbor(vector, rng), lower, upper, rng)
    if rng.random() < 0.5:
        return route_neighbor(vector, rng)
    return real_neighbor(vector, lower, upper, rng)


def archive_update(
    archive: Sequence[search.Individual],
    candidates: Sequence[search.Individual],
    max_size: int = search.MAX_SUBMISSIONS,
) -> List[search.Individual]:
    """Keep feasible nondominated points, deduplicated and crowding-truncated."""
    unique = {}
    for item in list(archive) + list(candidates):
        if eligible(item):
            unique[tuple(item.vector)] = item
    feasible = list(unique.values())
    front = [
        item for item in feasible
        if not any(search.dominates(other, item) for other in feasible if other is not item)
    ]
    if len(front) > max_size:
        search.rank_and_crowding(front)
        front.sort(key=lambda item: item.crowding, reverse=True)
        front = front[:max_size]
    return front


def select_population(candidates: Sequence[search.Individual], population_size: int) -> List[search.Individual]:
    fronts = search.rank_and_crowding(list(candidates))
    selected: List[search.Individual] = []
    for front in fronts:
        if len(selected) + len(front) <= population_size:
            selected.extend(front)
        else:
            front.sort(key=lambda item: item.crowding, reverse=True)
            selected.extend(front[:population_size - len(selected)])
            break
    return selected


def local_search(
    seeds: Sequence[search.Individual],
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
    budget: int,
    stats: Dict[str, int],
) -> List[search.Individual]:
    """Evaluate at most ``budget`` sampled neighbors around selected elites."""
    evaluated: List[search.Individual] = []
    for seed in seeds:
        if stats["evaluations"] >= budget + stats["_budget_start"]:
            break
        remaining = budget + stats["_budget_start"] - stats["evaluations"]
        for _ in range(remaining):
            item = evaluate(problem, make_neighbor(seed.vector, lower, upper, rng), lower, upper, stats)
            if item is not None:
                evaluated.append(item)
    return evaluated


def run(
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    seed: int,
    evaluation_budget: int,
    population_size: int,
    local_search_frequency: int,
    local_search_budget: int,
) -> Tuple[List[search.Individual], Dict[str, int]]:
    """Run NSGA-II plus sampled local search with an exact evaluator budget."""
    rng = random.Random(seed)
    stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0, "local_search_evaluations": 0}
    population: List[search.Individual] = []
    archive: List[search.Individual] = []
    initial = [problem.example()]
    initial.extend(search.random_candidate(lower, upper, rng) for _ in range(min(population_size, evaluation_budget) - 1))
    for vector in initial:
        item = evaluate(problem, vector, lower, upper, stats)
        if item is not None:
            population.append(item)
            archive = archive_update(archive, [item])

    generation = 0
    while stats["evaluations"] < evaluation_budget and len(population) >= 2:
        generation += 1
        search.rank_and_crowding(population)
        offspring: List[search.Individual] = []
        while len(offspring) < population_size and stats["evaluations"] < evaluation_budget:
            child_vector = search.crossover_and_mutate(
                search.tournament(population, rng),
                search.tournament(population, rng),
                lower,
                upper,
                rng,
            )
            item = evaluate(problem, child_vector, lower, upper, stats)
            if item is not None:
                offspring.append(item)
        if offspring:
            population = select_population(population + offspring, population_size)
            archive = archive_update(archive, offspring)
        if (
            generation % local_search_frequency == 0
            and stats["evaluations"] < evaluation_budget
            and local_search_budget > 0
        ):
            elites = search.rank_and_crowding(population)[0][:max(1, min(3, len(population)))]
            stats["_budget_start"] = stats["evaluations"]
            local = local_search(elites, problem, lower, upper, rng, min(local_search_budget, evaluation_budget - stats["evaluations"]), stats)
            stats["local_search_evaluations"] += stats["evaluations"] - stats["_budget_start"]
            population = select_population(population + local, population_size)
            archive = archive_update(archive, local)
        if not offspring and stats["evaluations"] < evaluation_budget:
            break

    # Keep the contract exact even if evaluator failures leave too few parents.
    while stats["evaluations"] < evaluation_budget:
        item = evaluate(problem, search.random_candidate(lower, upper, rng), lower, upper, stats)
        if item is not None:
            archive = archive_update(archive, [item])
    stats.pop("_budget_start", None)
    stats["archive_size"] = len(archive)
    return archive, stats
