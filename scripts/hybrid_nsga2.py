"""Problem-specific local search and a budgeted hybrid NSGA-II runner."""

from __future__ import annotations

import math
import random
import hashlib
import json
import os
import tempfile
import time
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_nsga2 as search
import search_progress
from fitness_cache import FitnessCache


REFERENCE = (2500.0, 4000.0)
VECTOR_LENGTH = search.REAL_VARIABLES + search.PLANETS
OPERATOR_NAMES = ("swap", "insertion", "reversal", "real_perturbation", "combined")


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
        search_progress.record_evaluation(stats, None, problem)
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
        search_progress.record_evaluation(stats, None, problem)
        return None
    item = search.Individual([float(value) for value in vector], *values)
    if eligible(item):
        stats["feasible_evaluations"] += 1
    search_progress.record_evaluation(stats, item, problem)
    return item


def route_move(vector: Sequence[float], move: str, rng: random.Random) -> List[float]:
    """Apply one named permutation-preserving route move."""
    child = list(vector)
    route = child[search.REAL_VARIABLES:]
    first, second = sorted(rng.sample(range(search.PLANETS), 2))
    if move == "swap":
        route[first], route[second] = route[second], route[first]
    elif move == "insertion":
        value = route.pop(second)
        route.insert(first, value)
    else:
        route[first:second + 1] = reversed(route[first:second + 1])
    return child[:search.REAL_VARIABLES] + route


def route_neighbor(vector: Sequence[float], rng: random.Random) -> List[float]:
    """Apply a randomly selected swap, insertion, or reversal move."""
    return route_move(vector, rng.choice(("swap", "insertion", "reversal")), rng)


def real_neighbor(
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
    step_scale: float = 1.0,
) -> List[float]:
    """Perturb one or two real values with mostly fine-grained steps.

    Feasible trajectories occupy a narrow region of the continuous search
    space.  Small steps preserve promising trajectories more often, while a
    minority of larger steps keeps the neighborhood search able to escape a
    local basin.
    """
    child = list(vector)
    count = 1 if rng.random() < 0.85 else 2
    for index in rng.sample(range(search.REAL_VARIABLES), count):
        span = upper[index] - lower[index]
        step_fraction = (0.035 if rng.random() < 0.75 else 0.12) * step_scale
        child[index] = min(
            upper[index],
            max(lower[index], child[index] + rng.uniform(-step_fraction, step_fraction) * span),
        )
    return child


def make_neighbor(
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
) -> List[float]:
    """Sample the fixed-probability hybrid operator without enumerating neighbors."""
    return apply_operator(fixed_operator(rng), vector, lower, upper, rng)


def fixed_operator(rng: random.Random) -> str:
    """The preserved fixed mode: route moves .375, real .375, combined .25."""
    value = rng.random()
    if value < 0.125:
        return "swap"
    if value < 0.25:
        return "insertion"
    if value < 0.375:
        return "reversal"
    if value < 0.75:
        return "real_perturbation"
    return "combined"


def apply_operator(
    operator: str,
    vector: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
    step_scale: float = 1.0,
) -> List[float]:
    """Apply one of the five named mixed-vector operators."""
    if operator in ("swap", "insertion", "reversal"):
        return route_move(vector, operator, rng)
    if operator == "real_perturbation":
        return real_neighbor(vector, lower, upper, rng, step_scale)
    if operator == "combined":
        route = rng.choice(("swap", "insertion", "reversal"))
        return real_neighbor(route_move(vector, route, rng), lower, upper, rng, step_scale)
    raise ValueError("unknown operator: {}".format(operator))


def new_step_size_state() -> Dict[str, Any]:
    """Create serializable state for adaptive real-valued local steps."""
    return {"scale": 1.0, "window_attempts": 0, "window_successes": 0,
            "attempts": 0, "successes": 0}


def update_step_size(state: Optional[Dict[str, Any]], operator: str, success: bool) -> None:
    """Adjust the scale every ten real-perturbation attempts using recent success."""
    if state is None or operator not in ("real_perturbation", "combined"):
        return
    state["attempts"] += 1
    state["window_attempts"] += 1
    if success:
        state["successes"] += 1
        state["window_successes"] += 1
    if state["window_attempts"] >= 10:
        factor = 1.2 if state["window_successes"] / state["window_attempts"] > 0.2 else 0.8
        state["scale"] = min(4.0, max(0.1, state["scale"] * factor))
        state["window_attempts"] = 0
        state["window_successes"] = 0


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


def select_population(
    candidates: Sequence[search.Individual], population_size: int,
    diversity_selection: str = "crowding",
) -> List[search.Individual]:
    fronts = search.rank_and_crowding(list(candidates))
    selected: List[search.Individual] = []
    for front in fronts:
        if len(selected) + len(front) <= population_size:
            selected.extend(front)
        else:
            selected.extend(search.select_partial_front(front, population_size - len(selected),
                                                        selected, diversity_selection))
            break
    return selected


def constraint_violation(item: search.Individual) -> float:
    """Scalar violation used only to compare two infeasible candidates."""
    return float(int(item.eq_constraint != 0)) + max(0.0, item.ineq_constraint)


def archive_hypervolume(archive: Sequence[search.Individual]) -> float:
    area, previous = 0.0, REFERENCE[1]
    for item in sorted(archive, key=lambda point: point.objectives):
        if item.mission_time < previous:
            area += (REFERENCE[0] - item.dv) * (previous - item.mission_time)
            previous = item.mission_time
    return area


def improvement_reward(
    candidate: Optional[search.Individual],
    parent: search.Individual,
    archive: Sequence[search.Individual],
) -> Tuple[float, bool]:
    """Return a bounded reward and whether the candidate improves the search.

    Reward components are: 0.75 for becoming feasible, 0.25 for reducing
    infeasible constraint violation, 0.75 for Pareto-dominating a feasible
    parent, and 1.0 for adding a new nondominated point to the archive.
    The boolean success is true when any component is earned.  A candidate
    that is infeasible can therefore earn only the violation-reduction part;
    it can never displace a feasible archive member because archive_update
    stores eligible feasible points only.
    """
    if candidate is None:
        return 0.0, False
    reward = 0.0
    if candidate.feasible and not parent.feasible:
        reward += 0.75
    elif not candidate.feasible and not parent.feasible:
        if constraint_violation(candidate) < constraint_violation(parent):
            reward += 0.25
    elif candidate.feasible and parent.feasible and search.dominates(candidate, parent):
        reward += 0.75

    archive_keys = {tuple(item.vector) for item in archive}
    useful = (
        eligible(candidate)
        and tuple(candidate.vector) not in archive_keys
        and not any(search.dominates(other, candidate) for other in archive)
    )
    if useful:
        reward += 1.0
    return reward, reward > 0.0


class UCBSelector:
    """UCB1 selector with epsilon exploration for permanently-live operators."""

    def __init__(self, names: Sequence[str], exploration: float = 1.0, epsilon: float = 0.10) -> None:
        self.names = tuple(names)
        self.exploration = exploration
        self.epsilon = epsilon
        self.counts = {name: 0 for name in self.names}
        self.rewards = {name: 0.0 for name in self.names}

    def scores(self) -> Dict[str, float]:
        total = sum(self.counts.values())
        if total == 0:
            return {name: 0.0 for name in self.names}
        scores = {}
        for name in self.names:
            if self.counts[name] == 0:
                scores[name] = float("inf")
            else:
                mean_reward = self.rewards[name] / self.counts[name]
                scores[name] = mean_reward + self.exploration * math.sqrt(
                    math.log(total) / self.counts[name]
                )
        return scores

    def select(self, rng: random.Random) -> Tuple[str, Dict[str, float]]:
        untried = [name for name in self.names if self.counts[name] == 0]
        if untried:
            choice = untried[0]
        elif rng.random() < self.epsilon:
            choice = rng.choice(self.names)
        else:
            scores = self.scores()
            best = max(scores.values())
            choice = rng.choice([name for name, score in scores.items() if score == best])
        return choice, self.scores()

    def update(self, name: str, reward: float) -> None:
        self.counts[name] += 1
        self.rewards[name] += reward


def record_operator_result(
    stats: Dict[str, Any],
    operator: str,
    reward: float,
    success: bool,
    scores: Optional[Dict[str, float]] = None,
) -> None:
    safe_scores = {
        name: (None if math.isinf(value) else value)
        for name, value in (scores or {}).items()
    }
    stats["operator_usage"][operator] += 1
    stats["operator_reward_sums"][operator] += reward
    if success:
        stats["operator_successes"][operator] += 1
    stats["operator_history"].append({
        "evaluation": stats["evaluations"],
        "operator": operator,
        "reward": reward,
        "success": success,
        "scores": safe_scores,
    })


def local_search(
    seeds: Sequence[search.Individual],
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
    budget: int,
    stats: Dict[str, Any],
    archive: Sequence[search.Individual],
    step_size_state: Optional[Dict[str, Any]] = None,
) -> List[search.Individual]:
    """Run fixed-probability iterated local search around the selected elites.

    Each elite owns a small search chain.  A neighbor that earns a positive
    improvement reward becomes the parent for the next visit to that chain.
    This lets several modest real-valued changes accumulate, while cycling
    across all selected elites prevents the whole interval budget from being
    spent around only the first one.
    """
    evaluated: List[search.Individual] = []
    current_archive = list(archive)
    if not seeds or budget <= 0:
        return evaluated

    parents = list(seeds)
    for step in range(budget):
        parent_index = step % len(parents)
        parent = parents[parent_index]
        operator = fixed_operator(rng)
        item = evaluate(
            problem,
            apply_operator(operator, parent.vector, lower, upper, rng,
                           step_size_state["scale"] if step_size_state is not None else 1.0),
            lower,
            upper,
            stats,
        )
        reward, success = improvement_reward(item, parent, current_archive)
        update_step_size(step_size_state, operator, success)
        record_operator_result(stats, operator, reward, success)
        if item is not None:
            evaluated.append(item)
            current_archive = archive_update(current_archive, [item])
            if reward > 0.0:
                parents[parent_index] = item
    return evaluated


def adaptive_local_search(
    seeds: Sequence[search.Individual],
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    rng: random.Random,
    budget: int,
    stats: Dict[str, Any],
    archive: Sequence[search.Individual],
    step_size_state: Optional[Dict[str, Any]] = None,
) -> List[search.Individual]:
    """Use UCB1 plus epsilon exploration to sample local-search operators."""
    selector = UCBSelector(OPERATOR_NAMES)
    evaluated: List[search.Individual] = []
    current_archive = list(archive)
    if not seeds or budget <= 0:
        return evaluated
    for _ in range(budget):
        operator, scores = selector.select(rng)
        parent = rng.choice(seeds)
        item = evaluate(problem, apply_operator(operator, parent.vector, lower, upper, rng,
                        step_size_state["scale"] if step_size_state is not None else 1.0), lower, upper, stats)
        reward, success = improvement_reward(item, parent, current_archive)
        update_step_size(step_size_state, operator, success)
        selector.update(operator, reward)
        record_operator_result(stats, operator, reward, success, scores)
        if item is not None:
            evaluated.append(item)
            current_archive = archive_update(current_archive, [item])
    stats["operator_selection_scores"] = {
        name: (None if math.isinf(value) else value)
        for name, value in selector.scores().items()
    }
    return evaluated


def _checkpoint_individual(item: search.Individual) -> Dict[str, Any]:
    return {"vector": item.vector, "fitness": [item.dv, item.mission_time,
                                               item.eq_constraint, item.ineq_constraint]}


def _restore_checkpoint_individual(data: Dict[str, Any], lower: Sequence[float],
                                   upper: Sequence[float]) -> search.Individual:
    vector, fitness = data["vector"], data["fitness"]
    if (not valid_vector(vector, lower, upper) or len(fitness) != 4
            or not all(isinstance(value, Real) and math.isfinite(value) for value in fitness)):
        raise ValueError("invalid individual in hybrid checkpoint")
    return search.Individual(list(vector), *fitness)


def _tuple_tree(value: Any) -> Any:
    return tuple(_tuple_tree(item) for item in value) if isinstance(value, list) else value


def _save_hybrid_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    """Replace a checkpoint atomically after it has been flushed to disk."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as out:
            temporary = out.name
            json.dump(state, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, str(path))
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _checkpoint_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    seed: int,
    evaluation_budget: int,
    population_size: int,
    local_search_frequency: int,
    local_search_budget: int,
    local_search_mode: str = "fixed",
    restarts: bool = False,
    stagnation_limit: int = 10,
    replacement_fraction: float = 0.3,
    elite_count: int = 2,
    initialization_mode: str = "random",
    cache_enabled: bool = False,
    cache_size: int = 10000,
    crossover_mode: str = "standard",
    step_size_mode: str = "fixed",
    diversity_selection: str = "crowding",
    checkpoint_path: Optional[Path] = None,
    checkpoint_every_generations: Optional[int] = None,
    resume_path: Optional[Path] = None,
) -> Tuple[List[search.Individual], Dict[str, Any]]:
    """Run NSGA-II plus sampled local search with a candidate-request budget."""
    rng = random.Random(seed)
    if local_search_mode not in ("fixed", "adaptive"):
        raise ValueError("local_search_mode must be fixed or adaptive")
    if restarts and (stagnation_limit < 1 or not 0 < replacement_fraction <= 1 or not 0 <= elite_count < population_size):
        raise ValueError("invalid restart settings")
    if checkpoint_every_generations is not None and checkpoint_every_generations < 1:
        raise ValueError("checkpoint interval must be positive")
    if checkpoint_every_generations is not None and checkpoint_path is None and resume_path is None:
        raise ValueError("checkpoint interval requires a checkpoint path")
    if step_size_mode not in ("fixed", "adaptive"):
        raise ValueError("step_size_mode must be fixed or adaptive")
    if crossover_mode not in ("standard", "route_aware"):
        raise ValueError("crossover_mode must be standard or route_aware")
    if diversity_selection not in ("crowding", "route_diverse"):
        raise ValueError("diversity_selection must be crowding or route_diverse")
    checkpoint_path = checkpoint_path or (resume_path if checkpoint_every_generations else None)
    source_root = Path(__file__).resolve().parents[1]
    metadata = {
        "format_version": 1, "algorithm": "budgeted_hybrid", "seed": seed,
        "evaluation_budget": evaluation_budget, "population_size": population_size,
        "local_search_frequency": local_search_frequency, "local_search_budget": local_search_budget,
        "local_search_mode": local_search_mode, "restarts": restarts,
        "stagnation_limit": stagnation_limit, "replacement_fraction": replacement_fraction,
        "elite_count": elite_count, "initialization_mode": initialization_mode,
        "cache_enabled": cache_enabled, "cache_size": cache_size,
        "crossover_mode": crossover_mode, "step_size_mode": step_size_mode,
        "diversity_selection": diversity_selection,
        "lower_bounds": list(lower), "upper_bounds": list(upper),
        "hybrid_sha256": _checkpoint_hash(Path(__file__)),
        "operators_sha256": _checkpoint_hash(source_root / "scripts" / "run_nsga2.py"),
        "evaluator_sha256": _checkpoint_hash(source_root / "src" / "trappist_tour" / "udp.py"),
        "cache_sha256": _checkpoint_hash(source_root / "scripts" / "fitness_cache.py"),
        "diagnostics_sha256": _checkpoint_hash(source_root / "scripts" / "search_progress.py"),
    }
    problem = FitnessCache(problem, enabled=cache_enabled, max_size=cache_size)
    step_size_state = new_step_size_state() if step_size_mode == "adaptive" else None
    stats: Dict[str, Any] = {
        "evaluations": 0,
        "failures": 0,
        "invalid_vectors": 0,
        "feasible_evaluations": 0,
        "local_search_evaluations": 0,
        "local_search_mode": local_search_mode,
        "operator_usage": {name: 0 for name in OPERATOR_NAMES},
        "operator_successes": {name: 0 for name in OPERATOR_NAMES},
        "operator_reward_sums": {name: 0.0 for name in OPERATOR_NAMES},
        "operator_history": [],
        "operator_selection_scores": {},
        "restarts": [],
    }
    population: List[search.Individual] = []
    archive: List[search.Individual] = []
    generation = 0
    stagnant = 0
    if resume_path is not None:
        try:
            with Path(resume_path).open(encoding="utf-8") as source:
                state = json.load(source)
            if state["metadata"] != metadata:
                raise ValueError("checkpoint settings, bounds, or source files do not match")
            stats = state["stats"]
            population = [_restore_checkpoint_individual(item, lower, upper) for item in state["population"]]
            archive = [_restore_checkpoint_individual(item, lower, upper) for item in state["archive"]]
            generation, stagnant = state["generation"], state["stagnant"]
            best_hv = state["best_hv"]
            best_violation = state["best_violation"] if state["best_violation"] is not None else math.inf
            ever_feasible = state["ever_feasible"]
            step_size_state = state["step_size_state"]
            rng.setstate(_tuple_tree(state["rng_state"]))
            cached = state["fitness_cache"]
            problem._requested, problem._calls = cached["requested"], cached["calls"]
            problem._hits, problem._failures = cached["hits"], cached["failures"]
            problem._started = time.perf_counter() - cached["elapsed_seconds"]
            for entry in cached["entries"]:
                key = tuple((pair[0], pair[1]) for pair in entry["key"])
                result_type = list if entry["result_type"] == "list" else tuple
                problem._entries[key] = (result_type, tuple(entry["values"]))
            if not 0 <= stats["evaluations"] <= evaluation_budget or generation < 0:
                raise ValueError("invalid progress in checkpoint")
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("Cannot resume hybrid checkpoint: {}".format(error)) from error
    else:
        initial = search.initial_candidates(problem.example(), lower, upper, min(population_size, evaluation_budget), rng, initialization_mode)
        for vector in initial:
            item = evaluate(problem, vector, lower, upper, stats)
            if item is not None:
                population.append(item)
                archive = archive_update(archive, [item])
        stats["initialization_mode"] = initialization_mode
        stats["initial_distinct_routes"] = search.distinct_route_count(population)
        best_hv = archive_hypervolume(archive)
        best_violation = min((constraint_violation(item) for item in population), default=math.inf)
        ever_feasible = any(item.feasible for item in population)

    def save_progress() -> None:
        if checkpoint_path is None:
            return
        state = {
            "metadata": metadata, "generation": generation, "stagnant": stagnant,
            "best_hv": best_hv, "best_violation": best_violation if math.isfinite(best_violation) else None,
            "ever_feasible": ever_feasible, "step_size_state": step_size_state,
            "population": [_checkpoint_individual(item) for item in population],
            "archive": [_checkpoint_individual(item) for item in archive],
            "stats": stats, "rng_state": rng.getstate(),
            "fitness_cache": {
                "requested": problem._requested, "calls": problem._calls,
                "hits": problem._hits, "failures": problem._failures,
                "elapsed_seconds": problem.stats()["elapsed_seconds"],
                "entries": [{"key": key, "result_type": result_type.__name__, "values": values}
                            for key, (result_type, values) in problem._entries.items()],
            },
        }
        _save_hybrid_checkpoint(Path(checkpoint_path), state)
    while stats["evaluations"] < evaluation_budget and len(population) >= 2:
        generation += 1
        search.rank_and_crowding(population)
        offspring: List[search.Individual] = []
        while len(offspring) < population_size and stats["evaluations"] < evaluation_budget:
            parents = (search.tournament(population, rng), search.tournament(population, rng))
            if crossover_mode == "standard":
                child_vector = search.crossover_and_mutate(*parents, lower, upper, rng)
            else:
                child_vector = search.crossover_and_mutate(*parents, lower, upper, rng, crossover_mode=crossover_mode)
            item = evaluate(problem, child_vector, lower, upper, stats)
            if item is not None:
                offspring.append(item)
        if offspring:
            population = select_population(population + offspring, population_size, diversity_selection=diversity_selection)
            archive = archive_update(archive, offspring)
        observed = list(offspring)
        if (
            generation % local_search_frequency == 0
            and stats["evaluations"] < evaluation_budget
            and local_search_budget > 0
        ):
            elites = search.rank_and_crowding(population)[0][:max(1, min(3, len(population)))]
            stats["_budget_start"] = stats["evaluations"]
            local_budget = min(local_search_budget, evaluation_budget - stats["evaluations"])
            if local_search_mode == "adaptive":
                local = adaptive_local_search(elites, problem, lower, upper, rng, local_budget, stats, archive, step_size_state=step_size_state)
            else:
                local = local_search(elites, problem, lower, upper, rng, local_budget, stats, archive, step_size_state=step_size_state)
            stats["local_search_evaluations"] += stats["evaluations"] - stats["_budget_start"]
            population = select_population(population + local, population_size, diversity_selection=diversity_selection)
            archive = archive_update(archive, local)
            observed.extend(local)
        if restarts:
            hv = archive_hypervolume(archive)
            violation = min((constraint_violation(item) for item in observed), default=math.inf)
            found_feasible = any(item.feasible for item in observed)
            improved = hv > best_hv or (not ever_feasible and (found_feasible or violation < best_violation))
            best_hv = max(best_hv, hv)
            best_violation = min(best_violation, violation)
            ever_feasible = ever_feasible or found_feasible
            stagnant = 0 if improved else stagnant + 1
            if stagnant >= stagnation_limit and stats["evaluations"] < evaluation_budget:
                reason = "no archive hypervolume improvement" if ever_feasible else "no archive or feasibility improvement"
                ranked = select_population(population, len(population), diversity_selection=diversity_selection)
                count = min(max(1, int(math.ceil(len(population) * replacement_fraction))),
                            max(0, len(population) - elite_count), evaluation_budget - stats["evaluations"])
                replacements = []
                for _ in range(count):
                    item = evaluate(problem, search.random_candidate(lower, upper, rng), lower, upper, stats)
                    if item is not None:
                        replacements.append(item)
                if count:
                    # Failed evaluations leave their original population slots intact.
                    population = ranked[:len(ranked) - len(replacements)] + replacements
                    archive = archive_update(archive, replacements)
                    best_hv = max(best_hv, archive_hypervolume(archive))
                    best_violation = min(best_violation, min((constraint_violation(item) for item in replacements), default=math.inf))
                    ever_feasible = ever_feasible or any(item.feasible for item in replacements)
                    event = {"generation": generation, "evaluation": stats["evaluations"],
                             "reason": reason,
                             "attempted": count, "replaced": len(replacements)}
                    stats["restarts"].append(event)
                    print("Restart at generation {} (evaluation {}): {}".format(generation, stats["evaluations"], event["reason"]))
                    stagnant = 0
        if not offspring and stats["evaluations"] < evaluation_budget:
            break
        if checkpoint_every_generations and generation % checkpoint_every_generations == 0:
            save_progress()

    # Keep the contract exact even if evaluator failures leave too few parents.
    while stats["evaluations"] < evaluation_budget:
        item = evaluate(problem, search.random_candidate(lower, upper, rng), lower, upper, stats)
        if item is not None:
            archive = archive_update(archive, [item])
    save_progress()
    stats.pop("_budget_start", None)
    if not stats["operator_selection_scores"]:
        stats["operator_selection_scores"] = {
            "swap": 0.125,
            "insertion": 0.125,
            "reversal": 0.125,
            "real_perturbation": 0.375,
            "combined": 0.25,
        }
    stats["archive_size"] = len(archive)
    if step_size_state is not None:
        stats["step_size_state"] = dict(step_size_state)
    stats.update(problem.stats())
    stats["requested_evaluations"] = stats["evaluations"]
    return archive, stats
