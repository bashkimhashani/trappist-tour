"""Run repeatable TRAPPIST Tour NSGA-II experiments and build a submission."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import tempfile
from datetime import datetime
from numbers import Real
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_nsga2 as search
from fitness_cache import FitnessCache, add_cache_arguments
from run_metadata import reproducibility_metadata


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (2500.0, 4000.0)
VECTOR_LENGTH = search.REAL_VARIABLES + search.PLANETS


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1, help="number of runs (default: 1)")
    parser.add_argument("--seed", type=int, default=0, help="first seed (default: 0)")
    parser.add_argument(
        "--seeds", type=str, help="comma-separated seeds; overrides --runs and --seed"
    )
    parser.add_argument("--population-size", type=int, default=12, help="NSGA-II population size")
    parser.add_argument("--generations", type=int, default=5, help="offspring generations")
    parser.add_argument(
        "--initialization-mode", choices=search.INITIALIZATION_MODES, default="random",
        help="initial population strategy (example_neighborhood samples trajectories close to the example)",
    )
    parser.add_argument("--prioritize-scoring", action="store_true",
                        help="rank scoring-eligible trajectories ahead of other candidates")
    parser.add_argument("--crossover-mode", choices=("standard", "route_aware"), default="standard")
    parser.add_argument("--diversity-selection", choices=("crowding", "route_diverse"), default="crowding")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint file to write")
    parser.add_argument("--checkpoint-every-generations", type=int, help="save every N completed generations")
    parser.add_argument("--checkpoint-every-evaluations", type=int, help="save after N additional evaluations, at a generation boundary")
    parser.add_argument("--resume", type=Path, help="resume a single run from a checkpoint")
    add_cache_arguments(parser)
    parser.add_argument(
        "--output-name", type=str, help="folder name below results/experiments/"
    )
    args = parser.parse_args()
    if args.runs < 1 or args.population_size < 2 or args.generations < 0:
        parser.error("--runs must be positive, --population-size >= 2, --generations >= 0")
    if args.seeds is not None:
        try:
            seeds = [int(part.strip()) for part in args.seeds.split(",")]
        except ValueError:
            parser.error("--seeds must be comma-separated integers")
        if not seeds or len(set(seeds)) != len(seeds):
            parser.error("--seeds must contain distinct integers")
        args.seed_list = seeds
    else:
        args.seed_list = list(range(args.seed, args.seed + args.runs))
    intervals = (args.checkpoint_every_generations, args.checkpoint_every_evaluations)
    if any(value is not None and value < 1 for value in intervals):
        parser.error("checkpoint intervals must be positive")
    if any(value is not None for value in intervals) and not (args.checkpoint or args.resume):
        parser.error("checkpoint intervals require --checkpoint or --resume")
    if args.checkpoint and not any(value is not None for value in intervals):
        parser.error("--checkpoint requires a checkpoint interval")
    if (args.checkpoint or args.resume) and len(args.seed_list) != 1:
        parser.error("checkpointing and resuming require exactly one seed")
    if args.output_name and (
        args.output_name in (".", "..")
        or not all(char.isalnum() or char in "-_" for char in args.output_name)
    ):
        parser.error("--output-name may contain only letters, numbers, - and _")
    return args


def checked_vector(
    vector: Any, lower: Sequence[float], upper: Sequence[float]
) -> Optional[List[float]]:
    """Check the original 27-real/7-planet encoding before evaluation or saving."""
    if not isinstance(vector, (list, tuple)) or len(vector) != VECTOR_LENGTH:
        return None
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in vector):
        return None
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        return None
    if any(
        not lower[index] <= value <= upper[index]
        for index, value in enumerate(values[: search.REAL_VARIABLES])
    ):
        return None
    if sorted(values[search.REAL_VARIABLES :]) != list(range(search.PLANETS)):
        return None
    return values


def checked_fitness(result: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(result, (list, tuple)) or len(result) != 4:
        return None
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in result):
        return None
    values = tuple(float(value) for value in result)
    return values if all(math.isfinite(value) for value in values) else None


def eligible(individual: search.Individual) -> bool:
    return (
        individual.feasible
        and individual.dv < REFERENCE[0]
        and individual.mission_time < REFERENCE[1]
    )


def rank_population(population: List[search.Individual], prioritize_scoring: bool) -> List[List[search.Individual]]:
    if not prioritize_scoring:
        return search.rank_and_crowding(population)

    scoring, other = [], []
    for item in population:
        (scoring if eligible(item) else other).append(item)
    if not scoring or not other:
        return search.rank_and_crowding(population)

    scoring_fronts = search.rank_and_crowding(scoring)
    other_fronts = search.rank_and_crowding(other)
    for item in other:
        item.rank += len(scoring_fronts)
    return scoring_fronts + other_fronts


def evaluate(
    problem: Any,
    vector: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    stats: Dict[str, int],
    feasible: List[search.Individual],
) -> Optional[search.Individual]:
    stats["candidate_count"] += 1
    values = checked_vector(vector, lower, upper)
    if values is None:
        stats["failure_count"] += 1
        stats["invalid_vector_count"] += 1
        return None
    stats["evaluation_count"] += 1
    try:
        raw = problem.fitness(values)
    except Exception:
        stats["failure_count"] += 1
        return None
    fitness = checked_fitness(raw)
    if fitness is None:
        stats["failure_count"] += 1
        return None
    individual = search.Individual(values, *fitness)
    if eligible(individual):
        feasible.append(individual)
    return individual


def pareto(candidates: Sequence[search.Individual]) -> List[search.Individual]:
    """Deduplicate objective pairs and retain the two-objective minimization front."""
    unique: Dict[Tuple[float, float], search.Individual] = {}
    for candidate in candidates:
        unique.setdefault(candidate.objectives, candidate)
    front: List[search.Individual] = []
    best_time = math.inf
    for candidate in sorted(unique.values(), key=lambda item: item.objectives):
        if candidate.mission_time < best_time:
            front.append(candidate)
            best_time = candidate.mission_time
    return front


def hypervolume(front: Sequence[search.Individual], pygmo: Any) -> float:
    if not front:
        return 0.0
    if pygmo is not None:
        return float(pygmo.hypervolume([item.objectives for item in front]).compute(REFERENCE))
    # Exact two-dimensional union of rectangles up to the reference point.
    area = 0.0
    previous_time = REFERENCE[1]
    for item in front:
        area += (REFERENCE[0] - item.dv) * (previous_time - item.mission_time)
        previous_time = item.mission_time
    return area


def run_once(
    problem: Any,
    lower: Sequence[float],
    upper: Sequence[float],
    seed: int,
    population_size: int,
    generations: int,
    checkpoint: Optional[Path] = None,
    every_generations: Optional[int] = None,
    every_evaluations: Optional[int] = None,
    resume: Optional[Path] = None,
    fitness_problem: Optional[Any] = None,
    crossover_mode: str = "standard",
    diversity_selection: str = "crowding",
    initialization_mode: str = "random",
    prioritize_scoring: bool = False,
) -> Tuple[List[search.Individual], Dict[str, int]]:
    """Use the existing NSGA-II operators, retaining every eligible evaluation."""
    rng = random.Random(seed)
    evaluator = fitness_problem if fitness_problem is not None else problem
    stats = {
        "candidate_count": 0,
        "evaluation_count": 0,
        "failure_count": 0,
        "invalid_vector_count": 0,
    }
    feasible: List[search.Individual] = []
    metadata = checkpoint_metadata(
        seed, population_size, lower, upper, crossover_mode, diversity_selection, initialization_mode, prioritize_scoring,
    )
    completed = 0
    if resume is not None:
        try:
            with resume.open(encoding="utf-8") as source:
                state = json.load(source)
            if state["metadata"] != metadata:
                raise ValueError("algorithm, seed, population size, or problem settings differ")
            completed = state["generation"]
            if not isinstance(completed, int) or completed < 0 or completed > generations:
                raise ValueError("checkpoint generation exceeds requested generations or is invalid")
            population = [restore_individual(item, lower, upper) for item in state["population"]]
            feasible = [restore_individual(item, lower, upper) for item in state["feasible"]]
            stats = state["stats"]
            rng.setstate(tuple_tree(state["rng_state"]))
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            raise ValueError("Cannot resume checkpoint: {}".format(error)) from error
    else:
        vectors = search.initial_candidates(problem.example(), lower, upper, population_size, rng, initialization_mode)
        population = [
            item for vector in vectors
            if (item := evaluate(evaluator, vector, lower, upper, stats, feasible)) is not None
        ]
    last_saved_evaluations = stats["evaluation_count"] if resume is not None else 0
    for generation in range(completed + 1, generations + 1):
        if len(population) < 2:
            break
        rank_population(population, prioritize_scoring)
        offspring: List[search.Individual] = []
        attempts = 0
        while len(offspring) < population_size and attempts < population_size * 20:
            attempts += 1
            first = search.tournament(population, rng)
            second = search.tournament(population, rng)
            if crossover_mode == "standard":
                child = search.crossover_and_mutate(first, second, lower, upper, rng)
            else:
                child = search.crossover_and_mutate(first, second, lower, upper, rng, crossover_mode=crossover_mode)
            item = evaluate(evaluator, child, lower, upper, stats, feasible)
            if item is not None:
                offspring.append(item)
        if not offspring:
            break
        fronts = rank_population(population + offspring, prioritize_scoring)
        next_population: List[search.Individual] = []
        for front in fronts:
            if len(next_population) + len(front) <= population_size:
                next_population.extend(front)
            else:
                next_population.extend(search.select_partial_front(
                    front, population_size - len(next_population), next_population, diversity_selection))
                break
        population = next_population
        if checkpoint is not None and (
            (every_generations is not None and generation % every_generations == 0)
            or (every_evaluations is not None and stats["evaluation_count"] - last_saved_evaluations >= every_evaluations)
        ):
            save_checkpoint(checkpoint, metadata, generation, population, feasible, stats, rng)
            last_saved_evaluations = stats["evaluation_count"]
    stats["feasible_solution_count"] = len(feasible)
    return feasible, stats


def checkpoint_metadata(seed: int, population_size: int, lower: Sequence[float], upper: Sequence[float],
                        crossover_mode: str = "standard", diversity_selection: str = "crowding",
                        initialization_mode: str = "random", prioritize_scoring: bool = False) -> Dict[str, Any]:
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "format_version": 1, "algorithm": "run_experiments_nsga2", "seed": seed,
        "population_size": population_size, "reference": list(REFERENCE),
        "crossover_mode": crossover_mode, "diversity_selection": diversity_selection,
        "initialization_mode": initialization_mode, "prioritize_scoring": prioritize_scoring,
        "lower_bounds": list(lower), "upper_bounds": list(upper),
        "evaluator_sha256": digest(ROOT / "src" / "trappist_tour" / "udp.py"),
        "operators_sha256": digest(ROOT / "scripts" / "run_nsga2.py"),
        "runner_sha256": digest(Path(__file__)),
    }


def individual_state(item: search.Individual) -> Dict[str, Any]:
    return {"vector": item.vector, "fitness": [item.dv, item.mission_time, item.eq_constraint, item.ineq_constraint]}


def restore_individual(data: Dict[str, Any], lower: Sequence[float], upper: Sequence[float]) -> search.Individual:
    vector = checked_vector(data["vector"], lower, upper)
    fitness = checked_fitness(data["fitness"])
    if vector is None or fitness is None:
        raise ValueError("invalid individual in checkpoint")
    return search.Individual(vector, *fitness)


def tuple_tree(value: Any) -> Any:
    return tuple(tuple_tree(item) for item in value) if isinstance(value, list) else value


def save_checkpoint(path: Path, metadata: Dict[str, Any], generation: int, population: List[search.Individual], feasible: List[search.Individual], stats: Dict[str, int], rng: random.Random) -> None:
    state = {"metadata": metadata, "generation": generation, "population": [individual_state(item) for item in population],
             "archive": [individual_state(item) for item in pareto(feasible)],
             "feasible": [individual_state(item) for item in feasible], "stats": stats,
             "rng_state": rng.getstate(), "adaptive_operator_statistics": None}
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as destination:
            temporary = destination.name
            json.dump(state, destination, allow_nan=False)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, str(path))
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def spread(front: Sequence[search.Individual]) -> List[search.Individual]:
    """Keep endpoints, then repeatedly add the farthest normalized objective point."""
    if len(front) <= search.MAX_SUBMISSIONS:
        return list(front)
    chosen = {0, len(front) - 1}
    while len(chosen) < search.MAX_SUBMISSIONS:
        def distance(index: int) -> float:
            point = front[index]
            return min(
                math.hypot(
                    (point.dv - front[other].dv) / REFERENCE[0],
                    (point.mission_time - front[other].mission_time) / REFERENCE[1],
                )
                for other in chosen
            )
        chosen.add(max((index for index in range(len(front)) if index not in chosen), key=distance))
    return [front[index] for index in sorted(chosen)]


def record(item: search.Individual) -> Dict[str, Any]:
    return {"decisionVector": item.vector, "dv": item.dv, "mission_time": item.mission_time}


def write_plot(front: Sequence[search.Individual], path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    figure, axis = plt.subplots()
    if front:
        axis.plot([item.dv for item in front], [item.mission_time for item in front], "o-", label="Pareto front")
    axis.scatter(*REFERENCE, marker="x", color="red", s=80, label="Reference (2500, 4000)")
    axis.set_xlabel("Delta V (m/s)")
    axis.set_ylabel("Mission time (days)")
    axis.set_title("TRAPPIST Tour combined Pareto front")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(str(path), dpi=150)
    plt.close(figure)


def verify_submission(
    path: Path, problem: Any, lower: Sequence[float], upper: Sequence[float]
) -> int:
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise ValueError("Invalid submission wrapper")
    entry = payload[0]
    if set(entry) != {"decisionVector", "problem", "challenge"} or (
        entry["problem"] != "trappist-tour"
        or entry["challenge"] != "spoc-trappist-tour"
    ):
        raise ValueError("Invalid submission identifiers")
    vectors = entry["decisionVector"]
    if not isinstance(vectors, list) or len(vectors) > search.MAX_SUBMISSIONS:
        raise ValueError("Invalid submission vector list")
    for vector in vectors:
        values = checked_vector(vector, lower, upper)
        if values is None:
            raise ValueError("Invalid decision vector in submission")
        try:
            fitness = checked_fitness(problem.fitness(values))
        except Exception as error:
            raise ValueError("Submission reevaluation failed") from error
        if fitness is None or not eligible(search.Individual(values, *fitness)):
            raise ValueError("Submission contains an infeasible or out-of-limit vector")
    return len(vectors)


def main() -> None:
    args = arguments()
    problem = search.udp_module.udp
    lower, upper = problem.get_bounds()
    if len(lower) != VECTOR_LENGTH or len(upper) != VECTOR_LENGTH:
        raise ValueError("Evaluator bounds must have 27 continuous and 7 planet entries")
    try:
        import pygmo
    except ImportError:
        pygmo = None

    name = args.output_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = ROOT / "results" / "experiments" / name
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "optimizer": "existing NSGA-II operators from scripts/run_nsga2.py",
        "seeds": args.seed_list,
        "population_size": args.population_size,
        "generations": args.generations,
        "initialization_mode": args.initialization_mode,
        "prioritize_scoring": args.prioritize_scoring,
        "crossover_mode": args.crossover_mode,
        "diversity_selection": args.diversity_selection,
        "reproducibility": reproducibility_metadata(),
        "cache_enabled": args.fitness_cache,
        "cache_size": args.fitness_cache_size,
        "reference_point": list(REFERENCE),
    }
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    combined: List[search.Individual] = []
    runs = []
    for index, seed in enumerate(args.seed_list, 1):
        evaluator = FitnessCache(problem, enabled=args.fitness_cache, max_size=args.fitness_cache_size)
        try:
            feasible, stats = run_once(
                problem, lower, upper, seed, args.population_size, args.generations,
                args.checkpoint or (args.resume if (args.checkpoint_every_generations or args.checkpoint_every_evaluations) else None),
                args.checkpoint_every_generations, args.checkpoint_every_evaluations, args.resume,
                fitness_problem=evaluator, crossover_mode=args.crossover_mode,
                diversity_selection=args.diversity_selection, initialization_mode=args.initialization_mode,
                prioritize_scoring=args.prioritize_scoring,
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        combined.extend(feasible)
        run_front = pareto(feasible)
        cache_stats = evaluator.stats()
        run_info = {
            "seed": seed,
            "settings": {"population_size": args.population_size, "generations": args.generations},
            **stats,
            "fitness_cache_segment": cache_stats,
            "hypervolume": hypervolume(run_front, pygmo),
        }
        runs.append(run_info)
        (output_dir / "run_{:03d}.json".format(index)).write_text(
            json.dumps({"summary": run_info, "feasible_solutions": [record(item) for item in feasible]}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print("Run {} seed {}: {} evaluations, {} failures, {} feasible".format(
            index, seed, stats["evaluation_count"], stats["failure_count"], len(feasible)
        ))
        print("Evaluation statistics for this segment: {}".format(json.dumps(cache_stats)))

    front = pareto(combined)
    with (output_dir / "combined_front.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["dv_m_per_s", "mission_time_days", "decision_vector_json"])
        for item in front:
            writer.writerow([item.dv, item.mission_time, json.dumps(item.vector, allow_nan=False)])
    write_plot(front, output_dir / "pareto_front.png")

    selected = spread(front)
    submission_path = output_dir / "submission.json"
    submission_path.write_text(
        json.dumps([{
            "decisionVector": [item.vector for item in selected],
            "problem": "trappist-tour",
            "challenge": "spoc-trappist-tour",
        }], indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    verified = verify_submission(submission_path, problem, lower, upper)
    median_hypervolume = median(run["hypervolume"] for run in runs)
    summary = {
        "settings": settings,
        "runs": runs,
        "hypervolume_method": "pygmo" if pygmo is not None else "exact 2D fallback",
        "median_run_hypervolume": median_hypervolume,
        "combined_feasible_solution_count": len(combined),
        "combined_front_size": len(front),
        "combined_hypervolume": hypervolume(front, pygmo),
        "submission_count": verified,
        "submission_selection": (
            "All front points" if len(front) <= search.MAX_SUBMISSIONS else
            "Both Delta V endpoints, then farthest points in objective space normalized by the reference point"
        ),
        "submission_verification_evaluations": verified,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Median hypervolume across runs {:.3f}".format(median_hypervolume))
    print("Saved {} front points and {} verified submission vectors in {}".format(
        len(front), verified, output_dir
    ))


if __name__ == "__main__":
    main()
