"""Compare the existing NSGA-II operators with a budget-matched random search."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from datetime import datetime
from numbers import Real
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_nsga2 as search
import hybrid_nsga2 as hybrid
import search_progress
from fitness_cache import FitnessCache, add_cache_arguments
from run_metadata import reproducibility_metadata


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (2500.0, 4000.0)
VECTOR_LENGTH = search.REAL_VARIABLES + search.PLANETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", help="comma-separated seeds; overrides --runs and --seed")
    parser.add_argument("--evaluation-budget", type=int, default=60)
    parser.add_argument("--population-size", type=int, default=12)
    parser.add_argument("--initialization-mode", choices=search.INITIALIZATION_MODES, default="random")
    parser.add_argument("--crossover-mode", choices=("standard", "route_aware"), default="standard")
    parser.add_argument("--diversity-selection", choices=("crowding", "route_diverse"), default="crowding")
    parser.add_argument(
        "--algorithm",
        choices=("nsga2", "hybrid", "both", "random_search"),
        default="both",
        help="algorithm to run; both compares baseline NSGA-II and hybrid",
    )
    parser.add_argument("--local-search-frequency", type=int, default=2)
    parser.add_argument("--local-search-budget", type=int, default=8)
    parser.add_argument("--local-search-mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--local-step-mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--checkpoint", help="hybrid checkpoint file (single hybrid run)")
    parser.add_argument("--checkpoint-every-generations", type=int, default=1)
    parser.add_argument("--resume", help="resume a hybrid checkpoint (single hybrid run)")
    parser.add_argument("--restarts", action="store_true", help="enable stagnation restarts for the hybrid")
    parser.add_argument("--stagnation-limit", type=int, default=10)
    parser.add_argument("--replacement-fraction", type=float, default=0.3)
    parser.add_argument("--restart-elites", type=int, default=2)
    parser.add_argument("--output-name", help="folder name below results/algorithm_comparison/")
    add_cache_arguments(parser)
    args = parser.parse_args()
    if (
        args.runs < 1
        or args.evaluation_budget < 2
        or args.population_size < 2
        or args.local_search_frequency < 1
        or args.local_search_budget < 0
        or args.stagnation_limit < 1
        or args.checkpoint_every_generations < 1
        or not 0 < args.replacement_fraction <= 1
        or (args.restarts and not 0 <= args.restart_elites < args.population_size)
    ):
        parser.error("runs and population must be positive; evaluation budget >= 2; local-search frequency >= 1; local-search budget >= 0")
    if args.seeds is not None:
        try:
            args.seed_list = [int(part.strip()) for part in args.seeds.split(",")]
        except ValueError:
            parser.error("--seeds must be comma-separated integers")
        if not args.seed_list or len(set(args.seed_list)) != len(args.seed_list):
            parser.error("--seeds must contain distinct integers")
    else:
        args.seed_list = list(range(args.seed, args.seed + args.runs))
    if args.output_name and (
        args.output_name in (".", "..")
        or not all(char.isalnum() or char in "-_" for char in args.output_name)
    ):
        parser.error("--output-name may contain only letters, numbers, - and _")
    if args.algorithm == "random_search" and args.initialization_mode != "random":
        parser.error("--initialization-mode applies to population optimizers, not random_search")
    if (args.checkpoint or args.resume) and (args.algorithm != "hybrid" or len(args.seed_list) != 1):
        parser.error("--checkpoint and --resume require --algorithm hybrid and one seed")
    return args


def valid_vector(vector: Any, lower: Sequence[float], upper: Sequence[float]) -> bool:
    if not isinstance(vector, (list, tuple)) or len(vector) != VECTOR_LENGTH:
        return False
    if not all(isinstance(value, Real) and not isinstance(value, bool) for value in vector):
        return False
    values = [float(value) for value in vector]
    return (
        all(math.isfinite(value) for value in values)
        and all(lower[i] <= values[i] <= upper[i] for i in range(search.REAL_VARIABLES))
        and sorted(values[search.REAL_VARIABLES:]) == list(range(search.PLANETS))
    )


def evaluate(problem: Any, vector: Any, lower: Sequence[float], upper: Sequence[float], stats: Dict[str, int]) -> Optional[search.Individual]:
    """Count exactly one evaluator attempt, retaining the project's constraints."""
    stats["evaluations"] += 1
    if not valid_vector(vector, lower, upper):
        stats["invalid_vectors"] += 1
        search_progress.record_evaluation(stats, None, problem)
        return None
    try:
        result = problem.fitness(vector)
        if not isinstance(result, (list, tuple)) or len(result) != 4:
            raise ValueError("evaluator returned an unexpected result")
        values = [float(value) for value in result]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("evaluator returned a non-finite result")
    except Exception:
        stats["failures"] += 1
        search_progress.record_evaluation(stats, None, problem)
        return None
    item = search.Individual([float(value) for value in vector], *values)
    if item.feasible and item.dv < REFERENCE[0] and item.mission_time < REFERENCE[1]:
        stats["feasible_evaluations"] += 1
    search_progress.record_evaluation(stats, item, problem)
    return item


def eligible(item: search.Individual) -> bool:
    return item.feasible and item.dv < REFERENCE[0] and item.mission_time < REFERENCE[1]


def random_run(problem: Any, lower: Sequence[float], upper: Sequence[float], seed: int, budget: int, cache_enabled: bool = False, cache_size: int = 10000) -> Tuple[List[search.Individual], Dict[str, Any]]:
    problem = FitnessCache(problem, enabled=cache_enabled, max_size=cache_size)
    rng = random.Random(seed)
    stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0}
    feasible = []
    vectors = [problem.example()]
    vectors.extend(search.random_candidate(lower, upper, rng) for _ in range(budget - 1))
    for vector in vectors:
        item = evaluate(problem, vector, lower, upper, stats)
        if item is not None and eligible(item):
            feasible.append(item)
    stats.update(problem.stats())
    stats["requested_evaluations"] = stats["evaluations"]
    return feasible, stats


def baseline_run(problem: Any, lower: Sequence[float], upper: Sequence[float], seed: int, budget: int, population_size: int, initialization_mode: str = "random", cache_enabled: bool = False, cache_size: int = 10000, crossover_mode: str = "standard", diversity_selection: str = "crowding") -> Tuple[List[search.Individual], Dict[str, Any]]:
    feasible, stats = nsga2_run(problem, lower, upper, seed, budget, population_size, initialization_mode, cache_enabled, cache_size, crossover_mode, diversity_selection)
    stats.setdefault("local_search_evaluations", 0)
    return feasible, stats


def nsga2_run(problem: Any, lower: Sequence[float], upper: Sequence[float], seed: int, budget: int, population_size: int, initialization_mode: str = "random", cache_enabled: bool = False, cache_size: int = 10000, crossover_mode: str = "standard", diversity_selection: str = "crowding") -> Tuple[List[search.Individual], Dict[str, Any]]:
    """Run the existing NSGA-II operators until the exact budget is exhausted."""
    rng = random.Random(seed)
    problem = FitnessCache(problem, enabled=cache_enabled, max_size=cache_size)
    stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0}
    feasible = []
    population = []
    initial = search.initial_candidates(problem.example(), lower, upper, min(population_size, budget), rng, initialization_mode)
    for vector in initial:
        item = evaluate(problem, vector, lower, upper, stats)
        if item is not None:
            if eligible(item):
                feasible.append(item)
            population.append(item)

    stats["initialization_mode"] = initialization_mode
    stats["initial_distinct_routes"] = search.distinct_route_count(population)

    while stats["evaluations"] < budget and len(population) >= 2:
        search.rank_and_crowding(population)
        offspring = []
        while len(offspring) < population_size and stats["evaluations"] < budget:
            first = search.tournament(population, rng)
            second = search.tournament(population, rng)
            if crossover_mode == "standard":
                vector = search.crossover_and_mutate(first, second, lower, upper, rng)
            else:
                vector = search.crossover_and_mutate(first, second, lower, upper, rng, crossover_mode=crossover_mode)
            item = evaluate(problem, vector, lower, upper, stats)
            if item is not None:
                if eligible(item):
                    feasible.append(item)
                offspring.append(item)
        if not offspring:
            break
        fronts = search.rank_and_crowding(population + offspring)
        population = []
        for front in fronts:
            if len(population) + len(front) <= population_size:
                population.extend(front)
            else:
                if diversity_selection == "crowding":
                    front.sort(key=lambda item: item.crowding, reverse=True)
                    population.extend(front[: population_size - len(population)])
                else:
                    population.extend(search.select_partial_front(front, population_size - len(population), population, diversity_selection))
                break

    # A malformed evaluator result should not give NSGA-II a smaller budget.
    # These calls are recorded as recovery samples and use the same encoding.
    while stats["evaluations"] < budget:
        item = evaluate(problem, search.random_candidate(lower, upper, rng), lower, upper, stats)
        if item is not None and eligible(item):
            feasible.append(item)
    stats.update(problem.stats())
    stats["requested_evaluations"] = stats["evaluations"]
    return feasible, stats


def nondominated(points: Sequence[search.Individual]) -> List[search.Individual]:
    unique = {}
    for point in points:
        unique.setdefault(point.objectives, point)
    ordered = sorted(unique.values(), key=lambda point: (point.dv, point.mission_time))
    front = []
    best_time = math.inf
    for point in ordered:
        if point.mission_time < best_time:
            front.append(point)
            best_time = point.mission_time
    return front


def hypervolume(front: Sequence[search.Individual]) -> float:
    area = 0.0
    previous_time = REFERENCE[1]
    for point in nondominated(front):
        area += (REFERENCE[0] - point.dv) * (previous_time - point.mission_time)
        previous_time = point.mission_time
    return area


def solution_record(item: search.Individual, algorithm: str, seed: int) -> Dict[str, Any]:
    return {"algorithm": algorithm, "seed": seed, "decisionVector": item.vector, "dv": item.dv, "mission_time": item.mission_time}


def paired_differences(runs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_seed = {}
    for row in runs:
        by_seed.setdefault(row["seed"], {})[row["algorithm"]] = row
    result = []
    for seed, algorithms in sorted(by_seed.items()):
        if "nsga2" in algorithms and "hybrid" in algorithms:
            result.append({"seed": seed,
                           "hypervolume_difference": algorithms["hybrid"]["hypervolume"] - algorithms["nsga2"]["hypervolume"],
                           "constraint_feasible_difference": algorithms["hybrid"]["constraint_feasible_evaluations"] - algorithms["nsga2"]["constraint_feasible_evaluations"],
                           "scoring_eligible_difference": algorithms["hybrid"]["feasible_evaluations"] - algorithms["nsga2"]["feasible_evaluations"]})
    return result


def write_plots(runs: Sequence[Dict[str, Any]], front: Sequence[search.Individual], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    algorithms = sorted(set(row["algorithm"] for row in runs))
    colors = {"random_search": "tab:orange", "nsga2": "tab:blue", "hybrid": "tab:green"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title, ylabel in zip(axes, ["hypervolume", "feasible_evaluations"], ["Hypervolume", "Scoring-eligible evaluations"], ["HV (reference [2500, 4000])", "count"]):
        for algorithm in algorithms:
            values = [row[metric] for row in runs if row["algorithm"] == algorithm]
            axis.plot(range(1, len(values) + 1), values, "o-", label=algorithm, color=colors[algorithm])
        axis.set_title(title)
        axis.set_xlabel("run")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(str(output_dir / "comparison_metrics.png"), dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4))
    if front:
        axis.plot([point.dv for point in front], [point.mission_time for point in front], "o-")
    axis.scatter(*REFERENCE, marker="x", color="red", label="reference")
    axis.set(xlabel="Delta V (m/s)", ylabel="Mission time (days)", title="Combined nondominated set")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(str(output_dir / "combined_front.png"), dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, field, label in zip(axes, ("requested_evaluations", "evaluator_calls"), ("candidate requests", "actual evaluator calls")):
        for row in runs:
            history = row.get("progress", [])
            if history:
                axis.step([point[field] for point in history], [point["hypervolume"] for point in history],
                          where="post", color=colors[row["algorithm"]], alpha=0.6,
                          label="{} seed {}".format(row["algorithm"], row["seed"]))
        axis.set(xlabel=label, ylabel="hypervolume", title="Hypervolume vs " + label)
        axis.grid(True, alpha=0.3)
    axes[0].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(str(output_dir / "hypervolume_progress.png"), dpi=150)
    plt.close(figure)


def write_operator_plot(history: Sequence[Dict[str, Any]], path: Path) -> None:
    """Plot cumulative operator choices and reward estimates for one run."""
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    operators = sorted({entry["operator"] for entry in history})
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    counts = {operator: 0 for operator in operators}
    rewards = {operator: 0.0 for operator in operators}
    usages = {operator: 0 for operator in operators}
    x_values = []
    count_series = {operator: [] for operator in operators}
    reward_series = {operator: [] for operator in operators}
    for entry in history:
        operator = entry["operator"]
        counts[operator] += 1
        rewards[operator] += entry["reward"]
        usages[operator] += 1
        x_values.append(entry["evaluation"])
        for name in operators:
            count_series[name].append(counts[name])
            reward_series[name].append(rewards[name] / usages[name] if usages[name] else 0.0)
    for operator in operators:
        axes[0].plot(x_values, count_series[operator], label=operator)
        axes[1].plot(x_values, reward_series[operator], label=operator)
    axes[0].set_ylabel("cumulative selections")
    axes[1].set_ylabel("mean reward")
    axes[1].set_xlabel("evaluator call")
    axes[0].set_title("Local-search operator adaptation")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=3)
    figure.tight_layout()
    figure.savefig(str(path), dpi=150)
    plt.close(figure)


def write_report(runs: Sequence[Dict[str, Any]], settings: Dict[str, Any], front: Sequence[search.Individual], output_dir: Path) -> None:
    lines = ["# NSGA-II algorithm comparison", "", "## Settings", "", "```json", json.dumps(settings, indent=2), "```", "", "## Results", "", "Constraint feasible means both constraints are satisfied. Scoring eligible additionally means both objectives are below the reference point.", "", "| Algorithm | Seed | Initial routes | Requests | Evaluator calls | Cache hits | Failures | Elapsed (s) | Constraint feasible | Scoring eligible | Front size | Front routes | DV spread | Time spread | Hypervolume |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in runs:
        lines.append("| {algorithm} | {seed} | {initial_distinct_routes} | {requested_evaluations} | {evaluator_calls} | {cache_hits} | {evaluator_failures} | {elapsed_seconds:.3f} | {constraint_feasible_evaluations} | {feasible_evaluations} | {front_size} | {front_distinct_routes} | {dv_spread:.3f} | {time_spread:.3f} | {hypervolume:.3f} |".format(**row))
    lines.extend(["", "| Algorithm | Mean HV | Median HV | Min HV | Max HV | Median constraint feasible | Median scoring eligible |", "|---|---:|---:|---:|---:|---:|---:|"])
    for algorithm in sorted(set(row["algorithm"] for row in runs)):
        rows = [row for row in runs if row["algorithm"] == algorithm]
        values = [row["hypervolume"] for row in rows]
        lines.append("| {} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.1f} | {:.1f} |".format(algorithm, mean(values), median(values), min(values), max(values), median(row["constraint_feasible_evaluations"] for row in rows), median(row["feasible_evaluations"] for row in rows)))
    pairs = paired_differences(runs)
    if pairs:
        lines.extend(["", "## Paired differences (hybrid minus NSGA-II)", "", "| Seed | Hypervolume difference | Constraint feasible difference | Scoring eligible difference |", "|---:|---:|---:|---:|"])
        for pair in pairs:
            lines.append("| {seed} | {hypervolume_difference:.3f} | {constraint_feasible_difference} | {scoring_eligible_difference} |".format(**pair))
    lines.extend(["", "Progress is saved in `progress.csv` and `hypervolume_progress.png`; each point reflects all eligible candidates observed by that request. The hybrid's final archive is capped at 100 vectors, so its final hypervolume can differ from the progress curve if the cap is reached. Front spread is the range in each objective; front routes count distinct sequences among retained objective points. Progress route counts include all successful evaluations."])
    lines.extend(["", "Combined nondominated points: **{}**".format(len(front)), "", "## Limitations", "", "- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, initialization mode, and total evaluation budget.", "- Route diversity is limited to 7! = 5040 unique planet orders and does not ensure constraint feasibility or better objectives.", "- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.", "- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.", ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    problem = search.udp_module.udp
    lower, upper = problem.get_bounds()
    if len(lower) != VECTOR_LENGTH or len(upper) != VECTOR_LENGTH:
        raise ValueError("Evaluator bounds must contain 27 continuous and 7 planet entries")
    provenance = reproducibility_metadata()
    name = args.output_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = ROOT / "results" / "algorithm_comparison" / name
    output_dir.mkdir(parents=True, exist_ok=False)
    algorithms = ["nsga2", "hybrid"] if args.algorithm == "both" else [args.algorithm]
    settings = {"algorithms": algorithms, "seeds": args.seed_list, "evaluation_budget": args.evaluation_budget, "population_size": args.population_size, "initialization_mode": args.initialization_mode, "local_search_frequency": args.local_search_frequency, "local_search_budget": args.local_search_budget, "local_search_mode": args.local_search_mode, "restarts": args.restarts, "stagnation_limit": args.stagnation_limit, "replacement_fraction": args.replacement_fraction, "restart_elites": args.restart_elites, "reference_point": list(REFERENCE), "encoding": "27 continuous values followed by a permutation of planet IDs 0-6"}
    settings.update({"fitness_cache": args.fitness_cache, "fitness_cache_size": args.fitness_cache_size})
    settings.update({"crossover_mode": args.crossover_mode, "local_step_mode": args.local_step_mode, "diversity_selection": args.diversity_selection,
                     "checkpoint": args.checkpoint, "checkpoint_every_generations": args.checkpoint_every_generations,
                     "resume": args.resume, "reproducibility": provenance})
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    runs = []
    all_solutions = []
    for run_index, seed in enumerate(args.seed_list, 1):
        for algorithm in algorithms:
            if algorithm == "random_search":
                feasible, stats = random_run(problem, lower, upper, seed, args.evaluation_budget, args.fitness_cache, args.fitness_cache_size)
            elif algorithm == "nsga2":
                feasible, stats = baseline_run(problem, lower, upper, seed, args.evaluation_budget, args.population_size, args.initialization_mode, args.fitness_cache, args.fitness_cache_size, args.crossover_mode, args.diversity_selection)
            else:
                feasible, stats = hybrid.run(problem, lower, upper, seed, args.evaluation_budget, args.population_size, args.local_search_frequency, args.local_search_budget, args.local_search_mode, args.restarts, args.stagnation_limit, args.replacement_fraction, args.restart_elites, args.initialization_mode, args.fitness_cache, args.fitness_cache_size, crossover_mode=args.crossover_mode, step_size_mode=args.local_step_mode, diversity_selection=args.diversity_selection, checkpoint_path=args.checkpoint, checkpoint_every_generations=args.checkpoint_every_generations if (args.checkpoint or args.resume) else None, resume_path=args.resume)
            stats.setdefault("local_search_evaluations", 0)
            stats.setdefault("initial_distinct_routes", 0)
            stats.setdefault("initialization_mode", "random")
            front = nondominated(feasible)
            stats.pop("_diagnostic_front", None)
            stats.pop("_diagnostic_routes", None)
            summary = {"algorithm": algorithm, "run": run_index, "seed": seed, **stats, "front_size": len(front), "hypervolume": hypervolume(front),
                       "front_distinct_routes": search.distinct_route_count(front),
                       "dv_spread": max((item.dv for item in front), default=0.0) - min((item.dv for item in front), default=0.0),
                       "time_spread": max((item.mission_time for item in front), default=0.0) - min((item.mission_time for item in front), default=0.0)}
            runs.append(summary)
            all_solutions.extend(solution_record(item, algorithm, seed) for item in feasible)
            if algorithm == "hybrid" and stats.get("operator_history"):
                write_operator_plot(stats["operator_history"], output_dir / "operator_adaptation_run_{:03d}.png".format(run_index))
            (output_dir / "run_{:03d}_{}.json".format(run_index, algorithm)).write_text(json.dumps({"summary": summary, "feasible_solutions": [solution_record(item, algorithm, seed) for item in feasible]}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print("{} run {} seed {}: {} requests, {} evaluator calls, {} hits, {} failures, {:.3f}s, {} constraint feasible, {} scoring eligible, HV {:.3f}".format(algorithm, run_index, seed, stats["requested_evaluations"], stats["evaluator_calls"], stats["cache_hits"], stats["evaluator_failures"], stats["elapsed_seconds"], stats["constraint_feasible_evaluations"], stats["feasible_evaluations"], summary["hypervolume"]))

    combined = nondominated([search.Individual(item["decisionVector"], item["dv"], item["mission_time"], 0.0, 0.0) for item in all_solutions])
    with (output_dir / "combined_front.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["dv_m_per_s", "mission_time_days", "decision_vector_json"])
        for item in combined:
            writer.writerow([item.dv, item.mission_time, json.dumps(item.vector, allow_nan=False)])
    (output_dir / "combined_solutions.json").write_text(json.dumps(all_solutions, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    progress_rows = [{"algorithm": row["algorithm"], "seed": row["seed"], **entry} for row in runs for entry in row.get("progress", [])]
    if progress_rows:
        with (output_dir / "progress.csv").open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=list(progress_rows[0]))
            writer.writeheader()
            writer.writerows(progress_rows)
    (output_dir / "paired_differences.json").write_text(json.dumps(paired_differences(runs), indent=2) + "\n", encoding="utf-8")
    write_plots(runs, combined, output_dir)
    write_report(runs, settings, combined, output_dir)
    print("Saved comparison results to {}".format(output_dir))


if __name__ == "__main__":
    main()
