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
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

import run_nsga2 as search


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
    parser.add_argument("--output-name", help="folder name below results/algorithm_comparison/")
    args = parser.parse_args()
    if args.runs < 1 or args.evaluation_budget < 2 or args.population_size < 2:
        parser.error("--runs must be positive, --evaluation-budget >= 2, and --population-size >= 2")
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
        return None
    item = search.Individual([float(value) for value in vector], *values)
    if item.feasible and item.dv < REFERENCE[0] and item.mission_time < REFERENCE[1]:
        stats["feasible_evaluations"] += 1
    return item


def eligible(item: search.Individual) -> bool:
    return item.feasible and item.dv < REFERENCE[0] and item.mission_time < REFERENCE[1]


def random_run(problem: Any, lower: Sequence[float], upper: Sequence[float], seed: int, budget: int) -> Tuple[List[search.Individual], Dict[str, int]]:
    rng = random.Random(seed)
    stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0}
    feasible = []
    vectors = [problem.example()]
    vectors.extend(search.random_candidate(lower, upper, rng) for _ in range(budget - 1))
    for vector in vectors:
        item = evaluate(problem, vector, lower, upper, stats)
        if item is not None and eligible(item):
            feasible.append(item)
    return feasible, stats


def nsga2_run(problem: Any, lower: Sequence[float], upper: Sequence[float], seed: int, budget: int, population_size: int) -> Tuple[List[search.Individual], Dict[str, int]]:
    """Run the existing NSGA-II operators until the exact budget is exhausted."""
    rng = random.Random(seed)
    stats = {"evaluations": 0, "failures": 0, "invalid_vectors": 0, "feasible_evaluations": 0}
    feasible = []
    population = []
    initial = [problem.example()]
    initial.extend(search.random_candidate(lower, upper, rng) for _ in range(min(population_size, budget) - 1))
    for vector in initial:
        item = evaluate(problem, vector, lower, upper, stats)
        if item is not None:
            if eligible(item):
                feasible.append(item)
            population.append(item)

    while stats["evaluations"] < budget and len(population) >= 2:
        search.rank_and_crowding(population)
        offspring = []
        while len(offspring) < population_size and stats["evaluations"] < budget:
            first = search.tournament(population, rng)
            second = search.tournament(population, rng)
            vector = search.crossover_and_mutate(first, second, lower, upper, rng)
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
                front.sort(key=lambda item: item.crowding, reverse=True)
                population.extend(front[: population_size - len(population)])
                break

    # A malformed evaluator result should not give NSGA-II a smaller budget.
    # These calls are recorded as recovery samples and use the same encoding.
    while stats["evaluations"] < budget:
        item = evaluate(problem, search.random_candidate(lower, upper, rng), lower, upper, stats)
        if item is not None and eligible(item):
            feasible.append(item)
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


def write_plots(runs: Sequence[Dict[str, Any]], front: Sequence[search.Individual], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    algorithms = ["random_search", "nsga2"]
    colors = {"random_search": "tab:orange", "nsga2": "tab:blue"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title, ylabel in zip(axes, ["hypervolume", "feasible_evaluations"], ["Hypervolume", "Feasible solutions"], ["HV (reference [2500, 4000])", "count"]):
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


def write_report(runs: Sequence[Dict[str, Any]], settings: Dict[str, Any], front: Sequence[search.Individual], output_dir: Path) -> None:
    lines = ["# NSGA-II vs random-search benchmark", "", "## Settings", "", "```json", json.dumps(settings, indent=2), "```", "", "## Results", "", "| Algorithm | Run | Seed | Evaluations | Feasible evaluations | Hypervolume |", "|---|---:|---:|---:|---:|---:|"]
    for row in runs:
        lines.append("| {algorithm} | {run} | {seed} | {evaluations} | {feasible_evaluations} | {hypervolume:.3f} |".format(**row))
    lines.extend(["", "| Algorithm | Mean hypervolume | Mean feasible evaluations |", "|---|---:|---:|"])
    for algorithm in ("random_search", "nsga2"):
        rows = [row for row in runs if row["algorithm"] == algorithm]
        lines.append("| {} | {:.3f} | {:.2f} |".format(algorithm, mean(row["hypervolume"] for row in rows), mean(row["feasible_evaluations"] for row in rows)))
    lines.extend(["", "Combined nondominated points: **{}**".format(len(front)), "", "## Limitations", "", "- Both methods share the evaluator, encoding, seeds, initial example, and evaluation budget; NSGA-II uses the existing operators from `scripts/run_nsga2.py`.", "- This is a small-budget, multi-objective comparison. It does not tune either algorithm, establish statistical significance, or account for evaluator wall-clock variance.", "- Feasibility is counted only when the permutation and star-distance constraints pass and both objectives are strictly below the reference limits.", ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    problem = search.udp_module.udp
    lower, upper = problem.get_bounds()
    if len(lower) != VECTOR_LENGTH or len(upper) != VECTOR_LENGTH:
        raise ValueError("Evaluator bounds must contain 27 continuous and 7 planet entries")
    name = args.output_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = ROOT / "results" / "algorithm_comparison" / name
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = {"algorithms": ["random_search", "nsga2"], "seeds": args.seed_list, "evaluation_budget": args.evaluation_budget, "population_size": args.population_size, "reference_point": list(REFERENCE), "encoding": "27 continuous values followed by a permutation of planet IDs 0-6"}
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    runs = []
    all_solutions = []
    for run_index, seed in enumerate(args.seed_list, 1):
        for algorithm, runner in (("random_search", random_run), ("nsga2", nsga2_run)):
            if algorithm == "random_search":
                feasible, stats = runner(problem, lower, upper, seed, args.evaluation_budget)
            else:
                feasible, stats = runner(problem, lower, upper, seed, args.evaluation_budget, args.population_size)
            front = nondominated(feasible)
            summary = {"algorithm": algorithm, "run": run_index, "seed": seed, **stats, "front_size": len(front), "hypervolume": hypervolume(front)}
            runs.append(summary)
            all_solutions.extend(solution_record(item, algorithm, seed) for item in feasible)
            (output_dir / "run_{:03d}_{}.json".format(run_index, algorithm)).write_text(json.dumps({"summary": summary, "feasible_solutions": [solution_record(item, algorithm, seed) for item in feasible]}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print("{} run {} seed {}: {} evaluations, {} feasible, HV {:.3f}".format(algorithm, run_index, seed, stats["evaluations"], stats["feasible_evaluations"], summary["hypervolume"]))

    combined = nondominated([search.Individual(item["decisionVector"], item["dv"], item["mission_time"], 0.0, 0.0) for item in all_solutions])
    with (output_dir / "combined_front.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["dv_m_per_s", "mission_time_days", "decision_vector_json"])
        for item in combined:
            writer.writerow([item.dv, item.mission_time, json.dumps(item.vector, allow_nan=False)])
    (output_dir / "combined_solutions.json").write_text(json.dumps(all_solutions, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_plots(runs, combined, output_dir)
    write_report(runs, settings, combined, output_dir)
    print("Saved comparison results to {}".format(output_dir))


if __name__ == "__main__":
    main()
