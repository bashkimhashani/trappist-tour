# TRAPPIST-1 Tour optimization

This repository implements and compares optimization methods for the ESA SpOC TRAPPIST Tour challenge. The mission is to visit the seven planets of the TRAPPIST-1 system—b, c, d, e, f, g, and h—exactly once while minimizing two competing objectives:

- total impulsive change in velocity, Δv, in m/s;
- total mission time, in days.

The goal is not one single “best” answer. A solution that saves Δv usually takes longer, while a faster tour generally requires more Δv. The optimizer therefore searches for a set of nondominated trade-offs, called an approximation of the Pareto front.

The repository’s evaluator is the original implementation in [`src/trappist_tour/udp.py`](src/trappist_tour/udp.py). The challenge encoding and submission rules are documented in [`TRAPPIST_TOUR.md`](TRAPPIST_TOUR.md).

## Problem description

The spacecraft starts on a sphere 10 AU from TRAPPIST-1 and must visit every planet once. The order is part of the decision, so every valid route is a permutation of planet IDs `0`–`6`, corresponding to b–h.

Each decision vector contains 34 values:

1. 27 continuous values: `[u, v, T0]` for the entry leg, followed by six `[beta, rp/rP, eta, T]` blocks for the planet-to-planet legs.
2. Seven sequence values `[s0, ..., s6]`, encoding the planet order.

The evaluator returns `(DV, T, eq_constraint, ineq_constraint)`. A candidate is constraint-feasible when:

- the sequence is a permutation of all seven planet IDs, so `eq_constraint == 0`;
- the trajectory never violates the minimum distance from TRAPPIST-1, so `ineq_constraint <= 0`.

For challenge scoring, only feasible solutions with `Δv < 2500 m/s` and `T < 4000 days` contribute to hypervolume. The reference point is `[2500, 4000]`, and up to 100 decision vectors may be submitted.

## Algorithms implemented

- **NSGA-II** in [`scripts/run_nsga2.py`](scripts/run_nsga2.py): constraint-aware nondominated sorting, tournament selection, order crossover for routes, mutation, crowding distance, and an archive of feasible nondominated points.
- **Hybrid NSGA-II** in [`scripts/hybrid_nsga2.py`](scripts/hybrid_nsga2.py): NSGA-II plus sampled local search around selected elite/nondominated candidates. Route moves include swap, insertion, and reversal; continuous variables can also be perturbed.
- **Random search**: retained in [`scripts/run_baseline.py`](scripts/run_baseline.py) and available from [`scripts/compare_algorithms.py`](scripts/compare_algorithms.py) as `random_search`.
- Optional experiments include route-diverse initialization, route-aware crossover, route-diverse selection, adaptive local-search operators or step sizes, stagnation restarts, exact per-run fitness caching, and checkpoints/resume.

These options are experimental. Comparisons should use matched seeds and evaluation budgets; the saved reports do not establish statistical significance.

## Project structure

```text
src/trappist_tour/udp.py       Challenge evaluator, bounds, fitness, pretty output, trajectory plotting
scripts/run_nsga2.py           Standalone NSGA-II runner
scripts/hybrid_nsga2.py        Hybrid local-search implementation
scripts/compare_algorithms.py  Budget-matched algorithm comparison runner
scripts/run_experiments.py     Multi-run NSGA-II experiments and submissions
scripts/run_baseline.py        Smaller random-search baseline
scripts/fitness_cache.py       Optional exact fitness cache
tests/                         Unit and optional real-evaluator tests
results/                       Saved reports, CSV/JSON data, and plots
environment.yml                Conda environment definition
TRAPPIST_TOUR.md               Challenge description and submission format
```

## Requirements and installation

The supplied environment file targets Python 3.8 and installs `pykep`, `pygmo`, NumPy, and Matplotlib. With Miniforge Prompt:

```bat
cd "C:\Users\W11\Desktop\Fakulltet\VITI 3\SEMESTRI 5\Dizajni dhe analiza e algoritmeve\trappist-tour"
conda env create -f environment.yml
conda activate trappist-tour
```

If the environment already exists, activate it with `conda activate trappist-tour`.

## How to run the optimizers

### Standalone NSGA-II

```bat
python scripts\run_nsga2.py --seed 0 --population-size 12 --generations 5
```

The standalone runner writes its archive, progress data, plot, and evaluation statistics under `results/`, including `nsga2_front.json`, `nsga2_progress.csv`, `nsga2_frontier.png`, and `nsga2_evaluation_stats.json`.

### Multi-run experiment and submission

```bat
python scripts\run_experiments.py --runs 3 --seed 0 --population-size 12 --generations 5
```

This uses seeds `0, 1, 2`. Use `--seeds 4,12,27` to select seeds explicitly and `--output-name my_trial` to choose the output folder. The runner saves results under `results/experiments/<timestamp-or-output-name>/`, including `settings.json`, per-run JSON files, `summary.json`, `combined_front.csv`, `pareto_front.png`, and `submission.json`.

Inspect a generated submission with:

```bat
python -m json.tool results\experiments\<timestamp-or-output-name>\submission.json
```

The submission JSON contains `decisionVector`, `problem: "trappist-tour"`, and `challenge: "spoc-trappist-tour"`. The runner verifies the written submission again before recording its summary.

### Compare algorithms

Use the same evaluation budget and seeds for a direct baseline/hybrid comparison:

```bat
python scripts\compare_algorithms.py --algorithm both --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name three_seed_trial
```

Run only one method with `--algorithm nsga2`, `--algorithm hybrid`, or `--algorithm random_search`. Comparison outputs are saved under `results/algorithm_comparison/<name>/`, including `run_###_<algorithm>.json`, `combined_front.csv`, `combined_front.png`, `comparison_metrics.png`, and `report.md`. The report records requests, evaluator calls, feasible counts, hypervolume, and timing.

Useful options include:

```bat
python scripts\compare_algorithms.py --help
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --initialization-mode route_diverse --output-name init_route_diverse
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --restarts --stagnation-limit 5 --replacement-fraction 0.3 --restart-elites 2 --output-name with_restart
```

Enable the exact per-run cache with `--fitness-cache`; disable it explicitly with `--no-fitness-cache`. Cache hits count against the candidate-request budget, while `evaluator_calls` reports calls that reached `udp.fitness`.

### Checkpoint and resume

Single-seed checkpointing is supported by the experiment runner and the hybrid comparison runner. For example:

```bat
python scripts\run_experiments.py --seed 4 --population-size 12 --generations 100 --checkpoint results\tour-checkpoint.json --checkpoint-every-generations 5 --output-name initial_run
python scripts\run_experiments.py --seed 4 --population-size 12 --generations 100 --resume results\tour-checkpoint.json --checkpoint-every-generations 5 --output-name resumed_run
```

The checkpoint must be resumed with compatible search settings. See `--help` for the hybrid checkpoint arguments.

## Results and evaluation

Saved reports are the source of truth for recorded experiments. One repository comparison, [`results/algorithm_comparison/comparison_3seeds/report.md`](results/algorithm_comparison/comparison_3seeds/report.md), used seeds 42–44, population size 40, and an evaluation budget of 1000 per algorithm. Its recorded mean values were:

| Algorithm | Mean hypervolume | Mean feasible evaluations |
| --- | ---: | ---: |
| NSGA-II | 64,834.347 | 2.00 |
| Hybrid | 160,631.314 | 28.67 |

These values describe that particular experiment only. The same report records per-seed variation, and the repository contains other settings and smoke checks with different outcomes. Hypervolume is higher when the retained objective set covers more of the area toward the reference point; it should only be compared between runs with compatible budgets, seeds, and settings.

## Visualizations

Existing plots are linked below. Their filenames and locations are kept exactly as saved in `results/`.

![Pareto front: Δv versus mission time](results/experiments/improved_submission_smoke_20261203/pareto_front.png)

*Pareto-front plot from the saved experiment output.*

![Hypervolume progress over evaluation requests](results/algorithm_comparison/improvements_default_check_20261203/hypervolume_progress.png)

*Hypervolume progress recorded during an algorithm-comparison run.*

![Algorithm comparison metrics](results/algorithm_comparison/comparison_3seeds/comparison_metrics.png)

*Comparison metrics for the saved three-seed experiment.*

![Example spacecraft trajectory](results/figures/trajectory_example.png)

*TODO: generate and save an example trajectory plot. No trajectory image currently exists at this path.*

Other existing diagnostics include `combined_front.png` and adaptive-operator plots under the corresponding `results/algorithm_comparison/<name>/` folders. The evaluator also exposes `udp.pretty(x)` for a textual trajectory summary and `udp.plot(x)` for creating a trajectory figure.

## Example output

The following is a recorded summary from the repository’s improved-submission smoke run, not a guaranteed result for every machine or configuration:

```text
seed: 0
candidate_count: 12
evaluation_count: 12
feasible_solution_count: 2
combined_front_size: 1
combined_hypervolume: 64154.99526446723
submission_count: 1
```

The full values and settings are in [`results/experiments/improved_submission_smoke_20261203/summary.json`](results/experiments/improved_submission_smoke_20261203/summary.json).

## Limitations and future improvements

- Results depend on seeds, population size, evaluation budget, evaluator behavior, and selected experimental options.
- Local search samples configured neighbors; it does not enumerate every route or continuous-variable move.
- Route diversity does not guarantee constraint feasibility or better objectives.
- The saved comparisons are experiments, not a statistical significance study or a broad hyperparameter search.
- The repository currently lacks a saved example spacecraft trajectory image. TODO: generate one from a verified decision vector and document the exact command used.
- TODO: add a reproducible, larger evaluation campaign if stronger algorithm-level conclusions are required.

## References

- [TRAPPIST Tour challenge description](TRAPPIST_TOUR.md), including encoding, constraints, objectives, reference point, submission format, and dependencies.
- [Challenge evaluator and trajectory utilities](src/trappist_tour/udp.py).
- ESA SpOC / GECCO 2022 challenge context, as summarized in [`TRAPPIST_TOUR.md`](TRAPPIST_TOUR.md).
