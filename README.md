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

## Mathematics of the tour and its score

The mission has one entry leg and six planet-to-planet legs, with Tᵢ denoting the duration of leg i.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/mission-objectives-dark.svg">
    <img src="docs/equations/mission-objectives-light.svg" width="550" alt="Mission time is the sum of leg durations T0 through T6. Total delta-v is the absolute difference between the required entry speed and 10,000 m/s, plus the sum of the six maneuver velocity change magnitudes.">
  </picture>
</p>

The first term in the Δv equation compares the required departure speed with the spacecraft's initial speed of 10,000 m/s. Each remaining term is the magnitude of the velocity change at a deep-space maneuver, with vᵢ⁻ and vᵢ⁺ denoting the velocities just before and after it. The evaluator uses zero-revolution Lambert transfers to reach each planet at its scheduled arrival time. [Evaluator implementation](src/trappist_tour/udp.py)

**Pareto dominance.** For two feasible tours, one dominates the other when its Δv and mission time are both at most as large and at least one is strictly smaller. NSGA-II puts the nondominated tours in the first front, then ranks the remaining tours in successive fronts. Within a front, crowding distance favors isolated trade-offs by summing the gaps between neighboring objective values, normalized by each objective's range. The experiment runner's `--prioritize-scoring` option gives tours inside the scoring limits priority while preserving Pareto ranks within each group. [NSGA-II ranking](scripts/run_nsga2.py) · [Experiment runner](scripts/run_experiments.py)

**Hypervolume.** For scoring-eligible nondominated points (dᵢ, tᵢ) sorted by increasing Δv, their mission times decrease. The score sums the non-overlapping strips between the front and the reference point (2500, 4000).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/hypervolume-dark.svg">
    <img src="docs/equations/hypervolume-light.svg" width="530" alt="Hypervolume is the sum, over each front point i, of (2,500 minus its delta-v) times (the previous mission time minus its mission time). The first previous mission time is 4,000 days.">
  </picture>
</p>

The smoke run's single front point used about 2,378.992 m/s over 3,469.827 days. Its rectangle extends roughly 121 m/s and 530 days to the reference point, giving a hypervolume of about **64,155**. [Saved front](results/experiments/improved_submission_smoke_20261203/combined_front.csv)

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

## Project workflow

The repository is organized around the evaluator, optimizer scripts, and saved experiment artifacts. The main workflow is:

1. define or load a decision vector using the encoding in [`TRAPPIST_TOUR.md`](TRAPPIST_TOUR.md);
2. evaluate it through [`src/trappist_tour/udp.py`](src/trappist_tour/udp.py);
3. search with NSGA-II, hybrid NSGA-II, or the random-search baseline;
4. retain feasible nondominated solutions and evaluate their hypervolume against `[2500, 4000]`;
5. inspect the generated JSON, CSV, Markdown reports, and plots under `results/`.

The runner scripts support multi-run experiments, algorithm comparisons, exact fitness caching, route-diverse initialization, experimental operator variants, and checkpoint/resume. Their argument parsers are the authoritative reference for available options. No installation or machine-specific execution commands are included in this README.

For a submission, the expected JSON contains `decisionVector`, `problem: "trappist-tour"`, and `challenge: "spoc-trappist-tour"`. The repository’s experiment runner also verifies the saved submission before recording its summary.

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
- Howard D. Curtis, *Orbital Mechanics for Engineering Students*, Chapter 5 for Lambert's problem and Chapter 6 for impulsive maneuvers. [Elsevier textbook](https://shop.elsevier.com/books/orbital-mechanics-for-engineering-students/curtis/978-0-12-374778-5)
- Kalyanmoy Deb, *Multi-Objective Optimization Using Evolutionary Algorithms*, for Pareto optimization and evolutionary search. [Wiley textbook](https://www.wiley.com/en-us/multi-objective-optimization-using-evolutionary-algorithms-p-9780470743614)
