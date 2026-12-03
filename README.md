# TRAPPIST Tour experiments

This project uses the original TRAPPIST Tour evaluator in `src/trappist_tour/udp.py`. Its decision vector has 27 continuous values followed by a permutation of planet IDs 0–6. The challenge description and submission rules are in `TRAPPIST_TOUR.md`.

## Set up with Miniforge Prompt

Open Miniforge Prompt and run:

```bat
cd "C:\Users\W11\Desktop\Fakulltet\VITI 3\SEMESTRI 5\Dizajni dhe analiza e algoritmeve\trappist-tour"
conda env create -f environment.yml
conda activate trappist-tour
```

If the environment already exists, use `conda activate trappist-tour`. The declared environment uses Python 3.8, pykep, pygmo, NumPy, and Matplotlib.

## Run an experiment

```bat
python scripts\run_experiments.py --runs 3 --seed 0 --population-size 12 --generations 5
```

This runs three independent experiments with seeds 0, 1, and 2. Each run starts with `udp.example()` and uses the existing NSGA-II selection, crossover, and mutation code in `scripts/run_nsga2.py`. To choose seeds explicitly, use `--seeds 4,12,27`. Run `python scripts\run_experiments.py --help` for all options. You can set `--output-name my_trial` to choose a folder name; the command rejects an existing name to avoid overwriting an earlier experiment.

Output is saved under `results/experiments/<timestamp>/` (or the `--output-name` folder):

| File | Contents |
| --- | --- |
| `settings.json` | Seeds, optimizer settings, and reference point |
| `run_001.json`, etc. | Each run's counts, hypervolume, and feasible decision vectors |
| `summary.json` | Per-run and combined metrics, plus submission selection method |
| `combined_front.csv` | Distinct nondominated objectives and their decision vectors |
| `pareto_front.png` | Combined front and the challenge reference point |
| `submission.json` | Challenge-ready JSON with at most 100 decision vectors |

Each candidate is checked against the evaluator's bounds and planet permutation, then submitted for fitness evaluation. Only candidates with equality constraint zero, inequality constraint at most zero, delta V below 2500 m/s, and mission time below 4000 days are saved as feasible. `candidate_count` counts generated candidates; `evaluation_count` counts valid fitness requests, including cache hits; `failure_count` counts invalid vectors, evaluator exceptions, and malformed fitness results. Actual evaluator calls are reported separately in `fitness_cache_segment`. The submission is loaded and reevaluated after writing. If a front has more than 100 points, the two delta V endpoints are kept and remaining points are chosen by farthest-point spacing in normalized objective space.

To inspect the submission in Miniforge Prompt, replace `<timestamp>` with the folder printed by the script:

```bat
python -m json.tool results\experiments\<timestamp>\submission.json
```

The submission format is:

```json
[
  {
    "decisionVector": [],
    "problem": "trappist-tour",
    "challenge": "spoc-trappist-tour"
  }
]
```

Each inner array in a populated submission contains 34 numeric values. An empty array means that the experiment found no qualifying solution.

### Checkpoint and resume a single experiment

Checkpointing applies to `run_experiments.py` and requires one seed. For example:

```bat
python scripts\run_experiments.py --seed 4 --population-size 12 --generations 100 --checkpoint results\tour-checkpoint.json --checkpoint-every-generations 5 --output-name initial_run
python scripts\run_experiments.py --seed 4 --population-size 12 --generations 100 --resume results\tour-checkpoint.json --checkpoint-every-generations 5 --output-name resumed_run
```

Alternatively, replace `--checkpoint-every-generations 5` with `--checkpoint-every-evaluations 60`. Evaluation intervals are checked after a completed generation, including initial population evaluations, so a checkpoint may exceed the interval by up to a generation's evaluations. A resumed run writes to the same checkpoint when an interval is provided; `--checkpoint` can specify a different destination. Resume uses the last completed generation, so work after that point is repeated. `--generations` is the total target and may be increased; the seed and population size must match. The checkpoint validates the evaluator, optimizer implementation, bounds, reference point, and format version. Checkpoints contain the population, nondominated archive, eligible evaluation history, counts and random state. This runner has no adaptive operator statistics. Writes use a temporary file and atomic replacement. Checkpoints are separate from submission JSON and should be retained alongside the project version that created them.

The original `scripts/run_baseline.py` provides a smaller random-search comparison, and `scripts/run_nsga2.py` can still be run on its own.

## Compare baseline NSGA-II with the hybrid optimizer

The existing baseline remains available directly:

```bat
python scripts\run_nsga2.py --seed 0 --population-size 12 --generations 5
```

For a fair baseline/hybrid comparison, use the same total candidate evaluation budget for both:

```bat
python scripts\compare_algorithms.py --algorithm both --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name three_seed_trial
```

Use `--algorithm nsga2` or `--algorithm hybrid` to run only one method. The comparison script also retains `--algorithm random_search` for the earlier random baseline. It uses the same evaluator, encoding, initial example, seeds, population size, and candidate evaluation budget for compared methods. Only solutions satisfying the permutation and star-distance constraints with Delta V below 2500 m/s and mission time below 4000 days contribute to the saved archive and metrics. The reference point for hypervolume is `[2500, 4000]`.

### Exact fitness cache

The comparison runner, standalone NSGA-II runner, and experiment runner can reuse fitness results for repeated decision vectors. Caching is disabled by default. Enable it with `--fitness-cache`, and set the maximum number of entries with `--fitness-cache-size` (default 10000). Use `--no-fitness-cache` to explicitly disable it. For example:

```bat
python scripts\compare_algorithms.py --algorithm both --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --fitness-cache --fitness-cache-size 10000 --output-name cache_on
python scripts\compare_algorithms.py --algorithm both --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --no-fitness-cache --output-name cache_off
```

The key is the complete decision vector, with no rounding or merging of nearby values. Each entry stores both objectives and both constraint values. A hit makes the entry most recently used; when the cache is full, the least recently used entry is evicted. Evaluator exceptions and malformed results are not cached. Each algorithm and seed gets a fresh, in-memory cache. Resuming an experiment starts with an empty cache. The current runners are sequential; a cache is not shared between processes, so multiprocessing would require separate caches and statistics or explicit synchronization.

`--evaluation-budget` continues to limit candidate evaluation requests, including cache hits and invalid candidates, rather than actual calls to `udp.fitness`. This keeps the amount of search work comparable with caching enabled and disabled. Inspect the console output and each `run_###_<algorithm>.json` or `report.md` under `results/algorithm_comparison/<name>/` for:

- `evaluations`: candidate requests counted against the budget, including invalid vectors.
- `requested_evaluations`: candidate requests, including cache hits and invalid vectors.
- `evaluator_calls`: actual calls to `udp.fitness`.
- `cache_hits`: valid requests answered from the cache.
- `evaluator_failures`: evaluator exceptions or malformed fitness results.
- `elapsed_seconds`: wall-clock time for the run.

Compare candidate requests and evaluator calls alongside elapsed time when assessing a cached run. Cache effectiveness and runtime depend on the repeated vectors encountered in that run.

The standalone NSGA-II runner prints the statistics and saves them in `results/nsga2_evaluation_stats.json`. The experiment runner prints them and stores them as `fitness_cache_segment` in each `run_###.json`. For these two runners, `requested_evaluations` counts requests reaching the evaluator wrapper; the experiment's `candidate_count` also includes vectors rejected before evaluation. When an experiment resumes, its checkpoint counters remain cumulative, while `fitness_cache_segment` and its elapsed time describe only the current segment. Submission verification is performed separately and is not included in these cache statistics.

### Route-diverse initialization

The default `--initialization-mode random` starts with `udp.example()` and fills the remaining slots with bounded random candidates, so planet orders may repeat. `--initialization-mode route_diverse` keeps the example and samples unused permutations of planet IDs 0–6 for the other slots. Each route gets a separately sampled set of 27 continuous values from `udp.get_bounds()`. The seed makes the initial vectors reproducible. If the initial population exceeds 7! = 5040, all routes appear once before routes are reused with new continuous values. A budget smaller than the population size limits how many initial candidates are evaluated. Evaluator failures can leave fewer distinct routes in the accepted initial population. Route diversity alone does not guarantee feasible trajectories or improved hypervolume.

Compare either optimizer with matched seeds and evaluation budgets (use different output names):

```bat
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --initialization-mode random --output-name init_random
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --initialization-mode route_diverse --output-name init_route_diverse
```

Use `--algorithm nsga2` in both commands for the baseline optimizer. Each run JSON and report records `initial_distinct_routes`; `feasible_evaluations` counts qualifying evaluator results, and hypervolume uses `[2500, 4000]`. Compare the per-seed results before drawing conclusions. The standalone `scripts/run_nsga2.py` also accepts `--initialization-mode` and prints its initial distinct-route count.

### Stagnation restarts

The hybrid can optionally restart part of its population after `--stagnation-limit` generations without improved archive hypervolume. Until any constraint-feasible candidate has been found, a new best constraint violation also resets the counter. The archive is retained. At a restart, NSGA-II rank and crowding select the least promising members for replacement, while `--restart-elites` protects the best members. Replacement candidates use the existing bounded random generator and valid planet permutations. Their evaluations count against the same total budget; failed evaluations leave the corresponding population slots intact. Restart events and reasons are printed and recorded in each run JSON.

Run matched seeds and budgets with restarts disabled and enabled:

```bat
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --output-name no_restart
python scripts\compare_algorithms.py --algorithm hybrid --seeds 0,1,2 --evaluation-budget 600 --population-size 12 --restarts --stagnation-limit 5 --replacement-fraction 0.3 --restart-elites 2 --output-name with_restart
```

The replacement fraction is in (0, 1], rounded up, and capped by the number of non-elite slots and remaining evaluations. Compare `feasible_evaluations` and hypervolume in the two reports; these experiments alone do not establish statistical significance.

The hybrid applies sampled, iterated local search to up to three elite/nondominated candidates every `--local-search-frequency` generations. Route neighbors use swap, insertion, and reversal moves on the seven-planet sequence, so every route remains a permutation. Real neighbors perturb one or two selected values by a fraction of that variable’s allowed range and clip to bounds; 25% of sampled moves combine a route and real perturbation. The `--local-search-budget` requests are cycled across the selected elites, and a neighbor with positive improvement reward becomes the next parent for that elite, allowing several small improvements to accumulate. These requests come from the same total `--evaluation-budget`, so local search increases exploitation rather than the comparison budget. NSGA-II uses feasible-over-infeasible constraint-domination, Pareto dominance among feasible candidates, constraint violation among infeasible candidates, and crowding distance to preserve front diversity. The hybrid archive keeps feasible nondominated points, removes duplicate vectors, and crowding-truncates oversized fronts.

For population size `P`, a generation evaluates up to `P` offspring and ranks up to `2P` candidates, so the evolutionary work is quadratic in `P` per generation for the existing nondominated sort. Local search adds at most `L` evaluation requests per interval, where `L` is `--local-search-budget`; the hard total is still the configured evaluation budget. Evaluator calls and archive and crowding maintenance contribute to the practical cost.

Results are written to `results/algorithm_comparison/<name>/`: `settings.json` records the seeds and settings, `run_###_<algorithm>.json` contains per-run solutions, `combined_front.csv` and `combined_solutions.json` contain the combined output, `comparison_metrics.png` compares hypervolume and feasible counts, `combined_front.png` plots the combined front, and `report.md` gives the concise results and limitations. Higher hypervolume is better; feasible counts show how often each method found qualifying evaluations, not unique tours.

### Fixed versus adaptive operator selection

The fixed hybrid mode selects swap, insertion, and reversal at 0.125 each, real perturbation at 0.375, and combined moves at 0.25. Select `--local-search-mode adaptive` to use UCB1 with exploration coefficient 1.0 and 10% epsilon exploration. Each operator is tried once before UCB scores are used, and epsilon exploration continues to give every operator opportunities. A reward is earned for becoming feasible (`+0.75`), reducing infeasible constraint violation (`+0.25`), Pareto-dominating a feasible parent (`+0.75`), and adding a new eligible nondominated archive point (`+1.0`). The success count records whether total reward is positive. Infeasible candidates may earn only violation-improvement reward and never displace feasible archive members. This reward is an assumption for adaptive selection: it measures useful search progress, not ultimate mission quality or wall-clock efficiency.

Adaptive runs save operator usage, success counts, reward sums, UCB scores, and selection history in each run JSON. They also create `operator_adaptation_run_###.png`, showing cumulative operator selections and observed mean rewards. These diagnostics should be considered alongside hypervolume and feasible counts; they do not by themselves establish that adaptive selection is better.

Run both modes with matched settings:

```bat
python scripts\compare_algorithms.py --algorithm hybrid --local-search-mode fixed --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name fixed_hybrid
python scripts\compare_algorithms.py --algorithm hybrid --local-search-mode adaptive --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name adaptive_hybrid
```
