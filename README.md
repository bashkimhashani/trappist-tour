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

Each candidate is checked against the evaluator's bounds and planet permutation, then evaluated using `udp.fitness(x)`. Only candidates with equality constraint zero, inequality constraint at most zero, delta V below 2500 m/s, and mission time below 4000 days are saved as feasible. `candidate_count` counts generated candidates; `evaluation_count` counts calls to `udp.fitness`; `failure_count` counts invalid vectors, evaluator exceptions, and malformed fitness results. The submission is loaded and reevaluated after writing. If a front has more than 100 points, the two delta V endpoints are kept and remaining points are chosen by farthest-point spacing in normalized objective space.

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

For a fair baseline/hybrid comparison, use the same total evaluator budget for both:

```bat
python scripts\compare_algorithms.py --algorithm both --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name three_seed_trial
```

Use `--algorithm nsga2` or `--algorithm hybrid` to run only one method. The comparison script also retains `--algorithm random_search` for the earlier random baseline. It uses the same evaluator, encoding, initial example, seeds, population size, and total evaluator calls for compared methods. Only solutions satisfying the permutation and star-distance constraints with Delta V below 2500 m/s and mission time below 4000 days contribute to the saved archive and metrics. The reference point for hypervolume is `[2500, 4000]`.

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

The hybrid applies sampled, iterated local search to up to three elite/nondominated candidates every `--local-search-frequency` generations. Route neighbors use swap, insertion, and reversal moves on the seven-planet sequence, so every route remains a permutation. Real neighbors perturb one or two selected values by a fraction of that variable’s allowed range and clip to bounds; 25% of sampled moves combine a route and real perturbation. The `--local-search-budget` calls are cycled across the selected elites, and a neighbor with positive improvement reward becomes the next parent for that elite, allowing several small improvements to accumulate. These calls come from the same total `--evaluation-budget`, so local search increases exploitation rather than the comparison budget. NSGA-II uses feasible-over-infeasible constraint-domination, Pareto dominance among feasible candidates, constraint violation among infeasible candidates, and crowding distance to preserve front diversity. The hybrid archive keeps feasible nondominated points, removes duplicate vectors, and crowding-truncates oversized fronts.

For population size `P`, a generation evaluates up to `P` offspring and ranks up to `2P` candidates, so the evolutionary work is quadratic in `P` per generation for the existing nondominated sort. Local search adds at most `L` evaluator calls per interval, where `L` is `--local-search-budget`; the hard total is still the configured evaluation budget. The practical cost is therefore dominated by the evaluator calls, with archive and crowding maintenance over the retained front.

Results are written to `results/algorithm_comparison/<name>/`: `settings.json` records the seeds and settings, `run_###_<algorithm>.json` contains per-run solutions, `combined_front.csv` and `combined_solutions.json` contain the combined output, `comparison_metrics.png` compares hypervolume and feasible counts, `combined_front.png` plots the combined front, and `report.md` gives the concise results and limitations. Higher hypervolume is better; feasible counts show how often each method found qualifying evaluations, not unique tours.

### Fixed versus adaptive operator selection

The fixed hybrid mode selects swap, insertion, and reversal at 0.125 each, real perturbation at 0.375, and combined moves at 0.25. Select `--local-search-mode adaptive` to use UCB1 with exploration coefficient 1.0 and 10% epsilon exploration. Each operator is tried once before UCB scores are used, and epsilon exploration continues to give every operator opportunities. A reward is earned for becoming feasible (`+0.75`), reducing infeasible constraint violation (`+0.25`), Pareto-dominating a feasible parent (`+0.75`), and adding a new eligible nondominated archive point (`+1.0`). The success count records whether total reward is positive. Infeasible candidates may earn only violation-improvement reward and never displace feasible archive members. This reward is an assumption for adaptive selection: it measures useful search progress, not ultimate mission quality or wall-clock efficiency.

Adaptive runs save operator usage, success counts, reward sums, UCB scores, and selection history in each run JSON. They also create `operator_adaptation_run_###.png`, showing cumulative operator selections and observed mean rewards. These diagnostics should be considered alongside hypervolume and feasible counts; they do not by themselves establish that adaptive selection is better.

Run both modes with matched settings:

```bat
python scripts\compare_algorithms.py --algorithm hybrid --local-search-mode fixed --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name fixed_hybrid
python scripts\compare_algorithms.py --algorithm hybrid --local-search-mode adaptive --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --local-search-frequency 2 --local-search-budget 8 --output-name adaptive_hybrid
```
