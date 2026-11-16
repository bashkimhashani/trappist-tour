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

The original `scripts/run_baseline.py` provides a smaller random-search comparison, and `scripts/run_nsga2.py` can still be run on its own.

## Compare NSGA-II with random search

Run the reproducible, budget-matched comparison with:

```bat
python scripts\compare_algorithms.py --seeds 0,1,2 --evaluation-budget 60 --population-size 12 --output-name three_seed_trial
```

The script uses the same evaluator, encoding, initial example, seeds, and number of evaluator calls for both algorithms. NSGA-II reuses the operators in `scripts/run_nsga2.py`; random search samples valid bounded vectors and planet permutations. Only solutions satisfying the permutation and star-distance constraints with Delta V below 2500 m/s and mission time below 4000 days contribute to the saved fronts and metrics. The reference point for hypervolume is `[2500, 4000]`.

Results are written to `results/algorithm_comparison/<name>/`: `settings.json` records the seeds and settings, `run_###_<algorithm>.json` contains per-run solutions, `combined_front.csv` and `combined_solutions.json` contain the combined output, `comparison_metrics.png` compares hypervolume and feasible counts, `combined_front.png` plots the combined front, and `report.md` gives the concise results and limitations. Higher hypervolume is better; feasible counts show how often each method found qualifying evaluations, not unique tours.
