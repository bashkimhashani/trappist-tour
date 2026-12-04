# NSGA-II algorithm comparison

## Settings

```json
{
  "algorithms": [
    "nsga2",
    "hybrid"
  ],
  "seeds": [
    0,
    1
  ],
  "evaluation_budget": 80,
  "population_size": 8,
  "initialization_mode": "random",
  "local_search_frequency": 1,
  "local_search_budget": 4,
  "local_search_mode": "fixed",
  "restarts": false,
  "stagnation_limit": 10,
  "replacement_fraction": 0.3,
  "restart_elites": 2,
  "reference_point": [
    2500.0,
    4000.0
  ],
  "encoding": "27 continuous values followed by a permutation of planet IDs 0-6",
  "fitness_cache": true,
  "fitness_cache_size": 10000,
  "crossover_mode": "route_aware",
  "local_step_mode": "adaptive",
  "diversity_selection": "route_diverse",
  "checkpoint": null,
  "checkpoint_every_generations": 1,
  "resume": null,
  "reproducibility": {
    "python": "3.8.20 | packaged by conda-forge | (default, Sep 30 2024, 17:44:03) [MSC v.1929 64 bit (AMD64)]",
    "dependencies": {
      "numpy": "1.24.4",
      "matplotlib": "3.7.3",
      "pygmo": null,
      "pykep": null
    },
    "git_revision": "e577a51155afde9690ff145e34ac37b42c412fca",
    "git_dirty": true
  }
}
```

## Results

Constraint feasible means both constraints are satisfied. Scoring eligible additionally means both objectives are below the reference point.

| Algorithm | Seed | Initial routes | Requests | Evaluator calls | Cache hits | Failures | Elapsed (s) | Constraint feasible | Scoring eligible | Front size | Front routes | DV spread | Time spread | Hypervolume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nsga2 | 0 | 8 | 80 | 70 | 10 | 0 | 0.028 | 40 | 8 | 1 | 1 | 0.000 | 0.000 | 76317.211 |
| hybrid | 0 | 8 | 80 | 73 | 7 | 0 | 0.031 | 36 | 9 | 1 | 1 | 0.000 | 0.000 | 96127.761 |
| nsga2 | 1 | 8 | 80 | 66 | 14 | 0 | 0.027 | 34 | 18 | 1 | 1 | 0.000 | 0.000 | 64154.995 |
| hybrid | 1 | 8 | 80 | 73 | 7 | 0 | 0.027 | 31 | 15 | 1 | 1 | 0.000 | 0.000 | 132391.938 |

| Algorithm | Mean HV | Median HV | Min HV | Max HV | Median constraint feasible | Median scoring eligible |
|---|---:|---:|---:|---:|---:|---:|
| hybrid | 114259.849 | 114259.849 | 96127.761 | 132391.938 | 33.5 | 12.0 |
| nsga2 | 70236.103 | 70236.103 | 64154.995 | 76317.211 | 37.0 | 13.0 |

## Paired differences (hybrid minus NSGA-II)

| Seed | Hypervolume difference | Constraint feasible difference | Scoring eligible difference |
|---:|---:|---:|---:|
| 0 | 19810.549 | -4 | 1 |
| 1 | 68236.943 | -3 | -3 |

Progress is saved in `progress.csv` and `hypervolume_progress.png`; each point reflects all eligible candidates observed by that request. Front spread is the range in each objective; front routes count distinct sequences among retained objective points.

Combined nondominated points: **1**

## Limitations

- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, initialization mode, and total evaluation budget.
- Route diversity is limited to 7! = 5040 unique planet orders and does not ensure constraint feasibility or better objectives.
- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.
- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.
