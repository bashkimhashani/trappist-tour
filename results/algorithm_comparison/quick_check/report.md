# NSGA-II algorithm comparison

## Settings

```json
{
  "algorithms": [
    "nsga2",
    "hybrid"
  ],
  "seeds": [
    42
  ],
  "evaluation_budget": 200,
  "population_size": 20,
  "initialization_mode": "random",
  "local_search_frequency": 2,
  "local_search_budget": 8,
  "local_search_mode": "fixed",
  "restarts": false,
  "stagnation_limit": 10,
  "replacement_fraction": 0.3,
  "restart_elites": 2,
  "reference_point": [
    2500.0,
    4000.0
  ],
  "encoding": "27 continuous values followed by a permutation of planet IDs 0-6"
}
```

## Results

| Algorithm | Run | Seed | Initial routes | Evaluations | Feasible evaluations | Local-search evaluations | Hypervolume |
|---|---:|---:|---:|---:|---:|---:|---:|
| nsga2 | 1 | 42 | 20 | 200 | 1 | 0 | 64154.995 |
| hybrid | 1 | 42 | 20 | 200 | 11 | 24 | 115173.187 |

| Algorithm | Mean hypervolume | Mean feasible evaluations |
|---|---:|---:|
| hybrid | 115173.187 | 11.00 |
| nsga2 | 64154.995 | 1.00 |

Combined nondominated points: **1**

## Limitations

- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, initialization mode, and total evaluation budget.
- Route diversity is limited to 7! = 5040 unique planet orders and does not ensure constraint feasibility or better objectives.
- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.
- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.
