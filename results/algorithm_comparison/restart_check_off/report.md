# NSGA-II algorithm comparison

## Settings

```json
{
  "algorithms": [
    "hybrid"
  ],
  "seeds": [
    0,
    1
  ],
  "evaluation_budget": 60,
  "population_size": 6,
  "local_search_frequency": 2,
  "local_search_budget": 0,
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

| Algorithm | Run | Seed | Evaluations | Feasible evaluations | Local-search evaluations | Hypervolume |
|---|---:|---:|---:|---:|---:|---:|
| hybrid | 1 | 0 | 60 | 2 | 0 | 64154.995 |
| hybrid | 2 | 1 | 60 | 14 | 0 | 101126.739 |

| Algorithm | Mean hypervolume | Mean feasible evaluations |
|---|---:|---:|
| hybrid | 82640.867 | 8.00 |

Combined nondominated points: **1**

## Limitations

- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, and total evaluation budget.
- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.
- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.
