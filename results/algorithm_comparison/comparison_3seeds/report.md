# NSGA-II algorithm comparison

## Settings

```json
{
  "algorithms": [
    "nsga2",
    "hybrid"
  ],
  "seeds": [
    42,
    43,
    44
  ],
  "evaluation_budget": 1000,
  "population_size": 40,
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
| nsga2 | 1 | 42 | 40 | 1000 | 3 | 0 | 66193.050 |
| hybrid | 1 | 42 | 40 | 1000 | 18 | 80 | 97829.192 |
| nsga2 | 2 | 43 | 40 | 1000 | 2 | 0 | 64154.995 |
| hybrid | 2 | 43 | 40 | 1000 | 47 | 80 | 193233.190 |
| nsga2 | 3 | 44 | 40 | 1000 | 1 | 0 | 64154.995 |
| hybrid | 3 | 44 | 40 | 1000 | 21 | 80 | 190831.560 |

| Algorithm | Mean hypervolume | Mean feasible evaluations |
|---|---:|---:|
| hybrid | 160631.314 | 28.67 |
| nsga2 | 64834.347 | 2.00 |

Combined nondominated points: **2**

## Limitations

- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, initialization mode, and total evaluation budget.
- Route diversity is limited to 7! = 5040 unique planet orders and does not ensure constraint feasibility or better objectives.
- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.
- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.
