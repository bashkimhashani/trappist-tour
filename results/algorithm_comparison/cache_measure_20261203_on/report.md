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
    1,
    2
  ],
  "evaluation_budget": 600,
  "population_size": 12,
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
  "encoding": "27 continuous values followed by a permutation of planet IDs 0-6",
  "fitness_cache": true,
  "fitness_cache_size": 10000
}
```

## Results

| Algorithm | Run | Seed | Initial routes | Requests | Evaluator calls | Cache hits | Evaluator failures | Elapsed (s) | Feasible evaluations | Local-search evaluations | Hypervolume |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nsga2 | 1 | 0 | 12 | 600 | 581 | 19 | 0 | 0.302 | 14 | 0 | 125682.387 |
| hybrid | 1 | 0 | 12 | 600 | 578 | 22 | 0 | 0.304 | 18 | 144 | 104684.220 |
| nsga2 | 2 | 1 | 12 | 600 | 590 | 10 | 0 | 0.612 | 19 | 0 | 116532.084 |
| hybrid | 2 | 1 | 12 | 600 | 591 | 9 | 0 | 1.299 | 22 | 144 | 66232.830 |
| nsga2 | 3 | 2 | 12 | 600 | 575 | 25 | 0 | 0.962 | 24 | 0 | 116022.757 |
| hybrid | 3 | 2 | 12 | 600 | 586 | 14 | 0 | 0.733 | 20 | 144 | 188907.375 |

| Algorithm | Mean hypervolume | Mean feasible evaluations |
|---|---:|---:|
| hybrid | 119941.475 | 20.00 |
| nsga2 | 119412.409 | 19.00 |

Combined nondominated points: **2**

## Limitations

- Baseline and hybrid share the evaluator, encoding, seeds, initial example, population size, initialization mode, and total evaluation budget.
- Route diversity is limited to 7! = 5040 unique planet orders and does not ensure constraint feasibility or better objectives.
- Local search samples only its configured number of neighbors at configured intervals; it does not enumerate all swap, insertion, reversal, or real-parameter moves.
- This is a configurable comparison, not a statistical significance test or hyperparameter study; recorded results should be used before making performance claims.
