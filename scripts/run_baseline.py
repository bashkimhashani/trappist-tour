"""Run a small random-search baseline for the TRAPPIST Tour challenge."""

from __future__ import annotations

import json
import math
import random
import sys
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trappist_tour import udp as udp_module  # noqa: E402


NUM_RANDOM_CANDIDATES = 30
MAX_SUBMISSIONS = 100
SEED = 0


def make_random_candidate(
    lower_bounds: List[float], upper_bounds: List[float], rng: random.Random
) -> List[float]:
    """Sample the 27 continuous values and append a random planet order."""
    continuous = [
        rng.uniform(lower, upper)
        for lower, upper in zip(lower_bounds[:27], upper_bounds[:27])
    ]
    sequence = list(range(7))
    rng.shuffle(sequence)
    return continuous + sequence


def is_feasible_result(result: Any) -> bool:
    """Return whether an evaluator result has the required shape and limits."""
    if not isinstance(result, (list, tuple)) or len(result) != 4:
        return False

    dv, mission_time, eq_constraint, ineq_constraint = result
    if not all(
        isinstance(value, Real) and math.isfinite(value)
        for value in result
    ):
        return False
    return (
        eq_constraint == 0
        and ineq_constraint <= 0
        and dv < 2500
        and mission_time < 4000
    )


def nondominated(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep candidates that are not dominated in (DV, mission_time)."""
    front = []
    for candidate in candidates:
        objectives = candidate["objectives"]
        dominated = any(
            all(a <= b for a, b in zip(other["objectives"], objectives))
            and any(a < b for a, b in zip(other["objectives"], objectives))
            for other in candidates
        )
        if not dominated:
            front.append(candidate)
    return front


def main() -> None:
    problem = udp_module.udp
    lower_bounds, upper_bounds = problem.get_bounds()
    if len(lower_bounds) != 34 or len(upper_bounds) != 34:
        raise ValueError("Expected 27 continuous bounds and 7 planet bounds")
    rng = random.Random(SEED)

    candidates = [problem.example()]
    candidates.extend(
        make_random_candidate(lower_bounds, upper_bounds, rng)
        for _ in range(NUM_RANDOM_CANDIDATES)
    )

    accepted: List[Dict[str, Any]] = []
    for vector in candidates:
        try:
            result = problem.fitness(vector)
        except Exception as error:  # Evaluator failures should not stop the search.
            print(f"Skipping evaluator failure: {error}")
            continue

        if not is_feasible_result(result):
            continue

        dv, mission_time, _, _ = result
        accepted.append(
            {
                "decisionVector": [float(value) for value in vector],
                "objectives": (float(dv), float(mission_time)),
            }
        )

    front = nondominated(accepted)[:MAX_SUBMISSIONS]
    output = [
        {
            "decisionVector": [candidate["decisionVector"] for candidate in front],
            "problem": "trappist-tour",
            "challenge": "spoc-trappist-tour",
        }
    ]

    output_path = PROJECT_ROOT / "results" / "baseline_front.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(front)} nondominated candidates to {output_path}")


if __name__ == "__main__":
    main()
