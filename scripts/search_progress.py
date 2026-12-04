"""Serializable, per-request diagnostics for budgeted optimizer runs."""

REFERENCE = (2500.0, 4000.0)
REAL_VARIABLES = 27


def record_evaluation(stats, item, problem):
    """Record the scoring front and diversity after one candidate request."""
    front = stats.setdefault("_diagnostic_front", [])
    routes = stats.setdefault("_diagnostic_routes", {})
    stats.setdefault("constraint_feasible_evaluations", 0)
    if item is not None:
        route = ",".join(str(int(value)) for value in item.vector[REAL_VARIABLES:])
        routes[route] = True
        if item.feasible:
            stats["constraint_feasible_evaluations"] += 1
            if item.dv < REFERENCE[0] and item.mission_time < REFERENCE[1]:
                point = [item.dv, item.mission_time]
                if not any(p[0] <= point[0] and p[1] <= point[1] for p in front):
                    front[:] = [p for p in front if not (point[0] <= p[0] and point[1] <= p[1])]
                    front.append(point)
    ordered = sorted(front)
    previous_time = REFERENCE[1]
    area = 0.0
    for dv, duration in ordered:
        area += (REFERENCE[0] - dv) * (previous_time - duration)
        previous_time = duration
    progress = stats.setdefault("progress", [])
    progress.append({
        "requested_evaluations": stats["evaluations"],
        "evaluator_calls": problem.stats()["evaluator_calls"] if hasattr(problem, "stats") else stats["evaluations"],
        "hypervolume": area,
        "front_size": len(front),
        "distinct_routes": len(routes),
        "constraint_feasible_evaluations": stats["constraint_feasible_evaluations"],
        "scoring_eligible_evaluations": stats["feasible_evaluations"],
        "dv_spread": max((p[0] for p in front), default=0.0) - min((p[0] for p in front), default=0.0),
        "time_spread": max((p[1] for p in front), default=0.0) - min((p[1] for p in front), default=0.0),
    })
