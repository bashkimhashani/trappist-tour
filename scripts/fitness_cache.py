"""Per-run, exact fitness memoization and evaluation accounting."""

import math
import time
from collections import OrderedDict
from numbers import Real


def add_cache_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fitness-cache", dest="fitness_cache", action="store_true",
                       help="enable the per-run exact fitness cache")
    group.add_argument("--no-fitness-cache", dest="fitness_cache", action="store_false",
                       help="disable the fitness cache (default)")
    parser.set_defaults(fitness_cache=False)
    parser.add_argument("--fitness-cache-size", type=positive_size, default=10000,
                        help="maximum cached vectors (default: 10000)")


def positive_size(value):
    import argparse
    try:
        size = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("cache size must be a positive integer")
    if size < 1:
        raise argparse.ArgumentTypeError("cache size must be a positive integer")
    return size


class FitnessCache:
    """Wrap one evaluator for one sequential run; never cache failed results."""

    def __init__(self, problem, enabled=False, max_size=10000):
        if max_size < 1:
            raise ValueError("max_size must be positive")
        self.problem = problem
        self.enabled = enabled
        self.max_size = max_size
        self._entries = OrderedDict()
        self._requested = 0
        self._calls = 0
        self._hits = 0
        self._failures = 0
        self._started = time.perf_counter()

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def fitness(self, vector):
        self._requested += 1
        # Keep the original numeric values without conversion or rounding. The
        # extra bit distinguishes positive and negative zero.
        key = (tuple((value, math.copysign(1.0, value) < 0 if value == 0 else False)
                     for value in vector) if self.enabled else None)
        if self.enabled and key in self._entries:
            self._hits += 1
            self._entries.move_to_end(key)
            result_type, values = self._entries[key]
            return result_type(values)

        self._calls += 1
        try:
            result = self.problem.fitness(vector)
        except Exception:
            self._failures += 1
            raise

        try:
            valid = (isinstance(result, (list, tuple)) and len(result) == 4
                     and all(isinstance(value, Real) and not isinstance(value, bool) for value in result)
                     and all(math.isfinite(float(value)) for value in result))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            self._failures += 1
        elif self.enabled:
            self._entries[key] = (type(result), tuple(result))
            if len(self._entries) > self.max_size:
                self._entries.popitem(last=False)
        return result

    def stats(self):
        return {
            "requested_evaluations": self._requested,
            "evaluator_calls": self._calls,
            "cache_hits": self._hits,
            "evaluator_failures": self._failures,
            "elapsed_seconds": time.perf_counter() - self._started,
        }
