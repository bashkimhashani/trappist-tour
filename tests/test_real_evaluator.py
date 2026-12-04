"""Optional integration check against the real, dependency-heavy evaluator."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("TRAPPIST_REAL_EVALUATOR") == "1",
                     "set TRAPPIST_REAL_EVALUATOR=1 to run the real evaluator smoke test")
class RealEvaluatorTests(unittest.TestCase):
    def test_example_fitness_and_submission_round_trip(self):
        # Use a fresh interpreter: other unit tests deliberately stub the UDP.
        script = r'''
import json
import math
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))
import run_experiments as experiment
problem = experiment.search.udp_module.udp
lower, upper = problem.get_bounds()
vector = problem.example()
assert experiment.checked_vector(vector, lower, upper) is not None
fitness = experiment.checked_fitness(problem.fitness(vector))
assert fitness is not None and all(math.isfinite(x) for x in fitness)
assert fitness[2] == 0 and fitness[3] <= 0
assert fitness[0] < 2500 and fitness[1] < 4000
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "submission.json"
    path.write_text(json.dumps([{"decisionVector": [vector], "problem": "trappist-tour", "challenge": "spoc-trappist-tour"}]), encoding="utf-8")
    assert experiment.verify_submission(path, problem, lower, upper) == 1
'''
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=str(ROOT),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
