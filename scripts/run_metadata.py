"""Capture the environment needed to interpret an experiment."""

import subprocess
import sys
from importlib import metadata
from pathlib import Path


def reproducibility_metadata():
    root = Path(__file__).resolve().parents[1]
    result = {"python": sys.version, "dependencies": {}}
    for name in ("numpy", "matplotlib", "pygmo", "pykep"):
        try:
            result["dependencies"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result["dependencies"][name] = None
    try:
        result["git_revision"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL,
            universal_newlines=True).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(root), stderr=subprocess.DEVNULL,
            universal_newlines=True).strip())
    except (OSError, subprocess.CalledProcessError):
        result["git_revision"] = None
        result["git_dirty"] = None
    return result
