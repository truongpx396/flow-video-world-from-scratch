"""The worked solutions run as a script, and their answers are right."""

import subprocess
import sys
from pathlib import Path


def test_solutions():
    file = Path(__file__).resolve().parents[1] / "solutions.py"
    done = subprocess.run([sys.executable, str(file)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert "talking: 40 ms" in done.stdout
    assert "8 cards: 76% with a shared batch, 96% with a full batch each" in done.stdout
    assert "simple: 6.0 | right: 5.0" in done.stdout
    assert "the same weights: True" in done.stdout
