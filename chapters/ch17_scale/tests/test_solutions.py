"""The worked solutions run, and their answers are right."""

import re
from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    sizes = [int(x) for x in re.findall(r": (\d+) million weights", printed)]
    clips = [int(x) for x in re.findall(r"weights, (\d+) clips", printed)]
    assert sizes[1] == sizes[0] > sizes[2] and clips[0] == 4 * clips[1]
    shares = [float(x) for x in re.findall(r"shares \[([\d.]+)", printed)]
    assert shares[0] > shares[2]
    assert "the best width: 48" in printed
