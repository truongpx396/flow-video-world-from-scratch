"""The worked solutions run, and their answers are right."""

import re
from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert re.findall(r"([\d.]+) GB, fits: (\w+)", printed) == [
        ("28.0", "False"),
        ("15.8", "True"),
        ("8.8", "True"),
    ]
    mistakes = [int(x) for x in re.findall(r"(\d+)% mistake", printed)]
    assert mistakes == sorted(mistakes) and mistakes[-1] > 2 * mistakes[0]
    assert "SmallLinear agrees with groups of 16: True" in printed
    assert "closest to the original: LineCache" in printed
