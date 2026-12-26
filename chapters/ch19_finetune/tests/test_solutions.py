"""The worked solutions run, and their answers are right."""

import re
from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "131072 weights, 0.8%" in printed and "loss: 0.049" in printed
    all_colors, only_red = map(float, re.findall(r"error ([\d.]+) on", printed))
    assert only_red > 1.1 * all_colors
    assert "random pairs are the slowest: True" in printed
    rows = re.findall(r"speed (-?[\d.]+), shaking (-?[\d.]+)", printed)
    assert len(rows) == 3 and all(0 < float(y) < 0.25 and 0 < float(x) < 1 for x, y in rows)
