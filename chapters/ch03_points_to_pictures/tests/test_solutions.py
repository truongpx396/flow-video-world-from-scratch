"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "[2.0, 4.0]" in printed
    assert "guidance 3: 7.0" in printed
    assert "midpoint: 2.5" in printed
    assert names["errors"]["Heun"][-1] < names["errors"]["Euler"][-1]
    print(printed)
