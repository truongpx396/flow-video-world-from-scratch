"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "point: 1.0 velocity: 4.0" in printed
    assert "places: [-1.0, 1.0, 3.0]" in printed
    assert names["near_outline"](names["square_points"](500)) == 1
    assert names["near_outline"](names["dots"]) > 0.7  # the trained model draws a square
    print(printed)
