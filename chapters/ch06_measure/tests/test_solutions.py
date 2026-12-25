"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "distance: 9.0" in printed
    assert "by luck: 6.25%" in printed
    assert "real clip: 1.0, clip that changes its color: 0.5" in printed
    assert "a clip played backward: motion 1.0" in printed
    print(printed)
