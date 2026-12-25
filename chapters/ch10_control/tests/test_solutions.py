"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "guidance 0: 0.2\nguidance 1: 0.5\nguidance 2: 0.8\nguidance 5: 1.7" in printed
    assert "cross-attention has the most weights: True" in printed
    assert "the last frame is kept: True" in printed
    assert "the clip leads there: True" in printed
