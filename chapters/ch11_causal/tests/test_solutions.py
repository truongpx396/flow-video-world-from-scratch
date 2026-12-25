"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "frame 9 looks at [6, 7, 8, 9]" in printed
    assert "with notes: 9 - without notes: 45" in printed
    assert "causal model: [0, 1, 2, 3, 4, 5, 6, 7]" in printed
    assert "chapter 05:   [0, 0, 0, 0, 0, 0, 0, 0]" in printed
    assert "frames in the notes: [0, 1, 8, 9, 10, 11]" in printed
