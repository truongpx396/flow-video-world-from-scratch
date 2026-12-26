"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "{'A': 1.06, 'B': 2.71}" in printed
    assert "average wait in world A: 92 ms" in printed
    assert "the sound of the step before: most beeps are there: True" in printed
    assert "the sound of the step after: most beeps are there: False" in printed
    assert "first start: ['clips', 'model', 'card']" in printed
    assert "second start: []" in printed
    assert "other clips: ['model'" in printed
