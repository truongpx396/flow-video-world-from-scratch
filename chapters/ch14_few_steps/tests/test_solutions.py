"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "slow: 10 questions, 12.5 frames per second" in printed
    assert "2 steps: 3 questions, 41.7 frames per second" in printed
    assert "1 spots: good with 20 steps: True, good with 1 step: True" in printed
    for spots in (2, 3, 6):
        assert f"{spots} spots: good with 20 steps: True, good with 1 step: False" in printed
    assert "critic rate 0: many good dots: False, all spots: False" in printed
    assert "critic rate 0.01: many good dots: True, all spots: False" in printed
    assert "critic rate 1: many good dots: True, all spots: True" in printed
