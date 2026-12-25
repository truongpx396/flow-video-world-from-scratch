"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "less than half after 35 frames" in printed
    assert "frame 21 looks at [8, 12, 16, 18, 19, 20, 21]" in printed
    assert "notes: 32 and 14" in printed
    assert "never asks again: True True" in printed
    assert "a bad rule: False" in printed
    assert "fewer lost pictures: True - most are clean: True" in printed
