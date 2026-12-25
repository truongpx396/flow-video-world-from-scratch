"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "65, then 45 milliseconds: 2.2 times faster" in printed
    assert "the normal model grows much faster: True" in printed
    assert "5 rounds are enough for nearly all directions: True" in printed
