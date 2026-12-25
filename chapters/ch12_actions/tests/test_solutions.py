"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "frames were made by [5, 0, 3, 3, 2]" in printed
    assert "flow times: [0.06, 0.2, 0.5]" in printed
    assert "delay of real clips: 0 - of shifted clips: 1" in printed
    assert "the larger strength helps the large picture more: True" in printed
