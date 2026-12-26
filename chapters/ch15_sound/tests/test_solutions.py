"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "640 numbers per token, 75 tokens per second" in printed
    assert "20 times fewer, 3.125 tokens per frame" in printed
    assert "clean: [200, 440, 880]" in printed
    assert "with noise, all are too high: True" in printed
    assert "the sine wave helps: True" in printed
