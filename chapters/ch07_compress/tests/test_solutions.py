"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "clip: 218972160, latent: 3548160, about 62 times smaller" in printed
    assert "the trained network loses less: True" in printed
    assert "with noise:" in printed and "without noise:" in printed
    print(printed)
