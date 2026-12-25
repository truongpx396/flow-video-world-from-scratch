"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "tokens: 512, full: 262144, split: 36864" in printed
    assert "blocks: [1, 512, 96], nothing is lost: True" in printed
    assert "arrows only: True" in printed
    assert "with patterns: False" in printed
    print(printed)
