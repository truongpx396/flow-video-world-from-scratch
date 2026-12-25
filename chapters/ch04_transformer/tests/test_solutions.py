"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "tokens: 64, numbers per token: 192" in printed
    assert "answer: 9.0" in printed
    assert "only the past matters: True" in printed
    assert names["tokens"] == {2: 256, 4: 64, 8: 16}
    print(printed)
