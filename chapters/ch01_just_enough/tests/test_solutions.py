"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "guess: 6.0 loss: 9.0 gradient: -18.0 new weight: 2.9" in printed
    assert names["loss_of_ball"] < 0.01
    assert max(names["ranges"][5e-3]) < min(names["ranges"][5e-1])
    print(printed)
