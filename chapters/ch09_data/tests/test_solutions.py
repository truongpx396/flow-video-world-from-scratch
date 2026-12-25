"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "frames: 40 | parts: [15, 25] | clips: [0, 1]" in printed
    assert "cuts found in the fade: []" in printed
    assert "change found in the fade: True" in printed
    assert "change found in a normal clip: False" in printed
    assert "looks like a copy: False" in printed
    assert "shifted copy found: True" in printed
    assert "another clip is a copy: False" in printed
