"""The worked solutions run, and their answers are right."""

from pathlib import Path

from tools.run_page import run_page


def test_solutions():
    results, _ = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    printed = "\n".join(text for _, text, _ in results)
    assert "frame 36 comes at 1.5 s, in sound token 112" in printed
    assert "in steps, this token looks 3.17 s too late" in printed
    assert "the example: 128 ms" in printed
    assert "the lazy model: 443 ms" in printed
    assert "its closest tones: [20, 10] ms" in printed
    assert "only the sound sees: most are in time: True" in printed
    assert "only the picture hears: most are in time: False" in printed
