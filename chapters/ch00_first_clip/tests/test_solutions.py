"""The worked solutions run, and their answers are right."""

from pathlib import Path

from flowworld.world.scores import score_asked
from tools.run_page import run_page


def test_solutions():
    _, names = run_page(Path(__file__).resolve().parents[1] / "solutions.py")
    shape = {steps: scores["shape"] for steps, scores in names["scores"].items()}
    assert max(shape[1], shape[2]) < 0.3 < shape[4] < shape[10]
    assert abs(shape[10] - shape[20]) < 0.1  # more steps hardly help
    assert names["scores"][20]["motion"] < 0.9  # the motion stays wrong
    triangle = names["LABELS"].index("white triangle")
    first, second, third = (score_asked(clip[None], [triangle]) for clip in names["triangles"])
    assert second["steady"] > max(first["steady"], third["steady"])
    assert second["motion"] < 0.5  # it flies in a curve
