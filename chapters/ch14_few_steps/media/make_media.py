"""Make all pictures of this chapter from its own code.

Run: python chapters/ch14_few_steps/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Distillation in one picture."""
    boxes = {
        "noise": (0, 0, "noise", NOISE),
        "student": (2.2, 0, "fast student\n1 or 2 steps", MODEL),
        "fake": (4.8, 0, "its\nresult", None),
        "noisy": (6.9, 0, "with some\nnoise", NOISE),
        "teacher": (9.6, 1, "slow teacher:\nits best guess", MODEL),
        "critic": (9.6, -1, "critic:\nits best guess", MODEL),
        "push": (12.6, 0, "difference\n= push", DATA),
    }
    ways = [("noise", "student"), ("student", "fake"), ("fake", "noisy"), ("noisy", "teacher")]
    ways += [("noisy", "critic"), ("teacher", "push"), ("critic", "push")]
    ways += [("push", "student", "", 0.42)]
    notes = [(7.4, 2.75, "move the result in this direction")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(12, 4.4), notes=notes)


def main():
    names = iter(("student", "lazy"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
