"""Make all pictures of this chapter from its own code.

Run: python chapters/ch13_long_worlds/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Self-rollout training in one picture."""
    boxes = {
        "real": (0, 0, "real clip", DATA),
        "noisy": (2.8, 1.4, "with a little\nnoise", NOISE),
        "redraw": (5.6, 1.4, "the model finishes\neach frame after its\nown past", MODEL),
        "copy": (9, 1.4, "imperfect\ncopy", None),
        "learn": (9, -0.2, "read the copy\nas the past, and draw\nthe real frames", MODEL),
    }
    ways = [("real", "noisy"), ("noisy", "redraw"), ("redraw", "copy"), ("copy", "learn")]
    box_diagram(MEDIA / "overview.png", boxes, [*ways, ("real", "learn")], size=(11, 3.6))


def main():
    names = iter(("melting", "drift"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
