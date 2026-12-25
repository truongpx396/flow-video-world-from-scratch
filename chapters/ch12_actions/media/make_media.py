"""Make all pictures of this chapter from its own code.

Run: python chapters/ch12_actions/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """How a button reaches the next frame."""
    boxes = {
        "button": (0, 1.8, 'your button,\nsuch as "up"', None),
        "time": (0, 0.6, "flow time", None),
        "sum": (2.6, 1.2, "add", None),
        "noise": (2.6, -0.4, "new frame,\nonly noise", NOISE),
        "past": (5.4, 2.2, "the past:\nfinished frames", DATA),
        "model": (5.4, 0.4, "video model", MODEL),
        "next": (8.4, 0.4, "next frame", DATA),
    }
    ways = [("button", "sum"), ("time", "sum"), ("sum", "model"), ("noise", "model")]
    ways += [("past", "model"), ("model", "next"), ("next", "past", "", 0.3)]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(10, 4))


def main():
    names = iter(("noisy", "four", "late"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
