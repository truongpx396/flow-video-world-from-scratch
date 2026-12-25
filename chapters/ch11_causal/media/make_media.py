"""Make all pictures of this chapter from its own code.

Run: python chapters/ch11_causal/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """One round of a rollout."""
    boxes = {
        "start": (0, 1.2, "starting\npicture", DATA),
        "past": (3, 1.2, "the past:\nnotes about\nfinished frames", None),
        "noise": (3, -0.4, "new frame,\nonly noise", NOISE),
        "model": (6, 0.4, "video model", MODEL),
        "next": (8.8, 0.4, "next finished\nframe", DATA),
    }
    ways = [("start", "past", "read"), ("past", "model"), ("noise", "model")]
    ways += [("model", "next", "draw"), ("next", "past", "read it, then draw the next one", 0.35)]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(10, 4))


def cache():
    """Drawing and reading."""
    boxes = {
        "old": (0, 1.4, "notes of frames\n0, 1, and 2", None),
        "new": (0, 0, "noisy frame 3", NOISE),
        "draw": (3, 0.7, "draw", MODEL),
        "three": (5.6, 0.7, "finished\nframe 3", DATA),
        "read": (8.2, 0.7, "read once", MODEL),
        "more": (11, 0.7, "notes of frames\n0, 1, 2, and 3", None),
    }
    ways = [("old", "draw"), ("new", "draw"), ("draw", "three"), ("three", "read")]
    box_diagram(MEDIA / "cache.png", boxes, [*ways, ("read", "more")], size=(12, 2.9))


def main():
    names = iter(("leaky",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()
    cache()


if __name__ == "__main__":
    main()
