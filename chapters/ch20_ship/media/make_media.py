"""Make all pictures of this chapter from its own code.

Run: python chapters/ch20_ship/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Smaller, less work, and shown at once."""
    boxes = {
        "finished": (0, 0, "finished model", MODEL),
        "small": (3, 0, "fewer bits", MODEL),
        "cache": (5.7, 0, "reuse\nbetween steps", MODEL),
        "first": (8.7, 0, "frame 1", DATA),
        "second": (10.6, 0, "frame 2", DATA),
        "viewer": (9.65, -1.6, "viewer", DATA),
    }
    ways = [("finished", "small"), ("small", "cache"), ("cache", "first"), ("first", "second"),
            ("first", "viewer"), ("second", "viewer")]  # fmt: skip
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(9.5, 2.8))


def main():
    names = iter(("flicker",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
