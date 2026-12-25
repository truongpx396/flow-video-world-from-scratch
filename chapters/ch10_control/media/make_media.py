"""Make all pictures of this chapter from its own code.

Run: python chapters/ch10_control/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """A prompt and a picture on their way into the model."""
    boxes = {
        "prompt": (0, 1.2, "“a red ball,\nfast”", DATA),
        "table": (2.2, 1.2, "word table\n1 2 6 10 5", None),
        "reader": (4.5, 1.2, "text reader", MODEL),
        "picture": (0, 0, "starting\npicture", DATA),
        "frames": (3.3, 0, "picture + noise\nfor the other frames", NOISE),
        "model": (7, 0.6, "video model", MODEL),
        "clip": (9.2, 0.6, "new clip", DATA),
    }
    ways = [("prompt", "table"), ("table", "reader"), ("reader", "model"), ("picture", "frames")]
    ways += [("frames", "model"), ("model", "clip")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(11, 2.9))


def main():
    names = iter(("continue", "never_dropped"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
