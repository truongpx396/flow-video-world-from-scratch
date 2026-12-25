"""Make all pictures of this chapter from its own code.

Run: python chapters/ch08_faster/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Three questions, and the techniques that answer them."""
    boxes = {
        "measure": (0, 1.2, "1. Where does\nthe time go?", None),
        "cheaper": (4, 1.2, "2. Can each step\nbe cheaper?", None),
        "teach": (8, 1.2, "3. Can each step\nteach more?", None),
        "clock": (0, 0, "stopwatch", NOISE),
        "tools": (4, 0, "smaller numbers\nfast attention\ncompilation\nlatents", DATA),
        "learn": (8, 0, "Muon\naverage of weights\ntrained features", MODEL),
    }
    ways = [("measure", "cheaper"), ("cheaper", "teach")]
    ways += [("measure", "clock"), ("cheaper", "tools"), ("teach", "learn")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(10, 3.6))


def main():
    names = iter(("profile", "rounded"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
