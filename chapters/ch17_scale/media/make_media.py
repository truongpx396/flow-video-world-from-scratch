"""Make all pictures of this chapter from its own code.

Run: python chapters/ch17_scale/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """From a budget to a large run, and three ways to do more with it."""
    names = ("budget", "calculate", "small runs", "large run")
    boxes = {name: (2.6 * number, 0, name, DATA) for number, name in enumerate(names)}
    tricks = {"experts\nby token": 1.3, "experts\nby noise": 3.9, "windows": 6.5}
    boxes |= {name: (x, -1.7, name, MODEL) for name, x in tricks.items()}
    ways = list(zip(names, names[1:], strict=False)) + [(name, "large run") for name in tricks]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(9, 3))


def main():
    names = iter(("shares",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
