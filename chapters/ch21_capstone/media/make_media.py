"""Make all pictures of this chapter from its own code.

Run: python chapters/ch21_capstone/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """The seven stages, and what each one leaves for the next."""
    names = ("data", "compress", "base", "world", "sound", "fast", "score")
    small = "small clips\nand sound"
    texts = ("all clips", small, "videos", "+ buttons", "+ sound", "+ speed", "report\ncard")
    boxes, notes = {}, []
    for number, (name, text) in enumerate(zip(names, texts, strict=True)):
        color = MODEL if name in ("base", "world", "sound", "fast") else DATA
        boxes[name] = (1.7 * number, 0, name, color)
        notes.append((1.7 * number, -0.95, text))
    ways = list(zip(names, names[1:], strict=False))
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(11, 2.2), notes=notes)


def main():
    names = iter(("stale",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
