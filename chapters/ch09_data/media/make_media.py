"""Make all pictures of this chapter from its own code.

Run: python chapters/ch09_data/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import BUG, DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """From a folder with files to clean groups of clips."""
    boxes = {
        "folder": (0, 1, "video files\n(messy)", BUG),
        "read": (2.1, 1, "read\n10 per second", None),
        "split": (4.2, 1, "split\nat cuts", None),
        "filter": (6.2, 1, "remove still\nclips, copies", None),
        "caption": (8.3, 1, "write\ncaptions", None),
        "group": (10.2, 1, "group\nby size", None),
        "clips": (12.2, 1, "clean clips", DATA),
        "report": (6.2, -0.3, "report: a reason for each removed clip", MODEL),
    }
    row = ["folder", "read", "split", "filter", "caption", "group", "clips"]
    ways = [*zip(row, row[1:], strict=False), ("filter", "report")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(13, 2.7))


def main():
    names = iter(("cut", "jumps"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
