"""Make all pictures of this chapter from its own code.

Run: python chapters/ch19_finetune/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """First a new object with small tables, then a judge."""
    boxes = {
        "finished": (0, 0, "finished model", MODEL),
        "tables": (3, 0, "+ small tables", MODEL),
        "pairs": (6, 0, "pairs of\nnew clips", DATA),
        "tuned": (9, 0, "tuned model", MODEL),
        "few": (3, -1.7, "few clips of\na new object", DATA),
        "judge": (6, -1.7, "judge", DATA),
    }
    ways = [("finished", "tables"), ("tables", "pairs"), ("pairs", "tuned"), ("few", "tables"),
            ("judge", "pairs")]  # fmt: skip
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(9.5, 3))


def main():
    names = iter(("judge",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
