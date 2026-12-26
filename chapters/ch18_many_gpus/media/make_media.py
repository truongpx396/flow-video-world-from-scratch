"""Make all pictures of this chapter from its own code.

Run: python chapters/ch18_many_gpus/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Two workers, two parts of the data, and one average."""
    boxes, ways = {}, []
    for number, height in ((0, 0.0), (1, -1.7)):
        names = [f"clips {number}", f"worker {number}", f"gradient {number}", f"same step {number}"]
        labels = ["clips A" if number == 0 else "clips B", f"worker {number}", "gradients",
                  "same step"]  # fmt: skip
        for name, label, x in zip(names, labels, (0, 2.4, 4.8, 9.6), strict=True):
            kind = DATA if name.startswith("clips") else MODEL
            boxes[name] = (x, height, label, kind)
        ways += [(names[0], names[1]), (names[1], names[2]), (names[2], "average")]
        ways.append(("average", names[3]))
    boxes["average"] = (7.2, -0.85, "average", DATA)
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(9.5, 3))


def main():
    names = iter(("same_data",))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()


if __name__ == "__main__":
    main()
