"""Make all pictures of this chapter from its own code.

Run: python chapters/ch03_points_to_pictures/media/make_media.py [MOVIE]
MOVIE is `samples/movie.gif` of a run with laptop.toml and seed 0. It becomes preview.gif.
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.run_page import run_page  # noqa: E402

NOISE, DATA, MODEL, ARROW = "#E69F00", "#0072B2", "#009E73", "#CC79A7"
TEXT = "#404040"


def unet_diagram():
    """Down to small pictures, up again, and two shortcuts."""
    figure, axis = plt.subplots(figsize=(7.4, 4))
    boxes = (  # place, height, color, text, ink
        ((0, 2), 1.5, NOISE, "noisy\npicture\n32 × 32", "black"),
        ((1.7, 1), 1.0, MODEL, "16 × 16", "white"),
        ((3.4, 0), 0.6, MODEL, "8 × 8", "white"),
        ((5.1, 1), 1.0, MODEL, "16 × 16", "white"),
        ((6.8, 2), 1.5, ARROW, "velocity\n32 × 32", "black"),
    )
    for (x, y), height, color, text, ink in boxes:
        box = {"facecolor": color, "edgecolor": TEXT}
        axis.add_patch(plt.Rectangle((x - 0.75, y - height / 2), 1.5, height, **box))
        axis.text(x, y, text, ha="center", va="center", color=ink, fontsize=11)
    down = {"arrowstyle": "-|>", "color": TEXT, "linewidth": 2, "mutation_scale": 16}
    for start, end in (
        ((0.75, 1.7), (1.3, 1.55)),
        ((2.45, 0.65), (3.0, 0.33)),
        ((3.8, 0.33), (4.35, 0.65)),
        ((5.5, 1.55), (6.05, 1.7)),
    ):
        axis.annotate("", xy=end, xytext=start, arrowprops=down)
    dotted = down | {"linestyle": ":", "color": DATA}
    for left, right, y in ((0.8, 6.0, 2.45), (2.5, 4.3, 1.1)):
        axis.annotate("", xy=(right, y), xytext=(left, y), arrowprops=dotted)
        axis.text((left + right) / 2, y + 0.08, "shortcut", ha="center", color=TEXT, fontsize=11)
    axis.set(xlim=(-0.9, 7.7), ylim=(-0.4, 3))
    axis.axis("off")
    figure.savefig(MEDIA / "unet.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def main():
    if len(sys.argv) > 1:
        shutil.copy(sys.argv[1], MEDIA / "preview.gif")
    names = iter(("data", "first", "too_strong"))  # in the order of the page
    run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    unet_diagram()


if __name__ == "__main__":
    main()
