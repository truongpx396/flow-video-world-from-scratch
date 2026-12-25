"""Make all pictures of this chapter from its own code.

Run: python chapters/ch01_just_enough/media/make_media.py [MOVIE]
MOVIE is `samples/movie.gif` of a run with smoke.toml and seed 0. It becomes preview.gif.
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.run_page import run_page  # noqa: E402

NOISE, DATA, MODEL, ARROW = "#E69F00", "#0072B2", "#009E73", "#CC79A7"
BUG, TEXT = "#A32A00", "#404040"


def loop_diagram():
    """The four steps of training, in a circle."""
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    boxes = (
        ((0, 1), NOISE, "guess", "black"),
        ((1.9, 0), BUG, "loss:\nhow wrong?", "white"),
        ((0, -1), ARROW, "gradient:\nwhich way?", "black"),
        ((-1.9, 0), MODEL, "change the\nweights a little", "white"),
    )
    for (x, y), color, text, ink in boxes:
        style = {"boxstyle": "round,pad=0.5", "facecolor": color, "edgecolor": TEXT}
        axis.text(x, y, text, ha="center", va="center", color=ink, fontsize=12, bbox=style)
    ends = (
        ((0.6, 0.95), (1.8, 0.42)),
        ((1.8, -0.42), (0.75, -0.95)),
        ((-0.75, -0.95), (-1.8, -0.42)),
        ((-1.8, 0.42), (-0.6, 0.95)),
    )
    for start, end in ends:
        arrow = {"arrowstyle": "-|>", "color": TEXT, "linewidth": 2, "mutation_scale": 18}
        axis.annotate(
            "", xy=end, xytext=start, arrowprops=arrow | {"connectionstyle": "arc3,rad=-0.25"}
        )
    axis.set(xlim=(-3, 3), ylim=(-1.5, 1.5))
    axis.axis("off")
    figure.savefig(MEDIA / "loop.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def valley_diagram():
    """The loss (2 * weight - 6)^2 of the page, and five steps with learning rate 0.05."""
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    weights = np.linspace(0.6, 5.4, 100)
    axis.plot(weights, (2 * weights - 6) ** 2, color=TEXT, linewidth=2)
    dots = [1.0]
    for _ in range(5):
        dots.append(dots[-1] - 0.05 * 4 * (2 * dots[-1] - 6))
    heights = [(2 * weight - 6) ** 2 for weight in dots]
    for i in range(4):
        arrow = {"arrowstyle": "-|>", "color": ARROW, "linewidth": 3, "mutation_scale": 16}
        ends = {"xy": (dots[i + 1], heights[i + 1]), "xytext": (dots[i], heights[i])}
        axis.annotate("", **ends, arrowprops=arrow)
    axis.scatter(dots[0], heights[0], s=160, color=NOISE, zorder=3)
    axis.scatter(dots[1:-1], heights[1:-1], s=60, color=TEXT, zorder=3)
    axis.scatter(3, 0, s=160, marker="s", color=DATA, zorder=4)
    axis.text(1.15, 16.3, "start: weight 1, loss 16", color=TEXT, fontsize=11)
    axis.text(3, 6, "goal: weight 3, loss 0", color=TEXT, fontsize=11, ha="center")
    axis.set(xlabel="weight", ylabel="loss", ylim=(-1.2, 19))
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(MEDIA / "valley.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def main():
    if len(sys.argv) > 1:
        shutil.copy(sys.argv[1], MEDIA / "preview.gif")
    names = iter(("painted", "too_fast"))  # in the order of the page
    run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    loop_diagram()
    valley_diagram()


if __name__ == "__main__":
    main()
