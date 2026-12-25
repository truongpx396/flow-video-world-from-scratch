"""Make all pictures of this chapter from its own code.

Run: python chapters/ch05_video/media/make_media.py [MOVIE]
MOVIE is `samples/movie.gif` of a run with laptop.toml and seed 0. It becomes preview.gif.
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.run_page import run_page  # noqa: E402

NOISE, DATA, ARROW, TEXT = "#E69F00", "#0072B2", "#CC79A7", "#404040"


def split_diagram():
    """Space: one patch and its own frame. Time: one patch and the same place in all frames."""
    figure, (space, time) = plt.subplots(
        1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": (1, 3.2)}
    )
    here = (1, 2)  # column and row of the patch that looks around

    def frame(axis, left, colored):
        for column in range(4):
            for row in range(4):
                place = (column, row)
                color = NOISE if place == here and left == 0 else colored(place)
                box = {"facecolor": color, "edgecolor": TEXT, "linewidth": 0.8}
                axis.add_patch(plt.Rectangle((left + column, 3 - row), 1, 1, **box))

    frame(space, 0, lambda place: DATA)
    space.set(title="space: my own frame", xlim=(-0.2, 4.2), ylim=(-0.8, 4.2), aspect="equal")
    for number in range(4):
        frame(time, 4.8 * number, lambda place: DATA if place == here else "white")
        time.text(4.8 * number + 2, -0.55, f"frame {number}", ha="center", color=TEXT)
        if number:
            arrow = {"arrowstyle": "-|>", "color": ARROW, "linewidth": 2, "mutation_scale": 14}
            bend = {"connectionstyle": "arc3,rad=-0.3"}
            ends = {"xy": (4.8 * number + 1.5, 2), "xytext": (1.5, 2)}
            time.annotate("", **ends, arrowprops=arrow | bend)
    time.set(title="time: my place in all frames", xlim=(-0.2, 18.8), ylim=(-0.8, 4.9))
    time.set_aspect("equal")
    for axis in (space, time):
        axis.axis("off")
    figure.savefig(MEDIA / "split.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def main():
    if len(sys.argv) > 1:
        shutil.copy(sys.argv[1], MEDIA / "preview.gif")
    names = iter(("data", "by_heart", "no_time"))  # in the order of the page
    run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    split_diagram()


if __name__ == "__main__":
    main()
