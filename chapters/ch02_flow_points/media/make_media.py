"""Make all pictures of this chapter from its own code.

Run: python chapters/ch02_flow_points/media/make_media.py [MOVIE]
MOVIE is `samples/movie.gif` of a run with laptop.toml and seed 0. It becomes preview.gif.
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.run_page import run_page  # noqa: E402

NOISE, DATA, MODEL, ARROW, TEXT = "#E69F00", "#0072B2", "#009E73", "#CC79A7", "#404040"


def path_diagram():
    """The example of section 2: from noise 2 to data 6, with the point 3 at t = 0.25."""
    figure, axis = plt.subplots(figsize=(7, 2.3))
    axis.plot([2, 6], [0, 0], color=TEXT, linewidth=1, linestyle=":")
    arrow = {"arrowstyle": "-|>", "color": ARROW, "linewidth": 3, "mutation_scale": 20}
    axis.annotate("", xy=(5.85, 0), xytext=(2.1, 0), arrowprops=arrow)
    axis.scatter([2], [0], s=260, color=NOISE, marker="o", zorder=3)
    axis.scatter([6], [0], s=260, color=DATA, marker="s", zorder=3)
    axis.scatter([3], [0], s=160, color=TEXT, marker="D", zorder=3)
    for x, text in ((2, "noise = 2\nt = 0"), (3, "x_t = 3\nt = 0.25"), (6, "data = 6\nt = 1")):
        axis.text(x, -0.35, text, ha="center", va="top", color=TEXT, fontsize=11)
    axis.text(4, 0.2, "velocity = data - noise = 4", ha="center", color=TEXT, fontsize=12)
    axis.set(xlim=(1.4, 6.6), ylim=(-1.1, 0.6))
    axis.axis("off")
    figure.savefig(MEDIA / "path.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def crossing_diagram():
    """Two paths cross. The model sees only the place, so it learns the average arrow."""
    figure, axis = plt.subplots(figsize=(7, 3.6))
    for start, end, name in (((0, 0), (6, 3), "eye"), ((0, 3), (6, 0), "mouth")):
        axis.plot(*zip(start, end, strict=True), color=TEXT, linewidth=1, linestyle=":")
        axis.scatter(*start, s=220, color=NOISE, marker="o", zorder=3)
        axis.scatter(*end, s=220, color=DATA, marker="s", zorder=3)
        axis.text(start[0] - 0.3, start[1], "noise", ha="right", va="center", color=TEXT)
        axis.text(end[0] + 0.3, end[1], name, ha="left", va="center", color=TEXT)
    tips = (((4.9, 2.45), ARROW, 2), ((4.9, 0.55), ARROW, 2), ((4.9, 1.5), MODEL, 5))
    for tip, color, width in tips:
        arrow = {"arrowstyle": "-|>", "color": color, "linewidth": width, "mutation_scale": 18}
        axis.annotate("", xy=tip, xytext=(3, 1.5), arrowprops=arrow)
    axis.scatter([3], [1.5], s=110, color=TEXT, marker="D", zorder=4)
    axis.text(3, 1.95, "same place,\nsame time", ha="center", va="bottom", color=TEXT)
    axis.text(5.05, 1.5, "the model's answer:\nthe average", ha="left", va="center", color=TEXT)
    axis.set(xlim=(-1, 7.4), ylim=(-0.4, 3.4))
    axis.axis("off")
    figure.savefig(MEDIA / "crossing.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def field_movie(model, sample, steps=20):
    """The model's arrows on a grid, and dots that follow them."""
    line = torch.linspace(-2.6, 2.6, 14)
    grid = torch.cartesian_prod(line, line)
    noise = torch.randn(400, 2, generator=torch.Generator().manual_seed(1))
    pictures = []
    for i, dots in enumerate(sample(model, noise, steps)):
        with torch.no_grad():
            arrows = model(grid, torch.full((len(grid),), min(i, steps - 1) / steps))
        length = arrows.norm(dim=1, keepdim=True)
        arrows = arrows / length * length.clamp(max=2.5)  # keep long arrows readable
        figure, axis = plt.subplots(figsize=(4.2, 4.5))
        axis.quiver(*grid.T, *arrows.T, color=ARROW, scale=30, width=0.005)
        axis.scatter(*dots.T, s=5, color=MODEL)
        axis.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
        axis.set_title(f"flow time t = {i / steps:.2f}")
        figure.tight_layout()
        figure.canvas.draw()
        pictures.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("P"))
        plt.close(figure)
    waits = [1200] + [160] * (steps - 1) + [2500]
    pictures[0].save(
        MEDIA / "field.gif", save_all=True, append_images=pictures[1:], duration=waits, loop=0
    )


def main():
    if len(sys.argv) > 1:
        shutil.copy(sys.argv[1], MEDIA / "preview.gif")
    names = iter(("data", "steps", "backwards"))  # in the order of the page
    _, page = run_page(
        MEDIA.parent / "main.py", lambda figure: figure.savefig(MEDIA / f"{next(names)}.png")
    )
    path_diagram()
    crossing_diagram()
    field_movie(page["model"], page["sample"])


if __name__ == "__main__":
    main()
