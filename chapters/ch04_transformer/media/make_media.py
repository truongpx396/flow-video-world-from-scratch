"""Make all pictures of this chapter from its own code.

Run: python chapters/ch04_transformer/media/make_media.py [MOVIE]
MOVIE is `samples/movie.gif` of a run with laptop.toml and seed 0. It becomes preview.gif.
"""

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from flowworld.world.clip import make_clip  # noqa: E402
from tools.run_page import run_page  # noqa: E402

MODEL, ARROW, TEXT = "#009E73", "#CC79A7", "#404040"


def tokens_diagram():
    """A picture becomes a row of tokens, and one token looks at the others."""
    clip = make_clip(11)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9, 2.9), gridspec_kw={"width_ratios": (1, 2.4)}
    )
    left.imshow(clip.frames[0])
    for line in range(0, 33, 4):
        left.axvline(line - 0.5, color="white", linewidth=0.6)
        left.axhline(line - 0.5, color="white", linewidth=0.6)
    left.set(xticks=[], yticks=[], title="8 × 8 patches")
    names = ("token 1", "token 2", "token 3", "...", "token 64")
    for x, name in enumerate(names):
        box = {"facecolor": MODEL, "edgecolor": TEXT}
        if name != "...":
            right.add_patch(plt.Rectangle((x - 0.46, -0.25), 0.92, 0.5, **box))
        ink = "white" if name != "..." else TEXT
        right.text(x, 0, name, ha="center", va="center", color=ink, fontsize=10)
        if name != "token 2":
            bend = {"connectionstyle": f"arc3,rad={0.45 if x < 1 else -0.45}"}
            arrow = {"arrowstyle": "-|>", "color": ARROW, "linewidth": 2, "mutation_scale": 14}
            ends = {"xy": (x, 0.27), "xytext": (1, 0.27)}
            right.annotate("", **ends, arrowprops=arrow | bend)
    right.text(2, -0.6, "token 2 looks at all others", ha="center", color=TEXT, fontsize=11)
    arrow = {"arrowstyle": "-|>", "color": TEXT, "linewidth": 2, "mutation_scale": 18}
    right.annotate("", xy=(-0.55, 0), xytext=(-1.2, 0), arrowprops=arrow)
    right.set(xlim=(-1.3, 4.6), ylim=(-0.8, 1.2))
    right.axis("off")
    figure.savefig(MEDIA / "tokens.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def main():
    if len(sys.argv) > 1:
        shutil.copy(sys.argv[1], MEDIA / "preview.gif")
    names = iter(("by_heart", "no_places"))  # in the order of the page
    run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    tokens_diagram()


if __name__ == "__main__":
    main()
