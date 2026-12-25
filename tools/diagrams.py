"""Draw simple diagrams of boxes and arrows in the shared colors of docs/conventions.md."""

from pathlib import Path

import matplotlib.pyplot as plt

NOISE, DATA, MODEL, ARROW, BUG, TEXT = (
    *("#E69F00", "#0072B2", "#009E73"),
    *("#CC79A7", "#A32A00", "#404040"),
)
DARK = {DATA, MODEL, BUG, TEXT}  # white text is easier to read on these


def box_diagram(path: Path, boxes: dict, arrows, size=(9, 2.4), notes=()) -> None:
    """Save a picture. `boxes` is {name: (x, y, text, color)}.

    `arrows` holds (from, to) or (from, to, text) or (from, to, text, bend). `notes` holds
    (x, y, text). A box without a color is white.
    """
    figure, axis = plt.subplots(figsize=size)
    drawn = {}
    for name, (x, y, text, color) in boxes.items():
        style = {"boxstyle": "round,pad=0.45", "facecolor": color or "white", "edgecolor": TEXT}
        ink = "white" if color in DARK else "black"
        drawn[name] = axis.text(
            x, y, text, ha="center", va="center", color=ink, fontsize=11, bbox=style, zorder=3
        )
    for start, end, *more in arrows:
        text, bend = (*more, "", 0)[:2] if len(more) < 2 else more
        look = {"arrowstyle": "-|>", "color": ARROW, "linewidth": 2, "mutation_scale": 16}
        look |= {"connectionstyle": f"arc3,rad={bend}", "shrinkA": 2, "shrinkB": 2}
        look |= {"patchA": drawn[start].get_bbox_patch(), "patchB": drawn[end].get_bbox_patch()}
        (x1, y1), (x2, y2) = boxes[start][:2], boxes[end][:2]
        axis.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=look)
        if text:
            axis.text(
                (x1 + x2) / 2 + bend * (y2 - y1) / 2,
                (y1 + y2) / 2 - bend * (x2 - x1) / 2 + 0.12,
                text,
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=10,
            )
    for x, y, text in notes:
        axis.text(x, y, text, ha="center", va="center", color=TEXT, fontsize=10)
    places = [(x, y) for x, y, *_ in (*boxes.values(), *notes)]
    axis.set(
        xlim=(min(x for x, _ in places) - 0.8, max(x for x, _ in places) + 0.8),
        ylim=(min(y for _, y in places) - 0.6, max(y for _, y in places) + 0.6),
    )
    axis.axis("off")
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
