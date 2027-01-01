"""Make all pictures of this chapter from its own code.

Run: python chapters/ch00_first_clip/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from flowworld.cli.clip import draw_clips  # noqa: E402
from flowworld.world.batches import LABELS, grid, save_gif  # noqa: E402
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def main():
    names = iter(("steps", "clip", "seeds", "one_step"))  # in the order of the page
    _, page = run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    clips = draw_clips(page["model"], LABELS, steps=10, seed=0)  # the same as smoke.toml
    save_gif(MEDIA / "preview.gif", grid(clips, columns=4))
    boxes = {
        "noise": (0, 0.5, "noise:\nrandom numbers", NOISE),
        "label": (0, -0.5, 'label:\n"red ball"', None),
        "model": (2.4, 0, "model:\nwhich way\nfrom here?", MODEL),
        "clip": (4.8, 0, "clip:\n16 frames", DATA),
    }
    arrows = [("noise", "model"), ("label", "model"), ("model", "clip")]
    notes = [(3.6, 0.35, "after\n10 small steps")]
    box_diagram(MEDIA / "path.png", boxes, arrows, size=(8, 2.8), notes=notes)


if __name__ == "__main__":
    main()
