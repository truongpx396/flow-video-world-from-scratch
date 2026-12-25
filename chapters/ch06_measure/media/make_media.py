"""Make all pictures of this chapter from its own code.

Run: python chapters/ch06_measure/media/make_media.py [MOVIE]
MOVIE is `samples/patients.gif` of a run with laptop.toml and seed 0. It becomes preview.gif.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageSequence

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from tools.run_page import run_page  # noqa: E402

NOISE, MODEL, BUG, TEXT = "#E69F00", "#009E73", "#A32A00", "#404040"


def doctor_diagram():
    """One clip, four scores, and the illness that each score finds."""
    figure, axis = plt.subplots(figsize=(8, 3.1))
    finds = (
        ("shape", "swapped"),
        ("steady", "too early"),
        ("motion", "strangers"),
        ("speed", "frozen"),
    )
    box = {"boxstyle": "round,pad=0.5", "edgecolor": TEXT}
    clip = box | {"facecolor": NOISE}
    axis.text(3, 2, "a clip", ha="center", va="center", fontsize=12, bbox=clip)
    for number, (score, illness) in enumerate(finds):
        x = 2 * number
        arrow = {"arrowstyle": "-|>", "color": TEXT, "linewidth": 1.5, "mutation_scale": 14}
        axis.annotate("", xy=(x, 1.28), xytext=(3 + 0.2 * (number - 1.5), 1.72), arrowprops=arrow)
        style = box | {"facecolor": MODEL}
        axis.text(x, 1, score, ha="center", va="center", color="white", fontsize=12, bbox=style)
        axis.annotate("", xy=(x, 0.22), xytext=(x, 0.7), arrowprops=arrow)
        axis.text(x, 0, illness, ha="center", va="center", color=BUG, fontsize=12)
    axis.text(-1.1, 1, "score", ha="right", va="center", color=TEXT, fontsize=11)
    axis.text(-1.1, 0, "finds", ha="right", va="center", color=TEXT, fontsize=11)
    axis.set(xlim=(-2, 7), ylim=(-0.3, 2.4))
    axis.axis("off")
    figure.savefig(MEDIA / "doctor.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def named_movie(path):
    """Write the name of each patient next to its row."""
    names, pictures = ("healthy", "frozen", "swapped", "too early", "strangers"), []
    font = ImageFont.load_default(size=16)
    movie = Image.open(path)
    row = movie.height / len(names)
    for picture in ImageSequence.Iterator(movie):
        page = Image.new("RGB", (movie.width + 90, movie.height), "white")
        page.paste(picture.convert("RGB"), (90, 0))
        for number, name in enumerate(names):
            place = (45, row * (number + 0.5))
            ImageDraw.Draw(page).text(place, name, fill=TEXT, font=font, anchor="mm")
        pictures.append(page.quantize(64, dither=Image.Dither.NONE))
    options = {"save_all": True, "duration": movie.info["duration"], "loop": 0}
    pictures[0].save(MEDIA / "preview.gif", append_images=pictures[1:], **options)


def main():
    if len(sys.argv) > 1:
        named_movie(sys.argv[1])
    names = iter(("healthy", "patients"))  # in the order of the page
    run_page(
        MEDIA.parent / "main.py",
        lambda figure: figure.savefig(MEDIA / f"{next(names)}.png", bbox_inches="tight"),
    )
    doctor_diagram()


if __name__ == "__main__":
    main()
