"""Make all pictures and movies of this chapter from its own code.

Run: python chapters/ch16_sound_and_picture/media/make_media.py
"""

import sys
from pathlib import Path

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.world.batches import save_movie  # noqa: E402
from flowworld.world.clip import make_clip  # noqa: E402
from tools.diagrams import DATA, MODEL, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """Two streams with links between them."""
    boxes = {
        "clip": (0, 1.6, "noisy\nclip", DATA),
        "sound": (0, -0.4, "noisy\nsound", DATA),
        "see_1": (2.6, 1.6, "picture\nblock 1", MODEL),
        "hear_1": (2.6, -0.4, "sound\nblock 1", MODEL),
        "see_2": (5.6, 1.6, "picture\nblock 2", MODEL),
        "hear_2": (5.6, -0.4, "sound\nblock 2", MODEL),
        "new_clip": (8.4, 1.6, "clearer\nclip", DATA),
        "new_sound": (8.4, -0.4, "clearer\nsound", DATA),
    }
    ways = [("clip", "see_1"), ("see_1", "see_2"), ("see_2", "new_clip")]
    ways += [("sound", "hear_1"), ("hear_1", "hear_2"), ("hear_2", "new_sound")]
    ways += [("see_1", "hear_2"), ("hear_1", "see_2")]
    notes = [(4.2, -1.5, "all links use one clock, in seconds")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(10, 4), notes=notes)


def real():
    """A true clip with its sound: what a perfect model would make."""
    clip = make_clip(3, ["collisions", "sound"], WorldSettings(size=32, frames=32))
    large = clip.frames.repeat(8, axis=1).repeat(8, axis=2)
    save_movie(MEDIA / "real.mp4", large, clip.audio)


def main():
    names = iter(("clock", "steps"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()
    real()


if __name__ == "__main__":
    main()
