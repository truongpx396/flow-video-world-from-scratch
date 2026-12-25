"""Make all pictures of this chapter from its own code.

Run: python chapters/ch07_compress/media/make_media.py
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.core.device import pick_device  # noqa: E402
from flowworld.world.batches import grid, to_frames, to_model  # noqa: E402
from flowworld.world.clip import make_clip  # noqa: E402
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402


def overview():
    """The way of a clip through encoder, video model, and decoder."""
    boxes = {
        "clip": (0, 1, "clip\n64 × 64 × 3", DATA),
        "encoder": (2, 1, "encoder", None),
        "latent": (4, 1, "latents\n16 × 16 × 4", DATA),
        "model": (6.2, 1, "video model", MODEL),
        "noise": (6.2, -0.2, "noise\n16 × 16 × 4", NOISE),
        "new": (8.4, 1, "new latents\n16 × 16 × 4", DATA),
        "decoder": (10.4, 1, "decoder", None),
        "video": (12.3, 1, "new clip\n64 × 64 × 3", DATA),
    }
    ways = [("clip", "encoder"), ("encoder", "latent"), ("latent", "model"), ("noise", "model")]
    ways += [("model", "new"), ("new", "decoder"), ("decoder", "video")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(13, 2.6))


def preview():
    """An original clip and its rebuilt version, from the autoencoder of the laptop run."""
    from chapters.ch07_compress.summary import make_autoencoder

    device, world = pick_device(), WorldSettings(size=64, frames=16)
    torch.manual_seed(0)
    model = make_autoencoder(world, 3000, 4, device)
    clip = make_clip(0, ["collisions"], WorldSettings(["collisions"], 64, 16))
    with torch.no_grad():
        rebuilt = to_frames(model.decode(model.encode(to_model(clip.frames, device))))
    rows = [grid(frames[::3], columns=6, scale=2) for frames in (clip.frames, rebuilt)]
    Image.fromarray(np.concatenate(rows)).save(MEDIA / "preview.png")


def main():
    names = iter(("data", "rebuilt", "no_range"))  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()
    preview()


if __name__ == "__main__":
    main()
