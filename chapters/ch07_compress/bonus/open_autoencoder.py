"""Optional: compare our idea with the open autoencoder of Wan 2.2.

Run: uv run --group compare python chapters/ch07_compress/bonus/open_autoencoder.py
It downloads about 3 GB once, and works on a processor alone. License: Apache-2.0.
"""

import sys

import torch

from flowworld.core.config import WorldSettings
from flowworld.core.reused import NotInstalled, load_reused
from flowworld.world.batches import grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score


@torch.no_grad()
def main():
    """Shrink and rebuild one clip of 17 frames, and score it."""
    try:
        model = load_reused(
            "wan22-vae", "diffusers", "AutoencoderKLWan", subfolder="vae", dtype=torch.float32
        )
    except NotInstalled as message:
        print(message, file=sys.stderr)
        return 1
    settings = WorldSettings(features=["collisions"], size=128, frames=17)
    clip = make_clip(0, settings.features, settings)
    video = to_model(clip.frames).movedim(0, 1)[None]  # this model wants [B, C, T, H, W]
    latents = model.encode(video).latent_dist.mode()
    rebuilt = to_frames(model.decode(latents).sample[0].movedim(0, 1))
    print(f"clip {list(video.shape)} -> latent {list(latents.shape)}")
    print(f"{video.numel() / latents.numel():.0f} times fewer numbers")
    print({name: round(value, 2) for name, value in score(rebuilt, clip).items()})
    save_gif("open_autoencoder.gif", grid([clip.frames, rebuilt], columns=2), fps=10)
    print("Left: the original. Right: rebuilt. Saved as open_autoencoder.gif")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
