"""Optional: use DINOv2 instead of our small feature network for feature alignment.

Run: uv run --group compare python chapters/ch08_faster/bonus/open_features.py
It downloads about 90 MB once, and works on a processor alone. License: Apache-2.0.
"""

import sys

import torch
import torch.nn.functional as F

from flowworld.core.config import WorldSettings
from flowworld.core.reused import NotInstalled, load_reused
from flowworld.flow.paths import flow_loss
from flowworld.models.video_dit import VideoDiT
from flowworld.train.feature_alignment import FeatureAlignment
from flowworld.world.batches import clip_batch

MIDDLE, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # the colors that DINOv2 expects


def dino_features(network, places=8):
    """What DINOv2 sees in each frame: [B, T, 384, places, places]."""
    middle, spread = (torch.tensor(x).view(3, 1, 1) for x in (MIDDLE, SPREAD))

    def look(clips):
        frames = (clips.flatten(0, 1) + 1) / 2  # from -1..1 to 0..1
        frames = F.interpolate(frames, size=14 * places, mode="bilinear")  # patches of 14 pixels
        tokens = network((frames - middle) / spread).last_hidden_state[:, 1:]  # without the summary
        return tokens.transpose(1, 2).unflatten(2, (places, places)).unflatten(0, clips.shape[:2])

    return look


def main():
    """Train the second task for a moment, and print how it gets easier."""
    try:
        network = load_reused("dinov2-small", "transformers", "Dinov2Model").eval()
    except NotInstalled as message:
        print(message, file=sys.stderr)
        return 1
    torch.manual_seed(0)
    clips = clip_batch(4, WorldSettings(frames=8))[0]
    model = VideoDiT(width=48, depth=2, heads=2, frames=8)
    helper = FeatureAlignment(model, dino_features(network), block=0, width=48, features=384)
    optimizer = torch.optim.AdamW([*model.parameters(), *helper.guess.parameters()], lr=3e-3)
    for step in range(61):
        loss = flow_loss(model, clips)
        second = helper.loss(clips)
        optimizer.zero_grad()
        (loss + 0.5 * second).backward()
        optimizer.step()
        if step % 20 == 0:
            print(f"step {step}: the guesses are wrong by {second.item():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
