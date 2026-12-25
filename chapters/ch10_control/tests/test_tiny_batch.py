"""A correct model can learn two clips and their prompts by heart, and tell them apart."""

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss
from flowworld.models.text import read_words
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


def test_two_prompts_give_their_two_clips():
    world = WorldSettings(frames=4)
    clips = to_model(np.stack([make_clip(seed, [], world).frames for seed in (3, 8)]))
    words = read_words(["a red triangle", "a blue triangle"])
    torch.manual_seed(0)
    model = PromptDiT(width=96, depth=2, heads=4, frames=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 300))
        batch = clips.repeat(4, 1, 1, 1, 1), words.repeat(4, 1)
        loss = prompt_loss(model, *batch, drop=0, picture=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = make_clips(model, torch.randn(2, 4, 3, 32, 32), words)
    miss = (made[:, None] - clips[None]).square().mean((2, 3, 4, 5))
    assert miss.argmin(1).tolist() == [0, 1]
    assert miss.diagonal().max() < 0.05
