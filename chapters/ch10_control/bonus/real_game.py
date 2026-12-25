"""Optional: continue recordings of a real game, CoinRun, from their first frame.

Run: uv run python chapters/ch10_control/bonus/real_game.py [STEPS]
It needs the file data/coinrun_sample.npz. The data card explains how to get it.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from flowworld.core.device import pick_device
from flowworld.core.estimate import in_words, seconds_per_step
from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss
from flowworld.models.text import read_words
from flowworld.train.optimizers import MuonAdamW
from flowworld.world.batches import grid, save_gif, to_frames, to_model

SAMPLE, FRAMES = Path("data/coinrun_sample.npz"), 8


def main():
    """Learn from 60 recordings. Then continue 3 of them, and 3 that the model has never seen."""
    if not SAMPLE.exists():
        print(f"{SAMPLE} is missing. See data/cards/coinrun.md: How to get the sample.")
        return 1
    steps, device = int(sys.argv[1]) if len(sys.argv) > 1 else 5000, pick_device()
    videos = np.load(SAMPLE, allow_pickle=False)["frames"]
    data = to_model(videos, device)
    data = data.unflatten(-1, (32, 2)).unflatten(-3, (32, 2)).mean((-1, -3))  # 64 -> 32 pixels
    torch.manual_seed(0)
    model = PromptDiT(width=192, depth=6, heads=6, frames=FRAMES, first_guess=0.0).to(device)
    optimizer = MuonAdamW(model, lr=1e-3)
    empty = read_words([""] * 8, device=device)

    def one_step():
        first = torch.randint(videos.shape[1] - FRAMES + 1, (1,)).item()
        clips = data[torch.randint(60, (8,), device=device), first : first + FRAMES]
        loss = prompt_loss(model, clips, empty, picture=0.8)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()

    print(f"Expected time: {in_words(seconds_per_step(one_step) * steps / 60)} on {device.type}")
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * min(1, (step + 1) / 100, 5 * (1 - step / steps))
        loss = one_step()
        if step % 500 == 0:
            print(f"step {step}: loss {loss:.3f}", flush=True)
    chosen = data[[0, 1, 2, 61, 62, 63], :FRAMES]
    noise = torch.randn_like(chosen)
    with torch.no_grad():
        made = make_clips(model, noise, picture=chosen[:, 0], steps=20)
    movie = grid(np.concatenate([to_frames(chosen), to_frames(made)]), columns=6, scale=4)
    save_gif("coinrun.gif", movie, fps=5)
    print("Saved coinrun.gif. Above: the real recordings. Below: continued by the model.")
    print("The three on the left were in the training, the three on the right were not.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
