# Generated from chapters/ch12_actions/main.py. Edit that file instead.
"""Library code explained in chapter 12."""

import torch

from flowworld.flow.paths import mix, pick_times


def early_times(shape, strength=3.0, times="logit-normal", device="cpu"):
    """Random flow times, pulled toward pure noise. With the strength 1, nothing changes."""
    t = pick_times(shape.numel(), times, device).view(shape)
    return t / (t + strength * (1 - t))


def noisy_clips(clips, finished=0.2, strength=3.0, times="logit-normal"):
    """Give each frame of `clips` [B, T, C, H, W] its own flow time, and mix in the noise."""
    t = early_times(clips.shape[:2], strength, times, clips.device)
    t = torch.where(torch.rand_like(t) < finished, 1.0, t)  # some frames are finished
    frames = clips.flatten(0, 1)  # treat each frame as one example
    x_t, velocity = mix(frames, torch.randn_like(frames), t.flatten())
    return x_t.view_as(clips), velocity.view_as(clips), t


def noisy_past_loss(model, clips, hints=None, finished=0.2, strength=3.0, times="logit-normal"):
    """Diffusion Forcing: improve all frames at once. Each one looks back at noisy frames."""
    x_t, velocity, t = noisy_clips(clips, finished, strength, times)
    miss = (model(x_t, t, hints=hints) - velocity).square().mean((2, 3, 4))
    return miss[t < 1].mean()
