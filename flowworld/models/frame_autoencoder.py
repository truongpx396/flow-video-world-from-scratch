# Generated from chapters/ch07_compress/main.py. Edit that file instead.
"""Library code explained in chapter 07."""

import torch
from torch import nn


def conv(before, after, stride=1):
    """A window of 3 x 3 pixels, a normal size, and a bend. A stride of 2 halves the frame."""
    window = nn.Conv2d(before, after, 3, stride, padding=1)
    return nn.Sequential(window, nn.GroupNorm(8, after), nn.SiLU())


class FrameAutoencoder(nn.Module):
    """Shrinks each frame alone: [.., 3, H, W] becomes [.., channels, H / 4, W / 4]."""

    def __init__(self, width=32, channels=4):
        super().__init__()
        w = width
        self.shrink = nn.Sequential(
            conv(3, w), conv(w, 2 * w, 2), conv(2 * w, 4 * w, 2), conv(4 * w, 4 * w),
            nn.Conv2d(4 * w, channels, 3, padding=1),
        )  # fmt: skip
        self.rebuild = nn.Sequential(
            conv(channels, 4 * w), conv(4 * w, 4 * w), nn.Upsample(scale_factor=2),
            conv(4 * w, 2 * w), nn.Upsample(scale_factor=2), conv(2 * w, w),
            nn.Conv2d(w, 3, 3, padding=1),
        )  # fmt: skip
        nn.init.zeros_(self.rebuild[-1].weight)  # the first guess of the decoder is all black
        nn.init.constant_(self.rebuild[-1].bias, -1)
        self.register_buffer("middle", torch.zeros(channels, 1, 1))  # section 4 explains these
        self.register_buffer("spread", torch.ones(channels, 1, 1))

    def encode(self, clips):
        """Clips or pictures to latents in a normal range."""
        latents = self.shrink(clips.flatten(0, -4)).unflatten(0, clips.shape[:-3])
        return (latents - self.middle) / self.spread

    def decode(self, latents):
        """Latents back to clips or pictures."""
        latents = latents * self.spread + self.middle
        return self.rebuild(latents.flatten(0, -4)).unflatten(0, latents.shape[:-3])


def rebuild_loss(model, frames, noise=0.05, size=1e-4):
    """How much is lost when we shrink frames [N, 3, H, W], add noise, and rebuild them."""
    latents = model.shrink(frames)
    rebuilt = model.rebuild(latents + noise * torch.randn_like(latents))
    miss = rebuilt - frames
    return miss.abs().mean() + miss.square().mean() + size * latents.square().mean()


def train_autoencoder(model, make_frames, steps, lr=2e-3):
    """Train on fresh frames [N, 3, H, W]. Then measure the range of the latents."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 5 * (1 - step / steps))
        loss = rebuild_loss(model, make_frames())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # no single step may be huge
        optimizer.step()
    set_normal_range(model, make_frames())
    return loss.item()


@torch.no_grad()
def set_normal_range(model, frames):
    """Measure the latents, so that `encode` gives an average of 0 and a spread of 1."""
    latents = model.shrink(frames)
    model.middle.copy_(latents.mean((0, 2, 3)).view(-1, 1, 1))
    model.spread.copy_(latents.std((0, 2, 3)).view(-1, 1, 1))
