# Generated from chapters/ch05_video/main.py. Edit that file instead.
"""Library code explained in chapter 05."""

import torch
from torch import nn

from flowworld.models.conv_net import waves
from flowworld.models.dit import DiT, from_patches, to_patches
from flowworld.models.rope import turn, turn_angles


class Turner(nn.Module):
    """Turns queries and keys by the angles of their positions [N, axes]."""

    def __init__(self, positions, width):
        super().__init__()
        self.register_buffer("angles", turn_angles(positions, width), persistent=False)

    def forward(self, x):
        return turn(x, self.angles[: x.shape[-2]])  # shorter clips use only the first angles


class VideoDiT(DiT):
    """A diffusion transformer that predicts the velocity of clips [B, T, C, H, W]."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, labels=12,
                 attention="split", time_positions=True, channels=3):  # fmt: skip
        super().__init__(width, depth, heads, patch, size, labels, channels=channels)
        self.attention = attention
        side = torch.arange(size // patch)
        frame = torch.arange(frames) * time_positions  # all 0 without time positions
        moments = waves(frame / frames, width)[:, None]  # one pattern for each frame
        self.moments = nn.Parameter(moments, requires_grad=time_positions)
        self.turn_space = Turner(torch.cartesian_prod(side, side), width // heads)
        self.turn_time = Turner(frame[:, None], width // heads)
        self.turn_all = Turner(torch.cartesian_prod(frame, side, side), width // heads)

    def forward(self, x_t, t, label=None):
        clips, frames, _, height, width = x_t.shape
        t = t.view(clips, -1).expand(clips, frames)  # one flow time for all frames, or one each
        condition = self.describe(t, label)  # [B, T, D]
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        x = self.enter(tokens) + self.places + self.moments[:frames]  # [B, T, N, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        pictures = self.leave(self.norm(x)).flatten(0, 1)
        return from_patches(pictures, self.patch, height, width).unflatten(0, (clips, frames))

    def describe(self, t, label=None):
        """One condition for each frame. `t` is [B, T], and `label` is [B]."""
        return super().describe(t, None if label is None else label[:, None])

    def one_block(self, number, block, x, condition):
        """Decide which tokens sit in one row, and let them look at each other."""
        frames, patches = x.shape[1:3]
        if self.attention == "full":
            everywhere = condition.repeat_interleave(patches, dim=1)
            return block(x.flatten(1, 2), everywhere, self.turn_all).unflatten(1, (frames, patches))
        if number % 2 == 0:  # space: each row is one frame
            return block(x, condition[:, :, None], self.turn_space)
        x = x.transpose(1, 2)  # time: each row is one place
        return block(x, condition[:, None], self.turn_time).transpose(1, 2)
