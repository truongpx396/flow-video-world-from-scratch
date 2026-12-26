# Generated from chapters/ch16_sound_and_picture/main.py. Edit that file instead.
"""Library code explained in chapter 16."""

import torch
from torch import nn

from flowworld.models.conditioning import PromptDiT
from flowworld.models.dit import from_patches, to_patches
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner


class JointSingleDiT(PromptDiT):
    """The video model of chapter 10. Each frame also has 4 sound tokens in its row."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, channels=8):
        super().__init__(width, depth, heads, patch, frames, size)
        self.enter_sound, self.leave_sound = nn.Linear(channels, width), nn.Linear(width, channels)
        nn.init.zeros_(self.leave_sound.weight)
        nn.init.zeros_(self.leave_sound.bias)
        self.sound_places = nn.Parameter(0.02 * torch.randn(4, width))
        side = torch.arange(size // patch)
        rows = torch.cat([torch.cartesian_prod(side, side), torch.zeros(4, 2)])
        self.turn_space = Turner(rows, width // heads)  # sound has no place in the picture

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, 4 T, 8], both at flow time `t`."""
        clips, frames, _, height, width = x_t.shape
        words = read_words([""] * clips, device=x_t.device) if words is None else words
        self.heard = self.text(words)
        condition = self.describe(t[:, None].expand(clips, frames))
        tokens = to_patches(x_t.flatten(0, 1), self.patch).unflatten(0, (clips, frames))
        tones = sound_t.unflatten(1, (frames, 4))
        x = [self.enter(tokens) + self.places, self.enter_sound(tones) + self.sound_places]
        x = torch.cat(x, dim=2) + self.moments[:frames]  # [B, T, 64 + 4, D]
        for number, block in enumerate(self.blocks):
            x = self.one_block(number, block, x, condition)
        seen, heard = self.norm(x).split([tokens.shape[2], 4], dim=2)
        pictures = from_patches(self.leave(seen).flatten(0, 1), self.patch, height, width)
        return pictures.unflatten(0, (clips, frames)), self.leave_sound(heard).flatten(1, 2)
