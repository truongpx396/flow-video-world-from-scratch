# Generated from chapters/ch16_sound_and_picture/main.py. Edit that file instead.
"""Library code explained in chapter 16."""

import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.attention import fast_attention
from flowworld.models.conditioning import PromptDiT
from flowworld.models.sound_dit import SoundDiT
from flowworld.models.text import read_words
from flowworld.models.video_dit import Turner

TICKS = 40  # per second. One sound token lasts one tick
FPS = 10


def picture_ticks(frames, patches):
    """The moment of each picture token. All patches of a frame share it."""
    return (torch.arange(frames) / FPS * TICKS).repeat_interleave(patches)


def sound_ticks(tokens):
    """The moment of each sound token: its middle."""
    return torch.arange(tokens) + 0.5


class Link(nn.Module):
    """The tokens of one model [B, N, D] ask those of another one [B, M, E]. Both know the time."""

    def __init__(self, width, other_width, heads, ticks, other_ticks):
        super().__init__()
        self.heads = heads
        self.norm, self.other_norm = nn.LayerNorm(width), nn.LayerNorm(other_width)
        self.ask, self.offer = nn.Linear(width, width), nn.Linear(other_width, 2 * width)
        self.turn = Turner(ticks[:, None], width // heads)
        self.other_turn = Turner(other_ticks[:, None], width // heads)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)  # start as "do nothing"
        nn.init.zeros_(self.out.bias)

    def forward(self, x, other):
        query = self.turn(self.split(self.ask(self.norm(x))))
        key, value = map(self.split, self.offer(self.other_norm(other)).chunk(2, dim=-1))
        answer = fast_attention(query, self.other_turn(key), value)
        return self.out(answer.transpose(1, 2).flatten(-2))

    def split(self, x):
        """[B, N, D] becomes [B, heads, N, D / heads]."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


class JointDiT(PromptDiT):
    """The video model of chapter 10 and the sound model of chapter 15, with links."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, sound_width=96):
        super().__init__(width, depth, heads, patch, frames, size)
        tokens = frames * TICKS // FPS
        self.sound = SoundDiT(sound_width, depth, heads=4, tokens=tokens)
        seen, heard = picture_ticks(frames, (size // patch) ** 2), sound_ticks(tokens)
        self.see = nn.ModuleList(
            Link(sound_width, width, 4, heard, seen) for _ in range(depth)
        )  # sound asks picture
        self.hear = nn.ModuleList(
            Link(width, sound_width, heads, seen, heard) for _ in range(depth)
        )  # picture asks sound

    def forward(self, x_t, sound_t, t, words=None):
        """Noisy clips [B, T, C, H, W] and noisy sound tokens [B, N, 8], both at flow time `t`."""
        self.tones, self.moment = self.sound.enter(sound_t), self.sound.describe(t)
        picture = super().forward(x_t, t, words)
        return picture, self.sound.leave(self.sound.norm(self.tones))

    def one_block(self, number, block, x, condition):
        x = super().one_block(number, block, x, condition)
        tones = self.sound.blocks[number](self.tones, self.moment, self.sound.turn)
        picture = x.flatten(1, 2)  # all frames in one long row
        self.tones = tones + self.see[number](tones, picture)
        return x + self.hear[number](picture, tones).view_as(x)


def joint_loss(model, clips, tones, words, drop=0.1, times="logit-normal"):
    """The flow matching loss of the picture, and of the sound. Some prompts are dropped."""
    dropped = torch.rand(len(clips), 1, device=clips.device) < drop
    words = torch.where(dropped, read_words([""], words.shape[1], clips.device), words)
    t = pick_times(len(clips), times, clips.device)  # one flow time for both
    x_t, way = mix(clips, torch.randn_like(clips), t)
    sound_t, sound_way = mix(tones, torch.randn_like(tones), t)
    seen, heard = model(x_t, sound_t, t, words)
    return (seen - way).square().mean(), (heard - sound_way).square().mean()


def make_both(model, noise, sound_noise, words=None, guidance=1.0, steps=10):
    """New clips and their sound tokens. They become clear at the same time."""
    cut, picture, sound = noise[0].numel(), noise.shape[1:], sound_noise.shape[1:]

    def velocity(both, t):
        parts = both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)

        def ask(words):
            return torch.cat([way.flatten(1) for way in model(*parts, t, words)], dim=1)

        answer = ask(words)
        if guidance != 1:
            without = ask(None)
            answer = without + guidance * (answer - without)
        return answer

    both = torch.cat([noise.flatten(1), sound_noise.flatten(1)], dim=1)  # one long list of numbers
    both = generate(velocity, both, steps)
    return both[:, :cut].unflatten(1, picture), both[:, cut:].unflatten(1, sound)
