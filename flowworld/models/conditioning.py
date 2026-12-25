# Generated from chapters/ch10_control/main.py. Edit that file instead.
"""Library code explained in chapter 10."""

import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.attention import fast_attention
from flowworld.models.text import TextReader, read_words
from flowworld.models.video_dit import VideoDiT


class Listen(nn.Module):
    """Cross-attention: video tokens [B, T, N, D] ask the words [B, L, D]."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.norm = heads, nn.LayerNorm(width)
        self.ask, self.offer = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)  # start as "do nothing", like all our blocks
        nn.init.zeros_(self.out.bias)

    def forward(self, x, words):
        query = self.split(self.ask(self.norm(x.flatten(1, 2))))
        key, value = map(self.split, self.offer(words).chunk(2, dim=-1))
        answer = fast_attention(query, key, value)
        return self.out(answer.transpose(1, 2).flatten(-2)).view_as(x)

    def split(self, x):
        """[B, N, D] becomes [B, heads, N, D / heads]."""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


class PromptDiT(VideoDiT):
    """The video model of chapter 05, which also reads a prompt."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, frames=16, size=32, way="cross",
                 channels=3, first_guess=-1.0):  # fmt: skip
        super().__init__(width, depth, heads, patch, frames, size, channels=channels)
        self.way, self.text = way, TextReader(width, heads)
        if way == "cross":
            self.listen = nn.ModuleList(Listen(width, heads) for _ in range(depth))
        if way == "add":
            self.join = nn.Linear(width, width)
        nn.init.constant_(self.leave.bias, first_guess)  # black pixels. Use 0 for latents

    def forward(self, x_t, t, words=None):
        if words is None:
            words = read_words([""] * len(x_t), device=x_t.device)
        self.heard = self.text(words)  # [B, L, D]
        return super().forward(x_t, t)

    def describe(self, t, label=None):
        condition = super().describe(t)
        if self.way == "add":
            condition = condition + self.join(self.heard.mean(1, keepdim=True))
        return condition

    def one_block(self, number, block, x, condition):
        if self.way == "row" and number % 2 == 0:
            return self.block_with_words(block, x, condition)
        x = super().one_block(number, block, x, condition)
        return x + self.listen[number](x, self.heard) if self.way == "cross" else x

    def block_with_words(self, block, x, condition):
        """Each frame gets the words at the end of its row. Only video tokens have positions."""
        patches = x.shape[2]
        words = self.heard[:, None].expand(-1, x.shape[1], -1, -1)

        def turn(q):
            return torch.cat([self.turn_space(q[..., :patches, :]), q[..., patches:, :]], dim=-2)

        return block(torch.cat([x, words], dim=2), condition[:, :, None], turn)[:, :, :patches]


def prompt_loss(model, clips, words, drop=0.1, picture=0.3, times="logit-normal"):
    """The flow matching loss. Some prompts are dropped, and some first frames are finished."""
    count, frames = clips.shape[:2]
    here, chance = clips.device, torch.rand(2, len(clips), device=clips.device)
    nothing = read_words([""], words.shape[1], here)
    words = torch.where((chance[0] < drop)[:, None], nothing, words)

    t = pick_times(count, times, here)
    x_t, velocity = mix(clips, torch.randn_like(clips), t)
    finished = (chance[1] < picture)[:, None] & (torch.arange(frames, device=here) == 0)
    x_t = torch.where(finished[..., None, None, None], clips, x_t)
    t = torch.where(finished, 1.0, t[:, None])  # [B, T]: each frame has its own flow time

    miss = (model(x_t, t, words) - velocity).square().mean((2, 3, 4))
    return (miss * ~finished).sum() / (~finished).sum()


def make_clips(model, noise, words=None, guidance=1.0, steps=10, picture=None):
    """New clips [B, T, C, H, W] that follow the prompts, and start with `picture` if given."""
    if picture is not None:
        noise = torch.cat([picture[:, None], noise[:, 1:]], dim=1)

    def velocity(x_t, t):
        t = t[:, None].repeat(1, x_t.shape[1])
        if picture is not None:
            t[:, 0] = 1  # the first frame is finished
        answer = model(x_t, t, words)
        if guidance != 1:
            without = model(x_t, t)
            answer = without + guidance * (answer - without)
        if picture is not None:
            answer[:, 0] = 0  # so it must not move
        return answer

    return generate(velocity, noise, steps)
