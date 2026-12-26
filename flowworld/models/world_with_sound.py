# Generated from chapters/ch21_capstone/main.py. Edit that file instead.
"""Library code explained in chapter 21."""

import torch
from torch import nn

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import mix
from flowworld.models.actions import ActionDiT
from flowworld.models.causal_dit import Past
from flowworld.models.joint_dit import Link
from flowworld.models.video_dit import Turner
from flowworld.train.diffusion_forcing import early_times

STEP = 1600  # numbers of sound between two frames
TONES = 4  # sound tokens for each frame


def sound_of_steps(autoencoder, sound):
    """Sound [B, samples] to tokens [B, T, 4, 8]. Those of frame t end at the moment of frame t."""
    silence = torch.zeros_like(sound[:, :STEP])  # nothing happened before the first frame
    shifted = torch.cat([silence, sound[:, :-STEP]], dim=1)
    return autoencoder.encode(shifted).unflatten(1, (-1, TONES))


def hear_steps(autoencoder, tones):
    """The way back: the sound [B, samples] of a clip. After the last frame, there is silence."""
    sound = autoencoder.decode(tones.flatten(1, 2))
    return torch.cat([sound[:, STEP:], torch.zeros_like(sound[:, :STEP])], dim=1)


class WorldWithSound(ActionDiT):
    """The world model of chapter 12, linked to a small second one that makes the sound."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, window=16, size=32, sound_width=96,
                 rule=None, **options):  # fmt: skip
        super().__init__(width, depth, heads, patch, window, size, rule=rule, **options)
        self.sound = ActionDiT(sound_width, depth, 4, 1, window, 2, channels=8, rule=rule,
                               first_guess=0.0)  # fmt: skip
        moments = torch.arange(TONES) + 0.5  # in ticks of 1/40 s. The picture comes at tick 4
        self.sound.turn_space = Turner(moments[:, None], sound_width // 4)
        now = torch.full(((size // patch) ** 2,), float(TONES))
        see = [Link(sound_width, width, 4, moments, now) for _ in range(depth)]
        hear = [Link(width, sound_width, heads, now, moments) for _ in range(depth)]
        self.see, self.hear = nn.ModuleList(see), nn.ModuleList(hear)

    def forward(self, x_t, sound_t, t, past=None, first=None, keep=False, hints=None):
        """Frames [B, T, C, H, W] and their sound [B, T, 4, 8]. Without sound, give `None`."""
        self.tones = self.moment = None
        if sound_t is not None:
            self.tones = self.sound.enter(sound_t) + self.sound.places
            self.moment = self.sound.describe(t, hints)
        picture = super().forward(x_t, t, past, first, keep, hints)
        tones, self.tones, self.moment = self.tones, None, None  # keep nothing after the work
        return picture, None if tones is None else self.sound.leave(self.sound.norm(tones))

    def one_block(self, number, block, x, condition):
        x = super().one_block(number, block, x, condition)
        if self.tones is None:
            return x
        self.sound.numbers, self.sound.past = self.numbers, self.past  # the same frames and notes
        tones = self.sound.one_block(number, self.sound.blocks[number], self.tones, self.moment)
        frame, tone = x.flatten(0, 1), tones.flatten(0, 1)  # one frame per row
        self.tones = tones + self.see[number](tone, frame).view_as(tones)
        return x + self.hear[number](frame, tone).view_as(x)


def both_loss(model, frames, tones, hints, finished=0.2, strength=3.0, times="logit-normal"):
    """Diffusion Forcing for frames [B, T, C, H, W] and their sound [B, T, 4, 8]: two losses."""
    t = early_times(frames.shape[:2], strength, times, frames.device)
    t = torch.where(torch.rand_like(t) < finished, 1.0, t)  # some frames are finished
    noisy, ways = [], []
    for clean in (frames, tones):
        x_t, way = mix(clean.flatten(0, 1), torch.randn_like(clean.flatten(0, 1)), t.flatten())
        noisy.append(x_t.view_as(clean))
        ways.append(way.view_as(clean))
    answers = model(*noisy, t, hints=hints)
    misses = [(a - way).square().flatten(2).mean(2) for a, way in zip(answers, ways, strict=True)]
    return tuple(miss[t < 1].mean() for miss in misses)


def glue(frames, tones):
    """Frames [N, C, H, W] and their sound [N, 4, 8] as one row of numbers per frame."""
    return torch.cat([frames.flatten(1), tones.flatten(1)], dim=1)


def cut(both, shape):
    """The way back. `shape` is [C, H, W]."""
    size = shape[0] * shape[1] * shape[2]
    return both[:, :size].unflatten(1, shape), both[:, size:].unflatten(1, (TONES, 8))


class LoudWorld:
    """A world that goes on, one frame and its sound at a time."""

    def __init__(self, model, steps=2, method=quick_draw, limit=1.0):
        """No pixel may leave the range from `-limit` to `limit`. Latents need `limit=None`."""
        self.model, self.steps, self.method, self.limit = model, steps, method, limit
        self.past = Past()

    @torch.no_grad()
    def read(self, frames, tones, hints=None):
        """Remember finished frames [B, T, C, H, W] and their sound [B, T, 4, 8]."""
        finished = torch.ones(frames.shape[:2], device=frames.device)
        self.model(frames, tones, finished, self.past, keep=True, hints=hints)

    @torch.no_grad()
    def draw(self, noise, shape, hints=None):
        """Turn one row of noise per player into the next frame and its sound."""

        def velocity(both, t):
            frame, tone = cut(both, shape)
            answer = self.model(frame[:, None], tone[:, None], t[:, None], self.past, hints=hints)
            return glue(answer[0][:, 0], answer[1][:, 0])

        frame, tone = cut(self.method(velocity, noise, self.steps), shape)
        if self.limit:
            frame = frame.clamp(-self.limit, self.limit)
        return frame[:, None], tone[:, None]


def go_on_loud(world, frames, tones, count, hints):
    """Continue the clips and their sound in a new world, until there are `count` frames."""
    given, shape = frames.shape[1], frames.shape[2:]
    world.read(frames, tones, hints[:, :given])
    for number in range(given, count):
        noise = glue(torch.randn_like(frames[:, 0]), torch.randn_like(tones[:, 0]))
        frame, tone = world.draw(noise, shape, hints[:, number : number + 1])
        frames, tones = torch.cat([frames, frame], dim=1), torch.cat([tones, tone], dim=1)
        if number + 1 < count:
            world.read(frame, tone, hints[:, number : number + 1])
    return frames, tones
