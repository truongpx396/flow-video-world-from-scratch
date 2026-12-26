"""Generated from chapters/ch21_capstone/main.py. Edit that file instead.

Run: python chapters/ch21_capstone/summary.py --config chapters/ch21_capstone/configs/smoke.toml
"""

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


import torch

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import mix, pick_times
from flowworld.models.causal_dit import Past
from flowworld.models.world_with_sound import cut, glue
from flowworld.train.distill import push

SOUND = 32  # numbers of sound at the end of each row


def after_both(model, frames, tones, hints):
    """Read clips and their sound as the past. Returns a model that draws all later frames at once.

    As in chapter 14, each frame is one example. A row holds the frame, and then its sound.
    """
    past, group = Past(), (len(frames), frames.shape[1] - 1)
    finished = torch.ones(frames.shape[:2], device=frames.device)
    model(frames, tones, finished, past, keep=True, hints=hints)

    def velocity(both, t):
        parts = [part.unflatten(0, group) for part in (*cut(both, frames.shape[2:]), t)]
        answer = model(*parts, past, first=1, hints=hints[:, 1:])
        return glue(*(part.flatten(0, 1) for part in answer))

    return velocity


def even(numbers):
    """The average for the picture, plus the average for the sound. So both count the same."""
    return numbers[:, :-SOUND].mean() + numbers[:, -SOUND:].mean()


def joint_distill_loss(student, teacher, critic, noise, steps=2, times="logit-normal"):
    """One lesson for the student and one for the critic, for picture and sound together."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    lesson = -even(fake * push(fake, teacher, critic))
    t = pick_times(len(fake), times, fake.device)
    x_t, way = mix(fake.detach(), torch.randn_like(fake), t)
    return lesson + even((critic(x_t, t) - way).square())


import copy
import time

import numpy as np
import torch

from flowworld.core.config import ConfigError
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.models.actions import led_by
from flowworld.models.memory import KeyFrames
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.world_with_sound import (
    LoudWorld,
    WorldWithSound,
    both_loss,
    glue,
    go_on_loud,
    hear_steps,
    sound_of_steps,
)
from flowworld.play.worlds import save_loud_world
from flowworld.train.joint_few_step import after_both, joint_distill_loss
from flowworld.train.optimizers import WeightAverage
from flowworld.world.batches import random_clips, save_movie, to_frames, to_model, tone_batch
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, score_sound

DRAW = 2  # steps per frame of the fast world


def as_batch(clips, codec, device):
    """Clips of our world as frames, sound tokens, and the buttons that led to each frame."""
    frames = to_model(np.stack([clip.frames for clip in clips]), device)
    sound = torch.as_tensor(np.stack([clip.audio for clip in clips]), device=device)
    actions = torch.as_tensor(np.stack([clip.actions for clip in clips]), device=device)
    with torch.no_grad():
        return frames, sound_of_steps(codec, sound), led_by(actions)


def lesson(fast, models, batch, times):
    """The loss for one step: Diffusion Forcing for the slow part, and a teacher for the fast one."""
    if not fast:
        return sum(both_loss(models["model"], *batch, times=times))
    frames, tones, hints = batch
    world = LoudWorld(models["model"], DRAW)
    frames, tones = go_on_loud(world, frames[:, :1], tones[:, :1], frames.shape[1], hints)
    views = [after_both(models[one], frames, tones, hints) for one in ("model", "slow", "critic")]
    noise = torch.randn_like(glue(frames[:, 1:].flatten(0, 1), tones[:, 1:].flatten(0, 1)))
    return joint_distill_loss(*views, noise, DRAW, times)


def pace(step, slow_steps, all_steps):
    """Which part are we in, which step of it, and how large may a step of the training be?"""
    fast = step >= slow_steps
    count, length = (step - slow_steps, all_steps - slow_steps) if fast else (step, slow_steps)
    rate = (0.1 if fast else 1) * min(1, (count + 1) / 200, 5 * (1 - count / length))
    return fast, count, rate


def train(run, models, average, codec):
    """Train the slow world with sound, and then the fast one."""
    settings, times = run.config.train, run.config.flow.time_sampling
    learners = [models["model"], models["critic"]]
    weights = [x for one in learners for x in one.parameters() if x.requires_grad]
    optimizer, slow_steps = torch.optim.AdamW(weights, lr=settings.lr), settings.steps * 3 // 4
    make = lambda: as_batch(random_clips(settings.batch, run.config.world), codec, run.device)  # noqa: E731
    trials = [lambda f=f: lesson(f, models, make(), times).backward() for f in (False, True)]
    seconds = [seconds_per_step(trial) for trial in trials]
    run.meter.look()
    usual, hours = 0.75 * seconds[0] + 0.25 * seconds[1], run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(usual, settings.steps, hours, run.meter.peak_gb), flush=True)
    for step in run.steps(models, optimizer):
        fast, count, rate = pace(step, slow_steps, settings.steps)
        if step == slow_steps:  # everybody starts from the finished slow model
            for name in ("model", "slow", "critic"):
                models[name].load_state_dict(average.model.state_dict())
            optimizer.state.clear()
        group, average.count = optimizer.param_groups[0], count
        group["betas"] = (0.0, 0.99) if fast else (0.9, 0.99)
        group["lr"] = settings.lr * rate
        loss = lesson(fast, models, make(), times)
        optimizer.zero_grad()
        loss.backward()
        for one in learners:
            torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
        average.update(models["model"])
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), fast=float(fast))
            print(f"step {step}, {'fast' if fast else 'slow'}: loss {loss.item():.3f}", flush=True)


def grade(run, model, codec, count=32):
    """New videos with sound, and their scores."""
    world = run.config.world
    real = [make_clip(seed, world.features, world) for seed in range(count)]
    frames, tones, hints = as_batch(real, codec, run.device)
    torch.manual_seed(0)
    start = time.perf_counter()
    made = go_on_loud(LoudWorld(model, DRAW), frames[:, :1], tones[:, :1], world.frames, hints)
    videos, sounds = to_frames(made[0]), hear_steps(codec, made[1]).detach().cpu().numpy()
    seconds = time.perf_counter() - start
    scores = score_many(videos, real) | score_sound(videos, sounds, real, world.fps)
    others = np.roll(sounds, 1, axis=0)
    scores["sync_ms_of_another_clip"] = score_sound(videos, others, real, world.fps)["sync_ms"]
    return videos, sounds, scores | {"exam_seconds": seconds}


def run_chapter(argv):
    """Train a world with sound, make it fast, and save it in a form that you can play."""
    config, device, resume = parse_command(argv)
    size, world = config.model, config.world
    if config.model.space != "pixels":
        raise ConfigError("this small run knows only `pixels`. Use `flowworld capstone` for latents")
    run = Run(config, "ch21", device=device, resume=resume, data="practice-world-1")
    codec = SoundAutoencoder().to(device)
    make = lambda: tone_batch(16, 0.4, mixed=True, device=device)[0]  # noqa: E731
    train_sound_autoencoder(codec, make, max(20, config.train.steps // 10))  # the same after a break
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = WorldWithSound(*shape, rule=KeyFrames(reach=world.frames)).to(device)
    average = WeightAverage(model, keep=0.998)
    parts = {"model": model, "average": average.model, "critic": copy.deepcopy(model)}
    parts["slow"] = copy.deepcopy(average.model)
    train(run, torch.nn.ModuleDict(parts), average, codec)
    videos, sounds, scores = grade(run, average.model, codec)
    for number in range(6):
        large = videos[number].repeat(8, axis=1).repeat(8, axis=2)
        save_movie(run.samples / f"world_{number}.mp4", large, sounds[number])
    codecs = torch.nn.ModuleDict({"sound": codec})
    save_loud_world(run.folder / "playable.safetensors", average.model, codecs, config, DRAW, run.data)
    run.finish(scores)
    print({name: round(value, 2) for name, value in scores.items()})
    print(f"Play in it: uv run flowworld play {run.folder.as_posix()}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
