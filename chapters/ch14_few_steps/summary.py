"""Generated from chapters/ch14_few_steps/main.py. Edit that file instead.

Run: python chapters/ch14_few_steps/summary.py --config chapters/ch14_few_steps/configs/smoke.toml
"""

import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past


def guess(model, x_t, t):
    """Go to the end in one step: the best guess for the clean data."""
    left = 1 - t.view(-1, *[1] * (x_t.dim() - 1))
    return x_t + left * model(x_t, t)


def quick_draw(model, noise, steps=2, stop=None):
    """Guess the clean data, add new noise, and guess again. `stop` ends after this many steps.

    In the training, only the last step gets gradients.
    """
    x, stop = noise, stop or steps
    for i in range(stop):
        t = torch.full((len(x),), i / steps, device=x.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and i + 1 == stop):
            clean = guess(model, x, t)
        if i + 1 < stop:
            x, _ = mix(clean, torch.randn_like(x), t + 1 / steps)
    return clean


import torch

from flowworld.flow.few_step import guess, quick_draw
from flowworld.flow.paths import flow_loss, mix


@torch.no_grad()
def push(fake, teacher, critic):
    """Where should these results of the student move? The teacher's guess minus the critic's."""
    t = 0.02 + 0.96 * torch.rand(len(fake), device=fake.device)  # neither only noise nor clean
    x_t, _ = mix(fake, torch.randn_like(fake), t)
    return guess(teacher, x_t, t) - guess(critic, x_t, t)


def distill_loss(student, teacher, critic, noise, steps=2):
    """One lesson for the student, and one for the critic. Both learn from the same results."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    direction = push(fake, teacher, critic)
    return -(fake * direction).flatten(1).sum(1).mean() + flow_loss(critic, fake.detach())


import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.models.actions import ActionDiT

SIZES = 4  # 1/8 or less, 1/4, 1/2, and 1


def number_of(jump):
    """0 for a tiny step of 1/8 or less, 1 for 1/4, 2 for 1/2, and 3 for the whole way."""
    return (8 * jump).clamp(min=1).log2().round().long()


def shortcut_loss(model, steady, data, share=0.25, times="uniform"):
    """Tiny steps learn from the data, and jumps from two half jumps of `steady`.

    `steady` is the slow average of the model (chapter 08). Its answers do not shake so much.
    """
    count, device, noise = len(data), data.device, torch.randn_like(data)
    half = 0.5 ** torch.randint(1, 4, (count,), device=device)  # 1/2, 1/4, or 1/8
    start = (torch.rand(count, device=device) / (2 * half)).floor() * 2 * half  # on the grid
    jumps = torch.arange(count, device=device) < share * count
    t = torch.where(jumps, start, pick_times(count, times, device))
    x_t, velocity = mix(data, noise, t)
    wide = (-1, *[1] * (data.dim() - 1))
    with torch.no_grad():
        first = steady(x_t, t, jump=half)
        second = steady(x_t + half.view(wide) * first, t + half, jump=half)
    goal = torch.where(jumps.view(wide), (first + second) / 2, velocity)
    answer = model(x_t, t, jump=torch.where(jumps, 2 * half, 0.0))
    return (answer - goal).square().mean()


def jump_draw(model, noise, steps=2):
    """Draw with a few large jumps. The model knows their size."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = x + model(x, t, jump=torch.full_like(t, 1 / steps)) / steps
    return x


class ShortcutDiT(ActionDiT):
    """The world model of chapter 12. It also knows how far it will jump."""

    def __init__(self, width=192, *size, **options):
        super().__init__(width, *size, **options)
        self.length, self.jump = nn.Embedding(SIZES, width), None
        nn.init.zeros_(self.length.weight)  # at first, all jumps are the same

    def forward(self, x_t, t, *past, jump=None, **options):
        self.jump = jump
        return super().forward(x_t, t, *past, **options)

    def describe(self, t, hints=None):
        """One list of numbers per frame: flow time, button, and the size of the jump."""
        jump = torch.zeros_like(t) if self.jump is None else self.jump
        return super().describe(t, hints) + self.length(number_of(jump))


def after(model, past_clip, hints=None):
    """Read a clip as the past. Returns a model that draws its frames 1, 2, ... all at once.

    Each frame sees only the past before it. For this model, each frame is one example.
    """
    past, shape = Past(), (len(past_clip), past_clip.shape[1] - 1)
    finished = torch.ones(past_clip.shape[:2], device=past_clip.device)  # flow time 1
    model(past_clip, finished, past, keep=True, hints=hints)
    later = None if hints is None else hints[:, 1:]

    def velocity(x_t, t, **more):
        x_t, t = x_t.unflatten(0, shape), t.unflatten(0, shape)
        more = {name: value.unflatten(0, shape) for name, value in more.items()}
        return model(x_t, t, past, first=1, hints=later, **more).flatten(0, 1)

    return velocity


class FastWorld(World):
    """The world of chapter 11, but it draws each frame with another method."""

    def __init__(self, model, steps=2, method=quick_draw):
        super().__init__(model, steps)
        self.method = method

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t, **more):
            more = {name: value[:, None] for name, value in more.items()}
            return self.model(x[:, None], t[:, None], self.past, hints=hints, **more)[:, 0]

        return self.method(velocity, noise, self.steps)[:, None].clamp(-1, 1)


def go_on(world, start, frames, hints=None):
    """Continue `start` [B, P, C, H, W] in a new world, until there are `frames` frames."""
    clip, given = start, start.shape[1]

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    world.read(start, part(0, given))
    for number in range(given, frames):
        now = part(number, number + 1)
        new = world.draw(torch.randn_like(start[:, 0]), now)
        clip = torch.cat([clip, new], dim=1)
        if number + 1 < frames:
            world.read(new, now)
    return clip


import copy
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from flowworld.core.checkpoint import save_checkpoint
from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.few_step import FastWorld, after, go_on, quick_draw
from flowworld.flow.rollout import World
from flowworld.models.actions import led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.distill import distill_loss
from flowworld.train.optimizers import WeightAverage
from flowworld.train.shortcut import ShortcutDiT, jump_draw, shortcut_loss
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score_many, variety

METHODS = ("teacher", "own", "shortcut")
FEW = 2  # steps of the fast models


def plan(step, steps):
    """Which model learns at this step, how many steps it had already, and how many it gets."""
    part, first = steps // 8, steps - 3 * (steps // 8)  # five parts for the slow one
    if step < first:
        return "slow", step, first
    return METHODS[(step - first) // part], (step - first) % part, part


def lesson(name, models, config, device):
    """The loss for one step of a method."""
    clips, actions = action_batch(config.train.batch, config.world, device)
    hints, times, model = led_by(actions), config.flow.time_sampling, models["model"]
    frames = clips[:, 1:].flatten(0, 1)  # each frame is one example
    if name == "slow":
        return noisy_past_loss(model, clips, hints, times=times)
    if name == "shortcut":
        views = [after(one, clips, hints) for one in (model, models["average"])]
        return shortcut_loss(*views, frames, times=times)
    if name == "own":  # the only difference: the student makes its own past
        clips = go_on(FastWorld(model, FEW), clips[:, :1], clips.shape[1], hints)
    views = [after(models[one], clips, hints) for one in ("model", "slow", "critic")]
    return distill_loss(*views, torch.randn_like(frames), FEW)


def train(run, model):
    """Train the slow world, and then the three fast ones. Returns all finished models."""
    settings, average = run.config.train, WeightAverage(model, keep=0.998)
    parts = {name: copy.deepcopy(average.model) for name in ("slow", *METHODS)}
    critic = copy.deepcopy(model)
    models = torch.nn.ModuleDict({"model": model, "average": average.model, "critic": critic} | parts)
    learners = [x for one in (model, critic) for x in one.parameters() if x.requires_grad]
    optimizer = torch.optim.AdamW(learners, lr=settings.lr)
    minutes = announce(run, lambda name: lesson(name, models, run.config, run.device))
    for step in run.steps(models, optimizer):
        name, count, length = plan(step, settings.steps)
        if name != "slow" and count == 0:  # a new method begins
            for new in (model, critic, average.model):
                new.load_state_dict(parts["slow"].state_dict())
            optimizer.state.clear()
        average.count, group = count, optimizer.param_groups[0]
        group["betas"] = (0.9, 0.99) if name in ("slow", "shortcut") else (0.0, 0.99)
        size = settings.lr * (1 if name == "slow" else 0.3 if name == "shortcut" else 0.1)
        group["lr"] = size * min(1, (count + 1) / 200, 5 * (1 - count / length))
        loss = lesson(name, models, run.config, run.device)
        optimizer.zero_grad()
        loss.backward()
        for one in (model, critic):
            torch.nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if count + 1 == length:
            parts[name].load_state_dict(average.model.state_dict())
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), slow=float(name == "slow"))
            print(f"step {step}, {name}: loss {loss.item():.3f}", flush=True)
    parts[name].load_state_dict(average.model.state_dict())  # also after an early stop
    done = list(parts)[: list(parts).index(name) + 1]
    return {name: parts[name] for name in done}, minutes


def announce(run, lesson):
    """Say what the run will take, and return the minutes that each part needs."""
    steps, seconds = run.config.train.steps, {}
    for name in ("slow", *METHODS):
        seconds[name] = seconds_per_step(lambda name=name: lesson(name).backward())
        run.meter.look()
    minutes = {name: x * steps * (5 if name == "slow" else 1) / 8 / 60 for name, x in seconds.items()}
    average, hours = 60 * sum(minutes.values()) / steps, run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(average, steps, hours, memory_gb=run.meter.peak_gb), flush=True)
    return minutes


class Exam:
    """The same starts and buttons for every world."""

    def __init__(self, config, device, count=64, starts=16, copies=8):
        world, still = config.world, np.zeros(6, np.int64)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        actions = np.stack([clip.actions for clip in self.real])
        self.start = to_model(np.stack([clip.frames[:1] for clip in self.real]), device)
        self.hints = led_by(torch.as_tensor(actions, device=device))
        short = replace(world, frames=len(still))
        self.same = [make_clip(seed, world.features, short, still) for seed in range(starts)]
        first = np.repeat(np.stack([clip.frames[:1] for clip in self.same]), copies, axis=0)
        self.again, self.shape = to_model(first, device), (starts, copies)
        self.wait = led_by(torch.zeros(len(first), len(still), dtype=torch.long, device=device))

    def grade(self, make_world):
        """Returns the videos and the scores of a world."""
        torch.manual_seed(0)
        clips = to_frames(go_on(make_world(), self.start, len(self.real[0].frames), self.hints))
        videos = to_frames(go_on(make_world(), self.again, self.wait.shape[1], self.wait))
        scores = score_many(clips, self.real)
        scores = {name: scores[name] for name in ("shape", "motion", "action") if name in scores}
        scores |= variety(videos.reshape(*self.shape, *videos.shape[1:]), self.same)
        return clips, scores | {"frames_per_second": self.speed(make_world())}

    def speed(self, world, frames=20):
        """How many frames per second can one player get?"""
        start, hint = self.start[:1], self.hints[:1, 1:2]
        world.read(start, self.hints[:1, :1])
        for number in range(frames):
            if number == 5:  # the first frames are slower
                begin = time.perf_counter()
            new = world.draw(torch.randn_like(start[:, 0]), hint)
            world.read(new, hint)
            new.sum().item()  # wait for the result
        return (frames - 5) / (time.perf_counter() - begin)


def run_chapter(argv):
    """Train a slow world and three fast ones, and compare them."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch14", device=device, resume=resume, data="practice-world-1")
    size, world, slow_steps = config.model, config.world, config.flow.steps
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    models, minutes = train(run, ShortcutDiT(*shape).to(device))
    worlds = {
        "slow": lambda: World(models["slow"], slow_steps),
        "hasty": lambda: FastWorld(models["slow"], FEW),  # simply fewer steps
        "teacher": lambda: FastWorld(models["teacher"], FEW),
        "own": lambda: FastWorld(models["own"], FEW),
        "shortcut": lambda: FastWorld(models["shortcut"], FEW, jump_draw),
    }
    exam, metrics = Exam(config, device), {}
    for name, make_world in worlds.items():
        if name not in models and name != "hasty":
            continue  # the time was over before this method began
        clips, scores = exam.grade(make_world)
        scores |= {"training_minutes": minutes[name]} if name in minutes else {}
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        save_gif(run.samples / f"{name}.gif", grid(clips[:12], columns=4), world.fps)
        print(f"{name}:", {key: round(value, 2) for key, value in scores.items()}, flush=True)
    for name, draw in (("slow", "heun"), ("own", "quick")):
        if name in models:
            settings = asdict(config) | {"draw": draw}
            settings["flow"]["steps"] = slow_steps if draw == "heun" else FEW
            file = run.folder / f"{'slow' if name == 'slow' else 'fast'}.safetensors"
            save_checkpoint(file, models[name].state_dict(), settings, run.data)
            print(f"Play: uv run flowworld play {file}")
    run.finish(metrics)


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
