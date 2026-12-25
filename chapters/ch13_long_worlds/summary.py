"""Generated from chapters/ch13_long_worlds/main.py. Edit that file instead.

Run: python chapters/ch13_long_worlds/summary.py --config chapters/ch13_long_worlds/configs/smoke.toml
"""

import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past
from flowworld.train.diffusion_forcing import early_times


@torch.no_grad()
def redraw(model, clips, hints=None, given=2, strength=0.6):
    """An imperfect copy of `clips` [B, T, C, H, W]. Each frame is drawn after its own past."""
    world, copy = World(model), [clips[:, :given]]
    world.read(copy[0], None if hints is None else hints[:, :given])
    t = early_times(clips.shape[:2], strength, device=clips.device)  # below 1: only a little noise
    for number in range(given, clips.shape[1]):
        frame, now = clips[:, number], t[:, number]
        hint = None if hints is None else hints[:, number : number + 1]
        x_t, _ = mix(frame, torch.randn_like(frame), now)
        velocity = model(x_t[:, None], now[:, None], world.past, hints=hint)[:, 0]
        finished = x_t + (1 - now)[:, None, None, None] * velocity  # one step to the end
        copy.append(finished[:, None].clamp(-1, 1))
        world.read(copy[-1], hint)
    return torch.cat(copy, dim=1)


def loss_after(model, past_clips, clips, hints=None, given=2, strength=3.0, times="logit-normal"):
    """Read `past_clips` as the past, and learn to draw the frames of `clips` after it."""
    past, finished = Past(), torch.ones(clips.shape[:2], device=clips.device)
    model(past_clips, finished, past, keep=True, hints=hints)
    t, frames = early_times(clips.shape[:2], strength, times, clips.device), clips.flatten(0, 1)
    x_t, velocity = mix(frames, torch.randn_like(frames), t.flatten())
    answer = model(x_t.view_as(clips), t, past, first=0, hints=hints)
    return (answer - velocity.view_as(clips))[:, given:].square().mean()


def own_past_loss(model, clips, hints=None, given=2, **options):
    """Self-rollout training: the model repairs the mistakes in its own past."""
    return loss_after(model, redraw(model, clips, hints, given), clips, hints, given, **options)


class KeyFrames:
    """A rule: look at the `recent` frames, and at every `every`-th one of the last `reach`."""

    def __init__(self, recent=8, every=4, reach=32):
        self.recent, self.every, self.reach = recent, every, reach

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        ago = now - then
        return (ago >= 0) & ((ago < self.recent) | ((then % self.every == 0) & (ago < self.reach)))


import copy
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.core.estimate import estimate_training, seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, led_by
from flowworld.models.memory import KeyFrames
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.train.self_rollout import loss_after, own_past_loss
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import beginning, make_clip
from flowworld.world.scores import drift, score_many, score_over_time

METHODS = {
    "true": lambda model, clips, hints, **options: loss_after(model, clips, clips, hints, **options),
    "noisy": noisy_past_loss,
    "own": own_past_loss,
}


def plan(step, steps):
    """Which model learns at this step, how many steps it had already, and how many it gets."""
    part, first = steps // 8, steps - 3 * (steps // 8)  # five parts for the base, one per method
    if step < first:
        return "base", step, first
    return list(METHODS)[(step - first) // part], (step - first) % part, part


def train(run, model, make_loss):
    """Train the base, and then one copy of it with each method. Returns the finished models."""
    settings, average, name = run.config.train, WeightAverage(model), "own"
    models = {name: copy.deepcopy(average.model) for name in ("base", *METHODS)}
    everything = torch.nn.ModuleDict({"model": model, "average": average.model, **models})
    optimizer = MuonAdamW(model, lr=settings.lr)
    announce(run, lambda name: make_loss(model, name))
    for step in run.steps(everything, optimizer):
        name, count, length = plan(step, settings.steps)
        if name != "base" and count == 0:  # a new method begins
            for new in (model, average.model):
                new.load_state_dict(models["base"].state_dict())
            optimizer.state.clear()
        average.count, size = count, settings.lr * (1 if name == "base" else 0.3)
        for group in optimizer.param_groups:
            group["lr"] = size * min(1, (count + 1) / 200, 5 * (1 - count / length))
        loss = make_loss(model, name)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if count + 1 == length:
            models[name].load_state_dict(average.model.state_dict())
        if step % 100 == 0 or count == 0:
            run.log(step, loss=loss.item(), base=float(name == "base"))
            print(f"step {step}, {name}: loss {loss.item():.3f}", flush=True)
    models[name].load_state_dict(average.model.state_dict())  # also after an early stop
    return {done: models[done] for done in list(models)[: list(models).index(name) + 1]}


def announce(run, make_loss):
    """Say what the run will take. The methods need different times, so we time each one."""
    seconds = []
    for name in ("base", *METHODS):
        seconds.append(seconds_per_step(lambda name=name: make_loss(name).backward()))
        run.meter.look()
    average = (5 * seconds[0] + sum(seconds[1:])) / 8  # as in the plan
    train, hours = run.config.train, run.config.run.max_hours
    print(f"Device: {run.device.type} | seed: {run.config.run.seed} | folder: {run.folder}")
    print(estimate_training(average, train.steps, hours, memory_gb=run.meter.peak_gb), flush=True)


class Exam:
    """Long videos from the same starts, with the same buttons and noise for every model."""

    def __init__(self, config, device, count=32, given=4):
        self.steps, self.frames = config.flow.steps, 4 * config.world.frames
        world = replace(config.world, frames=self.frames)
        self.part = min(16, config.world.frames)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        frames = np.stack([clip.frames[:given] for clip in self.real])
        self.start, self.world = to_model(frames, device), world
        actions = np.stack([clip.actions for clip in self.real])
        self.hints = led_by(torch.as_tensor(actions, device=device))
        shape = (count, self.frames - given, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def grade(self, model):
        """Returns the videos, their scores, and the curve of each score over time."""
        clips = roll_out(model, self.start, self.frames, self.steps, self.hints, self.noise)
        clips, half = to_frames(clips), self.frames // 2
        curves = score_over_time(clips, self.real, self.part)
        early = score_many(clips[:, :half], [beginning(clip, half) for clip in self.real])
        scores = {f"{name}_at_the_end": curves[name][-1] for name in ("shape", "motion", "action")}
        scores["drift"] = drift(curves, self.part, self.world.fps)["drift"]
        if "memory" in early:
            scores["memory"] = early["memory"]
        return clips, scores, curves


def draw_chart(path, curves, part, fps):
    """The quality over time, one line for each method."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    for axis, score in zip(axes, ("shape", "motion", "action"), strict=True):
        for (name, curve), style in zip(curves.items(), ("o:", "s--", "^-."), strict=False):
            seconds = (np.arange(len(curve[score])) + 0.5) * part / fps
            axis.plot(seconds, curve[score], style, label=f"{name} past")
        axis.set(xlabel="seconds of video", title=score, ylim=(0, 1.05))
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def run_chapter(argv):
    """Compare three kinds of past in long videos."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch13", device=device, resume=resume, data="practice-world-1")
    size, world = config.model, config.world
    model = ActionDiT(size.width, size.depth, size.heads, size.patch, world.frames, world.size,
                      rule=KeyFrames(reach=world.frames)).to(device)  # fmt: skip
    exam = Exam(config, device)

    def make_loss(model, name):
        clips, actions = action_batch(config.train.batch, world, device)
        method = METHODS["noisy" if name == "base" else name]
        return method(model, clips, led_by(actions), times=config.flow.time_sampling)

    models = train(run, model, make_loss)
    models.pop("base")
    metrics, curves = {}, {}
    for name, model in models.items():
        clips, scores, curves[name] = exam.grade(model)
        metrics |= {f"{name}_{key}": value for key, value in scores.items()}
        save_gif(run.samples / f"{name}.gif", grid(clips[:12], columns=4), world.fps)
        print(f"{name} past:", {key: round(value, 2) for key, value in scores.items()})
    draw_chart(run.samples / "quality.png", curves, exam.part, world.fps)
    run.finish(metrics)
    print(f"Look at the chart: {run.samples / 'quality.png'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
