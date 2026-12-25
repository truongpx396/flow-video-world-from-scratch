"""Generated from chapters/ch12_actions/main.py. Edit that file instead.

Run: python chapters/ch12_actions/summary.py --config chapters/ch12_actions/configs/smoke.toml
"""

import torch
from torch import nn

from flowworld.flow.rollout import World
from flowworld.models.causal_dit import CausalDiT

UNKNOWN = 5  # nobody knows which button was pressed


def led_by(actions):
    """Which button made each frame? `actions` [B, T] were pressed while seeing each frame."""
    first = torch.full_like(actions[:, :1], UNKNOWN)
    return torch.cat([first, actions[:, :-1]], dim=1)


class ActionDiT(CausalDiT):
    """The causal video model of chapter 11, with a button for each frame."""

    def __init__(self, width=192, *size, buttons=5, **options):
        super().__init__(width, *size, **options)
        self.button = nn.Embedding(buttons + 1, width)  # the last one means "nobody knows"
        nn.init.normal_(self.button.weight, std=0.02)  # start small, next to the flow time

    def describe(self, t, hints=None):
        """One list of numbers per frame. `hints` [B, T] are the buttons that made the frames."""
        if hints is None:
            hints = torch.full(t.shape, UNKNOWN, device=t.device)
        return super().describe(t) + self.button(hints)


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


ACTIONS = ("none", "up", "down", "left", "right")


class Game:
    """A world that you can steer."""

    def __init__(self, model, start, steps=5):
        """`start` [1, 1, C, H, W] is the first picture."""
        self.world, self.start = World(model, steps), start
        self.world.read(start)

    def press(self, button):
        """Draw the next frame [1, 1, C, H, W] after a button such as "up"."""
        hints = torch.full((1, 1), ACTIONS.index(button), device=self.start.device)
        frame = self.world.draw(torch.randn_like(self.start[:, 0]), hints)
        self.world.read(frame, hints)
        return frame


import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ModelSettings, WorldSettings
from flowworld.core.device import pick_device
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, Game, led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.train.loop import announce
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.world.batches import action_batch, grid, save_gif, to_frames, to_model
from flowworld.world.clip import beginning, make_clip
from flowworld.world.scores import score_many, score_over_time


def make_model(size, world):
    return ActionDiT(size.width, size.depth, size.heads, size.patch, world.frames, world.size)


def train(run, model, make_loss, show):
    """Train, and return the average of the weights."""
    settings, average = run.config.train, WeightAverage(model)
    both = torch.nn.ModuleDict({"model": model, "average": average.model})  # saved together
    optimizer = MuonAdamW(model, lr=settings.lr)
    announce(run, make_loss)
    for step in run.steps(both, optimizer):
        average.count = step
        for group in optimizer.param_groups:
            group["lr"] = settings.lr * min(1, (step + 1) / 200, 5 * (1 - step / settings.steps))
        loss = make_loss()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        average.update(model)
        if step % 100 == 0:
            run.log(step, loss=loss.item())
        if run.sample_due():
            show(step, loss.item(), average.model)
    return average.model


class Exam:
    """The same starting pictures, buttons, and noise for every check."""

    def __init__(self, config, device, count=64):
        self.frames, self.steps = config.world.frames, config.flow.steps
        world = replace(config.world, frames=3 * self.frames)
        self.real = [make_clip(seed, world.features, world) for seed in range(count)]
        self.start = to_model(np.stack([clip.frames[:1] for clip in self.real]), device)
        actions = np.stack([clip.actions for clip in self.real])
        self.hints = led_by(torch.as_tensor(actions, device=device))
        shape = (count, world.frames - 1, 3, world.size, world.size)
        self.noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)

    def draw(self, model, frames, count=64):
        start, hints, noise = (x[:count] for x in (self.start, self.hints, self.noise))
        clips = roll_out(model, start, frames, self.steps, hints, noise[:, : frames - 1])
        return to_frames(clips)

    def grade(self, clips):
        """Scores for the first frames, for the last part, and for the wrong buttons."""
        first = [beginning(clip, self.frames) for clip in self.real[: len(clips)]]
        swapped = [replace(clip, actions=other.actions)
                   for clip, other in zip(first, [*first[1:], first[0]], strict=True)]  # fmt: skip
        scores = score_many(clips[:, : self.frames], first)
        wrong = score_many(clips[:, : self.frames], swapped)
        scores["action_of_another_clip"] = wrong["action"]
        if clips.shape[1] == 3 * self.frames:
            curves = score_over_time(clips, self.real, self.frames)
            scores |= {f"{name}_late": curves[name][2] for name in ("action", "shape", "motion")}
        return scores


def run_chapter(argv):
    """Train a world that follows buttons, and check if it does."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch12", device=device, resume=resume, data="practice-world-1")
    world, model = config.world, make_model(config.model, config.world).to(device)
    exam = Exam(config, device)

    def make_loss():
        clips, actions = action_batch(config.train.batch, world, device)
        return noisy_past_loss(model, clips, led_by(actions), times=config.flow.time_sampling)

    def show(step, loss, model):
        clips = exam.draw(model, world.frames, count=12)
        save_gif(run.samples / f"step_{step:06}.gif", grid(clips, columns=4), world.fps)
        scores = exam.grade(clips)
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    model = train(run, model, make_loss, show)
    clips = exam.draw(model, 3 * world.frames)
    save_gif(run.samples / "movie.gif", grid(clips[:12], columns=4), world.fps)
    scores = exam.grade(clips)
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Watch the result: {run.samples / 'movie.gif'}")
    print(f"Play: uv run python chapters/ch12_actions/summary.py play {run.folder}")


KEYS = {"w": "up", "a": "left", "s": "down", "d": "right", " ": "none"}


def paint(frame):
    """Draw a picture [H, W, 3] in the terminal. Each pixel becomes two colored spaces."""
    colors = 16 + (frame / 51).round().astype(int) @ [36, 6, 1]  # terminals know 216 colors
    for row in colors:
        print("".join(f"\033[48;5;{color}m  " for color in row) + "\033[0m")


def play(folder):
    """Steer the world of a finished run."""
    device, folder = pick_device(), Path(folder)
    weights, facts = load_checkpoint(folder / "checkpoints" / "last" / "model.safetensors")
    size, world = facts["settings"]["model"], WorldSettings(**facts["settings"]["world"])
    model = make_model(ModelSettings(**size), world).to(device)
    average = {name[8:]: x for name, x in weights.items() if name.startswith("average.")}
    model.load_state_dict(average)
    clip = make_clip(int(torch.randint(1000, ()).item()), world.features, world)
    game = Game(model, to_model(clip.frames[None, :1], device))
    frames = [clip.frames[0]]
    paint(frames[0])
    while "q" not in (typed := input("w a s d, then Enter. q ends the game: ") or " "):
        for letter in typed:
            frames.append(to_frames(game.press(KEYS.get(letter, "none")))[0, 0])
            paint(frames[-1])
    save_gif(folder / "samples" / "game.gif", grid(np.stack(frames)[None], columns=1), world.fps)
    print(f"Share your game: {folder / 'samples' / 'game.gif'}")


def main(argv=None):
    """Run the chapter from the command line, or play."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["play"]:
        return guarded(lambda: play(*argv[1:]))
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
