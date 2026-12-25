"""Trial T4, early pass: does a tiny causal model follow four arrow actions?

The world here is a throwaway one: a ball that moves 2 pixels per frame in the direction of the
action, and stops at walls. The model learns with a separate noise level per frame.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import (  # noqa: E402
    RUNS,
    VideoModel,
    add_run_options,
    flow_times,
    mix,
    to_frames,
    to_model,
    train,
)

from flowworld.core.device import pick_device  # noqa: E402
from flowworld.world.render import coverage  # noqa: E402
from flowworld.world.scores import FAINT  # noqa: E402

MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])  # none, up, down, left, right
RADIUS, SPEED = 4.0, 2.0


def play(rng, n, frames=16):
    """Clips of a ball that follows random actions, each held for a few frames."""
    held = rng.integers(0, 5, (n, frames))
    for t in range(1, frames):
        keep = rng.random(n) < 0.7
        held[keep, t] = held[keep, t - 1]
    place = rng.uniform(RADIUS, 31 - RADIUS, (n, 2))
    path = np.zeros((n, frames, 2))
    for t in range(frames):  # action t moves the ball between frame t-1 and frame t
        if t:
            place = np.clip(place + SPEED * MOVES[held[:, t]], RADIUS, 31 - RADIUS)
        path[:, t] = place
    light = coverage("ball", path, RADIUS, 32)[..., None]
    return (light * np.array([230, 60, 50])).round().astype(np.uint8), held


@torch.no_grad()
def dream(model, first, actions, steps=10):
    """Make a video frame by frame. The model sees only the last 16 frames."""
    video = first
    for t in range(1, actions.shape[1]):
        start = max(0, t + 1 - model.frames)
        past, action = video[:, start:], actions[:, start : t + 1]
        new = torch.randn_like(first)
        time = torch.ones(action.shape, device=first.device)
        for i in range(steps):
            time[:, -1] = i / steps
            v = model(torch.cat([past, new], 1), time, action=action)[:, -1:]
            new = new + v / steps
        video = torch.cat([video, new.clamp(-1, 1)], 1)
    return video


def grade(frames, actions):
    """Share of steps in which the ball moved as told, away from walls."""
    light = frames.max(-1).astype(float)
    light[light < FAINT] = 0  # as in the scores: a haze that nobody can see does not count
    total = np.maximum(light.sum((2, 3)), 1e-6)
    grid = np.arange(32)
    x, y = (light.sum(2) * grid).sum(-1) / total, (light.sum(3) * grid).sum(-1) / total
    centers = np.stack([x, y], -1)
    moved = np.diff(centers, axis=1)
    wanted = SPEED * MOVES[actions[:, 1:]]
    reached = centers[:, :-1] + wanted
    free = ((reached >= RADIUS) & (reached <= 31 - RADIUS)).all(-1)
    alive = np.abs(total / np.median(total) - 1) < 0.3
    good = (np.linalg.norm(moved - wanted, axis=-1) < 1.0) & alive[:, 1:]
    return round(float(good[free].mean()), 3), round(float(alive[:, -1].mean()), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)
    model = VideoModel(width=144, depth=4, heads=6, causal=True, actions=5).to(device)

    def loss(model, average, step):
        rng = np.random.default_rng([args.seed, step])  # the same clips after a pause
        frames, held = play(rng, args.batch)
        x = to_model(frames, device)
        t = flow_times(x.shape[:2], device)
        t = torch.where(torch.rand_like(t) < 0.15, 1.0, t)  # clean past frames, as in play
        noisy, target = mix(x, t)
        error = (model(noisy, t, action=torch.tensor(held, device=device)) - target) ** 2
        return (error.mean((2, 3, 4)) * (t < 1)).sum() / (t < 1).sum()

    real, held = play(np.random.default_rng(999), 24, frames=24)
    held_t = torch.tensor(held, device=device)
    assert grade(real, held)[0] == 1.0  # real clips first

    def evaluate(average):
        torch.manual_seed(1)
        video = to_frames(dream(average, to_model(real[:, :1], device), held_t))
        np.save(RUNS / "t04-early" / "samples.npy", video)
        action, alive = grade(video, held)
        return {"action": action, "ball_still_there": alive}

    every = min(3, args.minutes)
    _, scores, minutes = train(
        model, loss, args, evaluate, every, lambda s: s["action"] >= 0.6, name="t04-early"
    )
    print(f"passed={scores['action'] >= 0.6} minutes={minutes:.1f}")


if __name__ == "__main__":
    main()
