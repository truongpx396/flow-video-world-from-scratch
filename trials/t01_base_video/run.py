"""Trial T1: can the laptop train the base video model, with split or full attention?"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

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

from flowworld.core.device import MemoryMeter, pick_device  # noqa: E402
from flowworld.world.clip import make_clip  # noqa: E402
from flowworld.world.colors import COLORS  # noqa: E402
from flowworld.world.render import SHAPES  # noqa: E402
from flowworld.world.scores import score  # noqa: E402

LABELS = len(SHAPES) * len(COLORS)
BAR = {"shape": 0.9, "steady": 0.9, "motion": 0.9}


def batch(step, size, device):
    """Fresh clips for every step, with a label for shape and color."""
    clips = [make_clip(1_000_000 + step * size + i) for i in range(size)]
    label = [
        SHAPES.index(c.objects[0]["shape"]) * 4 + list(COLORS).index(c.objects[0]["color"])
        for c in clips
    ]
    x = to_model(np.stack([c.frames for c in clips]), device)
    return x, torch.tensor(label, device=device)


def loss(model, step, size):
    device = next(model.parameters()).device
    x, label = batch(step, size, device)
    label = torch.where(torch.rand(size, device=device) < 0.1, LABELS, label)
    t = flow_times((size,), device)
    noisy, target = mix(x, t)
    return ((model(noisy, t[:, None].expand(-1, x.shape[1]), label) - target) ** 2).mean()


@torch.no_grad()
def sample(model, label, steps=20, guidance=1.5, seed=0):
    device = label.device
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(len(label), model.frames, 3, 32, 32, generator=generator).to(device)
    for i in range(steps):
        t = torch.full(x.shape[:2], i / steps, device=device)
        v, free = model(x, t, label), model(x, t, None)
        x = x + (free + guidance * (v - free)) / steps
    return x


def grade(frames, label):
    """Average scores against the object that was asked for."""
    rows = []
    for clip, wanted in zip(frames, label.tolist(), strict=True):
        thing = {"shape": SHAPES[wanted // 4], "color": list(COLORS)[wanted % 4]}
        average_speed = np.array([[[1.75, 0.0]]])
        rows.append(score(clip, SimpleNamespace(objects=[thing], velocities=average_speed)))
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention", choices=["split", "full"], default="split")
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--every", type=float, default=4, help="minutes between scores")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)
    model = VideoModel(attention=args.attention, labels=LABELS).to(device)
    print(f"{args.attention}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    label = torch.arange(4 * LABELS, device=device) % LABELS

    def evaluate(average):
        frames = to_frames(sample(average, label))
        np.save(RUNS / f"t01-{args.attention}" / "samples.npy", frames)
        return grade(frames, label)

    def passed(s):
        return all(s[k] >= v for k, v in BAR.items()) and 0.8 <= s["speed_ratio"] <= 1.2

    with MemoryMeter(device, every_seconds=5) as meter:
        name = f"t01-{args.attention}"
        _, scores, minutes = train(
            model,
            lambda model, average, step: loss(model, step, args.batch),
            args,
            evaluate,
            min(args.every, args.minutes),
            passed,
            name=name,
        )
    print(f"passed={passed(scores)} minutes={minutes:.1f}")
    what = "of the graphics card" if device.type == "cuda" else "with all programs"
    print(f"peak memory: {meter.peak_gb:.1f} GB {what}")


if __name__ == "__main__":
    main()
