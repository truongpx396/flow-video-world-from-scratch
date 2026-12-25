"""Generated from chapters/ch06_measure/main.py. Edit that file instead.

Run: python chapters/ch06_measure/summary.py --config chapters/ch06_measure/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.flow.guidance import guided
from flowworld.flow.samplers import euler_step, generate
from flowworld.world.batches import LABELS, clip_batch, grid, label_of, save_gif, to_frames, to_model
from flowworld.world.clip import make_clip
from flowworld.world.scores import score, score_asked


class ByHeart:
    """The perfect flow matching model for a few known clips [K, T, C, H, W]."""

    def __init__(self, clips, labels, frames_talk=True):
        self.clips, self.labels, self.frames_talk = clips, labels, frames_talk

    def __call__(self, x_t, t, label=None):
        t = t[0].clamp(max=0.999)  # all clips of a batch have the same flow time here
        known, seen = self.clips.flatten(2), x_t.flatten(2)  # one long row for each frame
        together = torch.einsum("bfn,kfn->bkf", seen, known)
        fit = t * together - t**2 * known.square().sum(-1) / 2  # how likely, for each frame
        if self.frames_talk:
            fit = fit.sum(dim=2, keepdim=True)  # all frames decide together
        fit = fit / (1 - t) ** 2
        if label is not None:
            fit = fit.masked_fill((label[:, None] != self.labels)[..., None], -torch.inf)
        share = fit.softmax(dim=1).expand(-1, -1, seen.shape[1])
        guess = torch.einsum("bkf,kfn->bfn", share, known).view_as(x_t)
        return (guess - x_t) / (1 - t)


def known_clips(each=8, first_seed=0):
    """`each` clips for every label, with their labels."""
    found = {number: [] for number in range(len(LABELS))}
    seed = first_seed
    while min(map(len, found.values())) < each:
        clip = make_clip(seed)
        found[label_of(clip)].append(clip.frames)
        seed += 1
    frames = np.stack([frame for clips in found.values() for frame in clips[:each]])
    return to_model(frames), torch.arange(len(LABELS)).repeat_interleave(each)


def draw(model, wishes, steps=20):
    """Ask a model for clips. Returns numbers from 0 to 255."""
    shape = (len(wishes), 16, 3, 32, 32)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(wishes.device)
    return to_frames(generate(guided(model, wishes), noise, steps, euler_step))


import math

import torch
import torch.nn.functional as F
from torch import nn


def feature_distance(real, ours):
    """Compare the averages and spreads of two crowds of features [N, D]. 0 means equal."""
    real, ours = real.double().cpu(), ours.double().cpu()
    centers = (real.mean(0) - ours.mean(0)).square().sum()
    a, b = torch.atleast_2d(torch.cov(real.T)), torch.atleast_2d(torch.cov(ours.T))
    shared = torch.linalg.eigvals(a @ b).real.clamp(min=0).sqrt().sum()
    return (centers + a.trace() + b.trace() - 2 * shared).item()


class ClipReader(nn.Module):
    """A small network that names the object in a clip. Its last layer but one gives features."""

    def __init__(self, width=16, features=16, labels=12):
        super().__init__()
        self.look = nn.Sequential(  # each frame alone: 32 -> 16 -> 8 -> 4 pixels
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1), nn.ReLU(),
        )  # fmt: skip
        self.join = nn.Conv3d(4 * width, features, 3, padding=1)  # neighbors in time and space
        self.name = nn.Linear(features, labels)

    def features(self, clips):
        """A short description [B, features] of clips [B, T, C, H, W]."""
        seen = self.look(clips.flatten(0, 1)).unflatten(0, clips.shape[:2])
        return F.relu(self.join(seen.transpose(1, 2))).mean(dim=(2, 3, 4))

    def forward(self, clips):
        return self.name(self.features(clips))


def reader_loss(reader, batch, device="cpu"):
    """One batch of new clips: how badly does the network name the objects?"""
    clips, label = clip_batch(batch, device=device)
    return torch.nn.functional.cross_entropy(reader(clips), label)


@torch.no_grad()
def features_of(reader, clips, size=64):
    """Features of many clips, in small groups to save memory."""
    return torch.cat([reader.features(part) for part in clips.split(size)])


def blind_spots(reader, clips, few=24):
    """Distances that show what the score sees, as a share of the distance to melting clips."""
    clips = clips[torch.randperm(len(clips), generator=torch.Generator().manual_seed(0))]
    first, second = clips[::2], clips[1::2]
    still = second[:, :1].expand_as(second)  # every clip repeats its first frame
    fading = second * torch.linspace(1, 0, 16, device=clips.device).view(-1, 1, 1, 1)
    fading = fading - torch.linspace(0, 1, 16, device=clips.device).view(-1, 1, 1, 1)  # to black
    real = features_of(reader, first)
    scale = feature_distance(real, features_of(reader, fading))
    crowds = {"real": second, "frozen": still}
    shares = {k: feature_distance(real, features_of(reader, v)) / scale for k, v in crowds.items()}
    small = feature_distance(real[:few], features_of(reader, second[:few])) / scale
    return shares | {"real_few": small}


def by_luck(wins, games):
    """The chance to win at least this often if both models are equally good."""
    return sum(math.comb(games, k) for k in range(wins, games + 1)) / 2**games


def blind_order(pairs, seed=0):
    """For each pair: True if the first model is shown on the left. Keep it secret!"""
    return torch.rand(pairs, generator=torch.Generator().manual_seed(seed)) < 0.5


def honest_winner(a, b):
    """Compare the scores of two models over several seeds. Higher is better."""
    if min(len(a), len(b)) < 3:
        return "not enough seeds"
    if min(a) > max(b):
        return "the first"
    if min(b) > max(a):
        return "the second"
    return "no clear winner"


def broken_models(clips, labels, wishes):
    """Clips of one healthy and four broken models. Each bug is a single small mistake."""
    healthy = ByHeart(clips, labels)
    first_frame = clips[:, :1].expand_as(clips)  # the loader always reads frame 0
    strangers = ByHeart(clips, labels, frames_talk=False)  # each frame decides alone
    made = draw(healthy, wishes)

    def stops_early(x_t, t, label=None):
        return healthy(x_t, t, label) * (t[0] < 0.75)  # the last quarter of the way is missing

    return {
        "healthy": made,
        "frozen": draw(ByHeart(first_frame, labels), wishes),
        "swapped": made[..., ::-1].copy(),  # saved as blue, green, red
        "too early": draw(stops_early, wishes),
        "strangers": draw(strangers, wishes),
    }


CAUGHT_BY = {
    "frozen": "speed_ratio",
    "swapped": "shape",
    "too early": "steady",
    "strangers": "motion",
}


from pathlib import Path

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ConfigError
from flowworld.models.video_dit import VideoDiT


def my_clips(folder, wishes):
    """Clips of a model that you trained in chapter 05, such as `runs/ch05`."""
    path = Path(folder) / "checkpoints" / "last" / "model.safetensors"
    if not path.exists():
        raise ConfigError(f"no saved model in {folder}. Train chapter 05 first")
    weights, about = load_checkpoint(path)
    model, world = about["settings"]["model"], about["settings"]["world"]
    if (world["frames"], world["size"]) != (16, 32):
        raise ConfigError("this chapter examines models for 16 frames of 32 x 32 pixels")
    mine = VideoDiT(
        model["width"], model["depth"], model["heads"], model["patch"], attention=model["attention"]
    )
    mine.load_state_dict(weights)
    return draw(mine.to(wishes.device), wishes)


from flowworld.core.run import Run, guarded, parse_command
from flowworld.train.loop import train


def run_chapter(argv):
    """Train the feature network, and examine all models."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch06", device=device, resume=resume, data="practice-world-1")
    reader = ClipReader(config.model.width).to(device)
    train(run, reader, lambda: reader_loss(reader, config.train.batch, device))

    test_clips, test_labels = known_clips(each=40, first_seed=10_000)
    with torch.no_grad():
        names = torch.cat([reader(part.to(device)).argmax(1) for part in test_clips.split(64)])
    scores = {"right_names": (names.cpu() == test_labels).float().mean().item()}
    spots = blind_spots(reader, test_clips.to(device))
    scores |= {f"distance_{name}": value for name, value in spots.items()}

    clips, labels = known_clips()
    wishes = torch.arange(48) % len(LABELS)
    patients = broken_models(clips, labels, wishes)
    if config.train.start_from:
        patients["mine"] = my_clips(config.train.start_from, wishes.to(device))
    for name, made in patients.items():
        result = score_asked(made, wishes)
        print(f"{name:10}", {key: round(value, 2) for key, value in result.items()})
        scores |= {f"{name.replace(' ', '_')}_{key}": value for key, value in result.items()}
    save_gif(run.samples / "patients.gif", grid(row_by_row(patients), columns=8))
    run.finish(scores)
    print(f"Watch the patients: {run.samples / 'patients.gif'}")


def row_by_row(patients):
    """The first 8 clips of each model, one model per row."""
    return np.concatenate([made[:8] for made in patients.values()])


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
