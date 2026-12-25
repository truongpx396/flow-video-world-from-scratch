"""Trial T2: is the frame autoencoder good enough, and what do latents and Muon save?

Run the parts in this order: --what autoencoder, --what simple, --what fast, --what compare.
`simple` works on 64 x 64 pixels with simple attention and AdamW. `fast` works on latents with
fast attention and Muon. Both use an average of the weights and stop when they meet the bar.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import RUNS, add_run_options, train  # noqa: E402

from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.core.device import MemoryMeter, pick_device  # noqa: E402
from flowworld.flow.guidance import guided, label_loss  # noqa: E402
from flowworld.flow.samplers import generate  # noqa: E402
from flowworld.models.attention import simple_attention  # noqa: E402
from flowworld.models.frame_autoencoder import (  # noqa: E402
    FrameAutoencoder,
    rebuild_loss,
    set_normal_range,
)
from flowworld.models.video_dit import VideoDiT  # noqa: E402
from flowworld.train.optimizers import MuonAdamW  # noqa: E402
from flowworld.world.batches import (  # noqa: E402
    LABELS,
    caption_batch,
    clip_batch,
    to_frames,
    to_model,
)
from flowworld.world.clip import make_clip  # noqa: E402
from flowworld.world.scores import score_asked, score_many  # noqa: E402

WORLD = WorldSettings(size=64, frames=16)
CROWD = WorldSettings(features=["collisions"], size=64, frames=4)
BAR = {"shape": 0.9, "steady": 0.9, "motion": 0.9}


def frames_batch(device):
    return caption_batch(16, CROWD, device)[0].flatten(0, 1)


def train_autoencoder(args, device):
    """The autoencoder learns from crowds, and must rebuild clips that it has never seen."""
    real = [make_clip(seed, [], WORLD) for seed in range(64)]
    clips = to_model(np.stack([clip.frames for clip in real]), device)

    def evaluate(average):
        with torch.no_grad():
            parts = [to_frames(average.decode(average.encode(c))) for c in clips.split(8)]
        return {k: round(v, 3) for k, v in score_many(np.concatenate(parts), real).items()}

    def passed(scores):
        return scores["shape"] >= 0.95 and scores["motion"] >= 0.95

    model = FrameAutoencoder().to(device)
    average, scores, _ = train(
        model,
        lambda model, average, step: rebuild_loss(model, frames_batch(device)),
        args,
        evaluate,
        min(2, args.minutes),
        passed,
        lr=2e-3,
        name="t02-autoencoder",
    )
    set_normal_range(average, frames_batch(device))
    torch.save(average.state_dict(), RUNS / "t02-autoencoder" / "ready.pt")
    print("fewer tokens:", (64 // 4) ** 2 // (16 // 2) ** 2, "times")
    return passed(scores)


def train_video(args, device):
    """The same model with and without the speed-ups, until both reach the same scores."""
    fast, autoencoder = args.what == "fast", None
    if fast:
        path = RUNS / "t02-autoencoder" / "ready.pt"
        if not path.exists():
            raise SystemExit("Run this first: --what autoencoder")
        autoencoder = FrameAutoencoder().to(device).requires_grad_(False)
        autoencoder.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    shape = {"patch": 2, "size": 16, "channels": 4} if fast else {"patch": 4, "size": 64}
    model = VideoDiT(width=192, depth=6, heads=6, frames=16, **shape).to(device)
    if not fast:
        for block in model.blocks:
            block.ask.look = simple_attention
    label = torch.arange(48, device=device) % len(LABELS)
    noise = torch.randn(48, 16, *((4, 16, 16) if fast else (3, 64, 64)))
    noise = noise.to(device)

    def make_loss(model, average, step):
        clips, wanted = clip_batch(args.batch, WORLD, device)
        with torch.no_grad():
            data = autoencoder.encode(clips) if fast else clips
        return label_loss(model, data, wanted, "logit-normal")

    def evaluate(average):
        parts = []
        for some, names in zip(noise.split(12), label.split(12), strict=True):
            made = generate(guided(average, names, 1.5), some, 10)
            with torch.no_grad():
                parts.append(to_frames(autoencoder.decode(made) if fast else made))
        return {k: round(v, 3) for k, v in score_asked(np.concatenate(parts), label.cpu()).items()}

    def passed(scores):
        return all(scores[name] >= least for name, least in BAR.items())

    optimizer = {"make_optimizer": MuonAdamW} if fast else {}
    every, name = min(args.every, args.minutes), f"t02-{args.what}"
    _, scores, _ = train(model, make_loss, args, evaluate, every, passed, name=name, **optimizer)
    return passed(scores)


def compare():
    """How many times longer the simple version needs. Both must have met the bar."""
    facts = [
        json.loads((RUNS / f"t02-{x}" / "summary.json").read_text()) for x in ("simple", "fast")
    ]
    if facts[0]["machine"] != facts[1]["machine"]:
        raise SystemExit("The two runs come from different computers, so their times say nothing.")
    for entry in facts:
        print(f"{entry['name']}: {entry['minutes']} minutes, bar met: {entry['passed']}")
    ratio = facts[0]["minutes"] / facts[1]["minutes"]
    print(f"time simple / fast: {ratio:.2f}")
    return facts[0]["passed"] and facts[1]["passed"] and ratio >= 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--what", choices=["autoencoder", "simple", "fast", "compare"], required=True
    )
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument("--every", type=float, default=5, help="minutes between scores")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    if args.what == "compare":
        print(f"passed={compare()}")
        return
    device = pick_device()
    torch.manual_seed(args.seed)
    with MemoryMeter(device, every_seconds=5) as meter:
        run = train_autoencoder if args.what == "autoencoder" else train_video
        print(f"passed={run(args, device)}")
    print(f"peak memory: {meter.peak_gb:.1f} GB")


if __name__ == "__main__":
    main()
