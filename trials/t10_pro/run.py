"""Trial T10: do the pro techniques show a clear effect at laptop size?

Run the checks in this order. Each one may take 3 hours at most:
1. `--what base`: a video model that has never seen a triangle. The next three start from it.
2. `--what object`: it learns triangles from 200 clips, with small add-on tables.
3. `--what judge`: tuning with pairs of its own clips. The judge is the score `motion`.
4. `--what bits`: the same model with 8 and 4 bits per weight. This takes only minutes.
5. `--what experts`: a new model with 4 experts per block, balanced.

This trial was written after its chapters, so it uses their library code.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import RUNS, add_run_options, train, write_safely  # noqa: E402

from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.core.device import MemoryMeter, pick_device  # noqa: E402
from flowworld.flow.paths import mix, pick_times  # noqa: E402
from flowworld.flow.samplers import euler_step, generate  # noqa: E402
from flowworld.models.moe import use_experts  # noqa: E402
from flowworld.models.quantize import megabytes, shrink  # noqa: E402
from flowworld.models.video_dit import VideoDiT  # noqa: E402
from flowworld.train.lora import add_lora  # noqa: E402
from flowworld.train.preference import follow_the_judge, pair_up  # noqa: E402
from flowworld.world.batches import (  # noqa: E402
    LABELS,
    clip_batch,
    label_of,
    random_clips,
    to_frames,
    to_model,
)
from flowworld.world.scores import score  # noqa: E402

WORLD = WorldSettings()
NEW = "triangle"
OLD_LABELS = [number for number, name in enumerate(LABELS) if NEW not in name]
NEW_LABELS = [number for number, name in enumerate(LABELS) if NEW in name]
FEW = 200


def new_model(device):
    model = VideoDiT(width=192, depth=6, heads=6, patch=4)
    torch.nn.init.constant_(model.leave.bias, -1.0)
    return model.to(device)


def clips_with(count, new, device):
    """Clips only with the new object, or only without it."""
    found = []
    while len(found) < count:
        clips = random_clips(2 * count, WORLD)
        found += [clip for clip in clips if (clip.objects[0]["shape"] == NEW) == new]
    frames = to_model(np.stack([clip.frames for clip in found[:count]]), device)
    return frames, torch.tensor([label_of(clip) for clip in found[:count]], device=device)


def flow_loss(model, clips, labels):
    t = pick_times(len(clips), "logit-normal", clips.device)
    x_t, way = mix(clips, torch.randn_like(clips), t)
    return (model(x_t, t, labels) - way).square().mean()


@torch.no_grad()
def draw(model, labels, seed):
    """Clips [B, T, C, H, W] for these labels."""
    noise = torch.randn(len(labels), 16, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
    parts = zip(noise.to(labels.device).split(16), labels.split(16), strict=True)
    return torch.cat(
        [generate(lambda x, t, y=y: model(x, t, y), x, 20, euler_step) for x, y in parts]
    )


def judge(clips, labels):
    """The scores of each clip."""
    rows = []
    for clip, label in zip(to_frames(clips), labels.tolist(), strict=True):
        color, shape = LABELS[label].split()
        thing = {"color": color, "shape": shape}
        speed = np.array([[[1.75, 0.0]]])  # the average of all real clips
        rows.append(score(clip, SimpleNamespace(objects=[thing], wall=(0, 0), velocities=speed)))
    return rows


def exam(model, kinds, device, count=64):
    """The average scores for these labels, always with the same noise."""
    labels = torch.tensor([kinds[i % len(kinds)] for i in range(count)], device=device)
    rows = judge(draw(model, labels, seed=12345), labels)
    return {name: round(float(np.mean([row[name] for row in rows])), 3) for name in rows[0]}


def load_base(device):
    """The finished model of `--what base`."""
    path = RUNS / "t10-base" / "model.pt"
    if not path.exists():
        raise SystemExit("Run `--what base` first")
    model = new_model(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def base(args, device):
    """Videos with balls and squares only."""

    def loss(model, average, step):
        return flow_loss(model, *clips_with(args.batch, False, device))

    def passed(scores):
        return scores["shape"] >= 0.9 and scores["steady"] >= 0.9 and scores["motion"] >= 0.7

    def evaluate(model):
        return exam(model, OLD_LABELS, device)

    _, scores, _ = train(
        new_model(device), loss, args, evaluate, args.every, passed, name="t10-base"
    )
    return scores


def new_object(args, device):
    """200 clips with the new object, and small add-on tables."""
    model = add_lora(load_base(device), rank=16)
    model.name.requires_grad_(True)
    torch.manual_seed(args.seed)
    clips, labels = clips_with(FEW, True, device)

    def loss(model, average, step):
        some = torch.randint(FEW, (args.batch,))
        return flow_loss(model, clips[some], labels[some])

    def evaluate(model):
        old = exam(model, OLD_LABELS, device)
        return {"new_object_shape": exam(model, NEW_LABELS, device)["shape"], "old_objects": old}

    def passed(scores):
        return scores["new_object_shape"] >= 0.8

    _, scores, _ = train(
        model, loss, args, evaluate, args.every, passed, lr=5e-4, name="t10-object"
    )
    return scores | {"new_object_clips": FEW}


def preference(args, device):
    """Rounds of new clips, pairs with similar speed, and a few steps for each round."""
    model, start = add_lora(load_base(device), rank=16), time.monotonic()
    before = exam(model, OLD_LABELS, device)
    print("before:", before, flush=True)
    old, scores, number = torch.tensor(OLD_LABELS, device=device), before, 0
    while (time.monotonic() - start) / 60 < args.minutes:
        labels = old[torch.randint(len(old), (128,))]
        clips = draw(model, labels, seed=args.seed * 1000 + number)
        rows = judge(clips, labels)
        marks, speed = (
            torch.tensor([row[name] for row in rows]).nan_to_num()
            for name in ("motion", "speed_ratio")
        )
        alike = None if args.random_pairs else 100 * labels.cpu() + speed  # same label, too
        pairs = pair_up(marks, alike)
        follow_the_judge(model, clips, pairs, 50, args.batch, 1e-4, args.strength, [labels])
        number += 1
        if number % 5 == 0:
            scores = exam(model, OLD_LABELS, device)
            print(json.dumps({"round": number, "pairs": len(pairs[0]), **scores}), flush=True)
            if scores["speed_ratio"] < 0.7:
                break  # the judge is being fooled
    return {"motion_gain": round(scores["motion"] - before["motion"], 3), **scores}


def bits(args, device):
    """The same scores with fewer bits. A drop is compared with the original."""
    model, results = load_base(device), {}
    before = exam(model, OLD_LABELS, device)
    for name, small in (
        ("8_bits", shrink(model, 8, keep=())),
        ("4_bits_with_care", shrink(model, 4)),
        ("4_bits_everywhere", shrink(model, 4, keep=())),
    ):
        scores = exam(small, OLD_LABELS, device)
        drops = [1 - scores[key] / max(before[key], 1e-6) for key in ("shape", "steady", "motion")]
        results[name] = {
            "memory_left": round(megabytes(small) / megabytes(model), 3),
            "worst_score_drop": round(max(drops), 3),
            **scores,
        }
        print(name, results[name], flush=True)
    return {"original": before, **results}


def experts(args, device):
    """A model with 4 experts in each block, and the shares of their work."""
    model = new_model(device)
    layers = use_experts(model)

    def loss(model, average, step):
        flow = flow_loss(model, *clip_batch(args.batch, WORLD, device))
        return flow + 0.01 * sum(layer.uneven for layer in layers)

    def evaluate(model):
        scores = exam(model, OLD_LABELS + NEW_LABELS, device)
        shares = [layer.share.max().item() for layer in layers]
        return {"largest_share": round(max(shares), 3), **scores}

    _, scores, _ = train(
        model, loss, args, evaluate, args.every, lambda scores: False, name="t10-experts"
    )
    return scores


CHECKS = {
    "base": base,
    "object": new_object,
    "judge": preference,
    "bits": bits,
    "experts": experts,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--what", choices=list(CHECKS), required=True)
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--every", type=float, default=10, help="minutes between scores")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strength", type=float, default=1000, help="for --what judge")
    parser.add_argument("--random-pairs", action="store_true", help="for --what judge")
    add_run_options(parser)
    args = parser.parse_args()
    args.every = min(args.every, args.minutes)
    device = pick_device()
    torch.manual_seed(args.seed)
    start = time.monotonic()
    with MemoryMeter(device, every_seconds=5) as meter:
        scores = copy.deepcopy(CHECKS[args.what](args, device))
    facts = {"check": args.what, "minutes": round((time.monotonic() - start) / 60, 2)}
    facts |= {"peak_memory_gb": round(meter.peak_gb, 1), **scores}
    print(json.dumps(facts, indent=2))
    folder = RUNS / f"t10-{args.what}{'-random' if args.random_pairs else ''}"
    folder.mkdir(parents=True, exist_ok=True)
    write_safely(folder / "result.json", lambda p: p.write_text(json.dumps(facts, indent=2)))


if __name__ == "__main__":
    main()
