"""Trial T3: does the model follow short prompts in rooms with two or three objects?"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import RUNS, add_run_options, train  # noqa: E402

from flowworld.core.config import WorldSettings  # noqa: E402
from flowworld.core.device import MemoryMeter, pick_device  # noqa: E402
from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss  # noqa: E402
from flowworld.models.text import read_words  # noqa: E402
from flowworld.train.optimizers import MuonAdamW  # noqa: E402
from flowworld.world.batches import caption_batch, to_frames  # noqa: E402
from flowworld.world.clip import make_clip  # noqa: E402
from flowworld.world.scores import score_prompts  # noqa: E402

WORLD = WorldSettings(features=["collisions"], frames=16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--way", choices=["add", "cross", "row"], default="cross")
    parser.add_argument("--minutes", type=float, default=180)
    parser.add_argument("--every", type=float, default=5, help="minutes between scores")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)
    model = PromptDiT(width=192, depth=6, heads=6, frames=16, way=args.way).to(device)
    print(f"{args.way}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    prompts = [make_clip(seed, WORLD.features, WORLD).caption for seed in range(64)]
    others = prompts[1:] + prompts[:1]
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(64, 16, 3, 32, 32, generator=generator).to(device)

    def make_loss(model, average, step):
        clips, captions = caption_batch(args.batch, WORLD, device)
        return prompt_loss(model, clips, read_words(captions, device=device), picture=0)

    def evaluate(average):
        words = read_words(prompts, device=device)
        with torch.no_grad():
            parts = [
                to_frames(make_clips(average, some, some_words, args.guidance, 10))
                for some, some_words in zip(noise.split(16), words.split(16), strict=True)
            ]
        clips = np.concatenate(parts)
        np.save(RUNS / f"t03-{args.way}" / "samples.npy", clips)
        scores = score_prompts(clips, prompts)
        scores["prompt_of_another_clip"] = score_prompts(clips, others)["prompt"]
        return {name: round(value, 3) for name, value in scores.items()}

    def passed(scores):
        return scores["prompt"] >= 0.9

    with MemoryMeter(device, every_seconds=5) as meter:
        _, scores, minutes = train(
            model,
            make_loss,
            args,
            evaluate,
            min(args.every, args.minutes),
            passed,
            name=f"t03-{args.way}",
            make_optimizer=MuonAdamW,
        )
    print(f"passed={passed(scores)} minutes={minutes:.1f}")
    print(f"peak memory: {meter.peak_gb:.1f} GB")


if __name__ == "__main__":
    main()
