"""`flowworld clip [COLOR SHAPE]`: make a clip with the small model that comes with the course."""

import argparse
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import torch

from flowworld.core.checkpoint import load_checkpoint
from flowworld.core.config import ConfigError, ModelSettings, WorldSettings
from flowworld.core.device import pick_device
from flowworld.flow.guidance import guided
from flowworld.flow.samplers import generate
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import LABELS, save_gif, to_frames

FIRST_MODEL = Path(__file__).resolve().parents[1] / "assets/first_clip/model.safetensors"
CLIPS = Path("runs/clips")
SCREEN = 384  # pixels per side of a saved clip, so that we can see something


def first_model(device="cpu") -> VideoDiT:
    """The model that comes with the course. It is a small copy of a chapter 05 model."""
    weights, facts = load_checkpoint(FIRST_MODEL)
    size = ModelSettings(**facts["settings"]["model"])
    world = WorldSettings(**facts["settings"]["world"])
    shape = (size.width, size.depth, size.heads, size.patch, world.frames, world.size)
    model = VideoDiT(*shape, attention=size.attention)
    model.load_state_dict({name: x.float() for name, x in weights.items()})  # saved with 16 bits
    return model.to(device).requires_grad_(False)


def draw_clips(model, things: list[str], steps=10, guidance=1.5, seed=0, watch=None) -> np.ndarray:
    """One clip [T, H, W, 3] for each thing, such as "red ball", drawn from noise."""
    device = next(model.parameters()).device
    label = torch.tensor([LABELS.index(thing) for thing in things], device=device)
    frames, size = len(model.moments), 32
    random = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(things), frames, 3, size, size, generator=random).to(device)
    return to_frames(generate(guided(model, label, guidance), noise, steps, watch=watch))


def enlarge(frames: np.ndarray) -> np.ndarray:
    """Repeat each pixel, so that a tiny clip [T, H, W, 3] fills a part of the screen."""
    times = max(1, SCREEN // frames.shape[1])
    return frames.repeat(times, axis=1).repeat(times, axis=2)


def new_file(name: str, ending: str) -> Path:
    """A file name in runs/clips/ that nobody uses yet, so that no clip is ever replaced."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    path, number = CLIPS / f"{name}{ending}", 1
    while path.exists():
        number += 1
        path = CLIPS / f"{name}-{number}{ending}"
    return path


def show_file(path: Path, show=webbrowser.open) -> None:
    """Open the file in the browser, because many picture programs do not play animations."""
    print(f"Saved: {path}")
    show(path.resolve().as_uri())


def main(argv: list[str] | None = None, show=webbrowser.open) -> int:
    parser = argparse.ArgumentParser(
        prog="flowworld clip", description=__doc__, epilog=f"You can ask for: {', '.join(LABELS)}"
    )
    parser.add_argument("thing", nargs="*", help="what to draw (default: red ball)")
    parser.add_argument("--steps", type=int, default=10, help="steps from noise to clip")
    parser.add_argument("--seed", type=int, default=0, help="another number gives another clip")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "cuda", "mps"],
        help="this model is so small that the processor is enough",
    )
    parser.add_argument("--no-open", action="store_true", help="only save the file")
    args = parser.parse_args(argv)
    thing = " ".join(args.thing).lower() or "red ball"
    if thing not in LABELS:
        print(f"The model never saw `{thing}`. It knows: {', '.join(LABELS)}", file=sys.stderr)
        return 2
    if args.steps < 1:
        print("--steps must be at least 1", file=sys.stderr)
        return 2
    try:
        device = pick_device(args.device)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"Drawing a {thing} from noise. Steps: {args.steps}.")
    begin = time.perf_counter()
    frames = draw_clips(first_model(device), [thing], args.steps, seed=args.seed)[0]
    print(f"Ready after {time.perf_counter() - begin:.1f} seconds.")
    path = new_file(thing.replace(" ", "-"), ".gif")
    save_gif(path, enlarge(frames))
    show_file(path, (lambda address: None) if args.no_open else show)
    return 0
