"""`flowworld world`: save a clip of the real Practice World, and say everything that is true."""

import argparse
import itertools
import sys
import webbrowser

from flowworld.cli.clip import enlarge, new_file, show_file
from flowworld.core.config import closest
from flowworld.world.batches import save_gif, save_movie
from flowworld.world.clip import ACTIONS, FEATURES, Clip, make_clip


def describe(clip: Clip) -> str:
    """The facts behind the pixels, one per line."""
    frames, size = clip.frames.shape[:2]
    lines = [f"Caption: {clip.caption}", f"Picture: {frames} frames of {size} x {size} pixels"]
    for k, thing in enumerate(clip.objects):
        (x, y), speed = clip.positions[0, k], (clip.velocities[0, k] ** 2).sum() ** 0.5
        move = "follows the buttons" if thing.get("yours") else f"{speed:.1f} pixels per frame"
        name = f"{thing['color']} {thing['shape']}"
        lines.append(f"Object:  {name}, starts at x = {x:.1f}, y = {y:.1f}, {move}")
    if any(clip.wall):
        first, after = clip.wall
        lines.append(f"Hidden:  a wall covers the pixel columns {first} to {after - 1}")
    if any(thing.get("yours") for thing in clip.objects):
        held = [
            f"{ACTIONS[action]} x {len(list(group))}"
            for action, group in itertools.groupby(clip.actions.tolist())
        ]
        lines.append(f"Your buttons, pressed by a random player: {', '.join(held)}")
    times = ", ".join(f"{hit['time_s']:.2f}" for hit in clip.impacts)
    lines.append(f"Impacts: {f'after {times} seconds' if times else 'none'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None, show=webbrowser.open) -> int:
    parser = argparse.ArgumentParser(prog="flowworld world", description=__doc__)
    parser.add_argument(
        "--features", default="", help=f"a list with commas in between, from: {', '.join(FEATURES)}"
    )
    parser.add_argument("--seed", type=int, default=0, help="another number gives another clip")
    parser.add_argument("--no-open", action="store_true", help="only save the file")
    args = parser.parse_args(argv)
    features = [name.strip() for name in args.features.split(",") if name.strip()]
    for name in features:
        if name not in FEATURES:
            hint = closest(name, list(FEATURES)) or f". Choose from: {', '.join(FEATURES)}"
            print(f"There is no feature `{name}`{hint}", file=sys.stderr)
            return 2
    if args.seed < 0:
        print("--seed must be 0 or more", file=sys.stderr)
        return 2
    clip = make_clip(args.seed, features)
    print(describe(clip))
    path = new_file(f"world-{args.seed}", ".mp4" if "sound" in features else ".gif")
    if "sound" in features:
        save_movie(path, enlarge(clip.frames), clip.audio)
    else:
        save_gif(path, enlarge(clip.frames))
    show_file(path, (lambda address: None) if args.no_open else show)
    return 0
