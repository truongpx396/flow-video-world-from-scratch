"""`flowworld score RUN_OR_CLIP`: print the scores next to what we expect."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence, UnidentifiedImageError

from flowworld.core.config import WorldSettings
from flowworld.core.results import NOT_MEASURED, RESULTS, read_result
from flowworld.world.clip import FASTEST, SLOWEST
from flowworld.world.colors import COLORS
from flowworld.world.scores import SMALLEST, find_wall, only_color, score

FRAME_MS = 1000 / WorldSettings().fps
SIZES = (32, 64)  # pixels per side in the Practice World
AVERAGE = (SLOWEST + FASTEST) / 2
REAL = {name: (0.99, 1.0) for name in ("shape", "steady", "motion")}
REAL["speed_ratio"] = (SLOWEST / AVERAGE, FASTEST / AVERAGE)  # real objects are slow or fast


class NotAClip(Exception):
    """The file cannot be scored. The message says why."""


def read_clip(path: Path) -> np.ndarray:
    """The frames [T, H, W, 3] of a saved clip, in their true size."""
    try:
        with Image.open(path) as file:
            pictures = []
            for picture in ImageSequence.Iterator(file):
                # Equal frames in a row are saved as one frame that stays longer.
                times = max(1, round(picture.info.get("duration", FRAME_MS) / FRAME_MS))
                pictures += [np.asarray(picture.convert("RGB"))] * times
    except FileNotFoundError:
        raise NotAClip(f"there is no file or run folder {path}") from None
    except UnidentifiedImageError:
        raise NotAClip(f"{path} is no GIF. Movies with sound cannot be scored here") from None
    frames = np.stack(pictures)
    high, wide = frames.shape[1:3]
    for size in SIZES:
        times = wide // size
        if high != wide or wide % size:
            continue
        small = frames[:, ::times, ::times]
        if (small.repeat(times, 1).repeat(times, 2) == frames).all():
            return small
    raise NotAClip(f"{path} does not show one single clip of the Practice World")


def score_file(path: Path) -> dict[str, float]:
    """The scores of one saved clip with one object."""
    frames = read_clip(path)
    if len(frames) < 3:
        raise NotAClip(f"{path} has only {len(frames)} frames. Motion needs at least 3")
    enough = SMALLEST * (frames.shape[1] / 32) ** 2
    seen = [
        color
        for color in COLORS
        if ((only_color(frames, color) > 60).any(-1).sum((1, 2)) > enough).mean() > 0.5
    ]
    if len(seen) > 1 or find_wall(frames).any():
        raise NotAClip("this command can only judge clips with one object and without a wall")
    return score(frames)


def table(title: str, scores: dict[str, float], expected: dict[str, tuple[float, float]]) -> str:
    """One line per score. Without an expected range, we say that it is not yet measured."""
    lines = [f"{'score':24}{'yours':>7}   {title}"]
    for name, value in scores.items():
        if name not in expected:
            lines.append(f"{name:24}{value:7.2f}   {NOT_MEASURED}")
            continue
        low, high = expected[name]
        place = "inside" if low - 0.005 <= value <= high + 0.005 else "outside"
        lines.append(f"{name:24}{value:7.2f}   {low:.2f} to {high:.2f}, {place}")
    return "\n".join(lines)


def find_reference(settings_sha: str, results: Path) -> dict | None:
    """Our measured result for exactly the same settings, if there is one."""
    for path in sorted(Path(results).glob("*.json")):
        result = read_result(path.stem, results)
        if result["kind"] == "reference" and result["settings_sha"] == settings_sha:
            return result
    return None


def main(argv: list[str] | None = None, results: Path = RESULTS) -> int:
    parser = argparse.ArgumentParser(prog="flowworld score", description=__doc__)
    parser.add_argument("place", type=Path, help="a run folder such as runs/ch05, or a GIF")
    place = parser.parse_args(argv).place
    if not place.is_dir():
        try:
            print(table("real clips", score_file(place), REAL))
        except NotAClip as error:
            print(f"Cannot score this: {error}", file=sys.stderr)
            return 2
        return 0
    if not (place / "result.json").is_file():
        print(f"{place} has no result.json. Has the run finished?", file=sys.stderr)
        return 2
    run = json.loads((place / "result.json").read_text(encoding="utf-8"))
    reference = find_reference(run["settings_sha"], results)
    ranges = {}
    if reference:
        ranges = {name: (x["low"], x["high"]) for name, x in reference["metrics"].items()}
    title = f"expected, from {reference['id']}" if reference else "expected"
    print(table(title, run["metrics"], ranges))
    if not reference:
        print("We have no measured result for exactly these settings.")
    return 0
