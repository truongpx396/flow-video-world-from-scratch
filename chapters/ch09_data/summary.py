"""Generated from chapters/ch09_data/main.py. Edit that file instead.

Run: python chapters/ch09_data/summary.py --config chapters/ch09_data/configs/smoke.toml
"""

from pathlib import Path

import av
import numpy as np
from PIL import Image

ENDINGS = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def find_videos(folder):
    """All video files in a folder and its subfolders, always in the same order."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in ENDINGS)


def read_video(path, size=32, fps=10, square=True):
    """Frames uint8 [T, H, W, 3] at a steady speed. The shorter side gets `size` pixels."""
    frames, wanted = [], 0.0
    with av.open(str(path)) as file:
        for frame in file.decode(video=0):
            if frame.time is None or frame.time < wanted - 1e-4:
                continue  # this moment is not needed
            picture = frame.to_image()
            wide, high = picture.size
            side = min(wide, high)
            left, top = ((wide - side) // 2, (high - side) // 2) if square else (0, 0)
            box = (left, top, wide - left, high - top)
            shape = (size, size) if square else (wide * size // side, high * size // side)
            picture = np.asarray(picture.resize(shape, Image.Resampling.BOX, box=box))
            while frame.time >= wanted - 1e-4:  # a slow video repeats its frames
                frames.append(picture)
                wanted += 1 / fps
    if not frames:
        raise ValueError("the file has no frames")
    return np.stack(frames)


def save_video(path, frames, fps=10, quality=20):
    """Write frames [T, H, W, 3] to a file. A lower `quality` number means a better picture."""
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=fps, options={"crf": str(quality)})
        coder = stream.codec_context
        coder.height, coder.width, coder.pix_fmt = *frames.shape[1:3], "yuv420p"
        for frame in frames:
            file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        file.mux(stream.encode())  # the frames that are still waiting


import numpy as np
from av.error import FFmpegError

from flowworld.data.read_video import find_videos, read_video


def changes(frames, places=16):
    """How much each frame differs from the one before: 0 is equal, 1 is completely new."""
    side = frames.shape[1] // places
    small = frames.astype(float).reshape(len(frames), places, side, places, side, 3).mean((2, 4))
    difference = np.abs(np.diff(small, axis=0)).sum((1, 2, 3))
    return difference / np.maximum((small[1:] + small[:-1]).sum((1, 2, 3)), 1e-6)


def find_cuts(frames, least=0.1, times=1.5):
    """The numbers of the frames that start a new part."""
    change, cuts = changes(frames), []
    for i in range(len(change)):
        neighbors = np.r_[change[max(0, i - 2) : i], change[i + 1 : i + 3]]
        if len(neighbors) and change[i] > least and change[i] > times * neighbors.max():
            cuts.append(i + 1)
    return cuts


def fingerprint(frames, places=8):
    """Which places are brighter than average, at four moments of the clip."""
    moments = frames[np.linspace(0, len(frames) - 1, 4).astype(int)].astype(float)
    side = frames.shape[1] // places
    small = moments.reshape(4, places, side, places, side, 3).mean((2, 4))
    return (small > small.mean((1, 2), keepdims=True)).reshape(-1)


def difference(a, b):
    """The share of bright places that two fingerprints do not have in common."""
    return (a ^ b).sum() / max((a | b).sum(), 1)


def problem_with(frames, known, still=0.5, same=0.15):
    """Why a clip should be removed, or nothing. `known` maps names to earlier fingerprints."""
    if np.abs(np.diff(frames.astype(float), axis=0)).mean() < still:
        return "nothing moves"
    mark = fingerprint(frames)
    for name, other in known.items():
        if difference(mark, other) < same:
            return f"copy of {name}"
    return ""


def clean_folder(folder, length, size=32, fps=10):
    """Good clips [N, length, size, size, 3], and a report with one line for each decision."""
    clips, report, known = [], [], {}

    def note(path, first, last, reason):
        facts = {"file": path.name, "first": first, "last": last}
        report.append(facts | {"kept": not reason, "reason": reason})

    for path in find_videos(folder):
        try:
            video = read_video(path, size, fps)
        except (FFmpegError, ValueError):
            note(path, 0, 0, "cannot be read")
            continue
        borders = [0, *find_cuts(video), len(video)]
        for start, end in zip(borders, borders[1:], strict=False):
            if end - start < length:
                note(path, start, end, "too short")
            for first in range(start, end - length + 1, length):
                clip = video[first : first + length]
                reason = problem_with(clip, known)
                note(path, first, first + length, reason)
                if not reason:
                    clips.append(clip)
                    known[f"{path.name}, frame {first}"] = fingerprint(clip)
    shape = (0, length, size, size, 3)
    return np.stack(clips) if clips else np.zeros(shape, np.uint8), report


import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.data.read_video import save_video
from flowworld.world.clip import make_clip

KINDS = {"good": 0.45, "cut": 0.2, "still": 0.1, "copy": 0.15, "short": 0.05, "broken": 0.05}


def make_messy_folder(folder, count, length, seed=0):
    """Video files with planted mistakes. Returns the truth about each file."""
    folder.mkdir(parents=True, exist_ok=True)
    rng, truth, originals = np.random.default_rng(seed), {}, []
    world = WorldSettings(size=96, frames=2 * length)
    for number in range(count):
        name = f"video_{number:05}.mp4"
        kind = str(rng.choice(list(KINDS), p=list(KINDS.values()))) if number else "good"
        frames, cut = make_clip(int(rng.integers(2**31)), [], world).frames, None
        if kind == "cut":
            cut = int(rng.integers(length // 2, 3 * length // 2 + 1))
            frames[cut:] = make_clip(int(rng.integers(2**31)), [], world).frames[cut:]
        elif kind == "still":
            frames[:] = frames[0]
        elif kind == "short":
            frames = frames[: length // 2]
        elif kind == "copy":
            frames = originals[rng.integers(len(originals))]
        else:
            originals.append(frames)
        faster, border = rng.integers(1, 3), 32 * rng.integers(0, 2)
        shown = frames.repeat(faster, axis=0)
        shown = np.pad(shown, ((0, 0), (0, 0), (border, border), (0, 0)))
        save_video(folder / name, shown, 10 * int(faster), int(rng.integers(18, 28)))
        if kind == "broken":  # half of the file was never downloaded
            (folder / name).write_bytes((folder / name).read_bytes()[:500])
        truth[name] = {"kind": kind, "cut": cut}
    return truth


from flowworld.world.clip import FAST_WORD, describe
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES
from flowworld.world.scores import SOME_OBJECT, big_enough, common_speed, look_at, only_color


def write_caption(frames):
    """Describe a clip [T, H, W, 3] of our world, such as "a red ball, fast"."""
    size, objects, paths = frames.shape[1], [], []
    for color in COLORS:
        seen = look_at(only_color(frames, color))
        there = (seen["fit"].max(0) >= SOME_OBJECT) & big_enough(seen, size)
        if there.mean() > 0.5:  # visible in most frames
            shape = SHAPES[seen["fit"].mean(1).argmax()]
            objects.append({"color": color, "shape": shape})
            paths.append(seen["centers"])
    if not objects:
        return ""
    return describe(objects, common_speed(paths, size) * 32 / size >= FAST_WORD)


import math
import random

import torch.nn.functional as F


def choose_bucket(shape, buckets):
    """The bucket (frames, height, width) that loses least, or None if the clip is too short."""
    frames, height, width = shape
    longest = max((b[0] for b in buckets if b[0] <= frames), default=None)
    fitting = [b for b in buckets if b[0] == longest]
    return min(
        fitting, key=lambda b: abs(math.log(width / height) - math.log(b[2] / b[1])), default=None
    )


def fit_to_bucket(clip, bucket):
    """Cut a clip [T, C, H, W] to the form of the bucket, from the middle, and shrink it."""
    frames, high, wide = bucket
    height, width = clip.shape[-2:]
    scale = min(height / high, width / wide)
    h, w = round(high * scale), round(wide * scale)
    top, left = (height - h) // 2, (width - w) // 2
    clip = clip[:frames, :, top : top + h, left : left + w]
    return F.interpolate(clip, (high, wide), mode="bilinear", antialias=True)


def bucket_batches(shapes, buckets, batch, seed=0):
    """Mixed batches (bucket, numbers of the clips). Each clip is used once, if it fits."""
    groups = {}
    for number, shape in enumerate(shapes):
        groups.setdefault(choose_bucket(shape, buckets), []).append(number)
    groups.pop(None, None)  # clips that are too short for every bucket
    rng, batches = random.Random(seed), []
    for bucket, numbers in groups.items():
        rng.shuffle(numbers)
        batches += [(bucket, numbers[i : i + batch]) for i in range(0, len(numbers), batch)]
    rng.shuffle(batches)  # otherwise the model sees only wide clips for a long time
    return batches


import json
import shutil
from collections import Counter

import torch
from av.error import FFmpegError

from flowworld.core.estimate import seconds_per_step
from flowworld.core.run import Run, guarded, parse_command
from flowworld.data.captions import write_caption
from flowworld.data.clean import clean_folder, find_cuts
from flowworld.data.read_video import find_videos, read_video
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import grid, save_gif, to_frames, to_model
from flowworld.world.scores import score_many


def careless_clips(folder, length):
    """Everything that can be read, in equal pieces, without looking at it."""
    clips = []
    for path in find_videos(folder):
        try:
            video = read_video(path)
        except (FFmpegError, ValueError):
            continue
        clips += [video[i : i + length] for i in range(0, len(video) - length + 1, length)]
    return np.stack(clips)


def report_facts(report, clips):
    """What the cleaning did, as shares from 0 to 1, and how many clips have a caption."""
    reasons = Counter(line["reason"].split(" of ")[0] or "kept" for line in report)
    facts = {f"share_{name.replace(' ', '_')}": n / len(report) for name, n in reasons.items()}
    captions = [write_caption(clip) for clip in clips]
    return facts | {"share_with_caption": float(np.mean([bool(text) for text in captions]))}


def train_on(clips, run, name):
    """Train one video model on a fixed set of clips. It is saved under its name."""
    config, device = run.config, run.device
    size, train = config.model, config.train
    torch.manual_seed(config.run.seed)
    model = VideoDiT(
        size.width, size.depth, size.heads, size.patch, config.world.frames
    ).to(device)  # fmt: skip
    data = to_model(clips, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.lr)

    def one_step():
        chosen = torch.randint(len(data), (train.batch,), device=device)
        loss = flow_loss(model, data[chosen], config.flow.time_sampling)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    for step in run.steps(model, optimizer, name):
        optimizer.param_groups[0]["lr"] = train.lr * min(
            1, (step + 1) / 100, 5 * (1 - step / train.steps)
        )
        if step == 0:
            minutes = seconds_per_step(one_step) * train.steps / 60
            print(f"about {minutes:.1f} minutes for this model", flush=True)
        one_step()
    return model


def look_at_new_clips(model, config, device, count=48):
    """New clips from fixed noise, their scores, and the share of clips with a jump."""
    noise = torch.randn(
        (count, config.world.frames, 3, 32, 32), generator=torch.Generator().manual_seed(0)
    )
    clips = to_frames(generate(model, noise.to(device), config.flow.steps))
    scores = score_many(clips)
    scores["share_with_jump"] = float(np.mean([bool(find_cuts(clip)) for clip in clips]))
    return clips, scores


def run_chapter(argv):
    """Clean a messy folder. Then train on clean and on messy clips, and compare."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch09", device=device, resume=resume, data="practice-world-1")
    print(f"Device: {device.type} | seed: {config.run.seed} | folder: {run.folder}")
    print("Expected time: shown before each model | download: none | cost: none", flush=True)
    length, metrics = config.world.frames, {}
    with run.meter:
        folder = run.folder / "messy"
        shutil.rmtree(folder, ignore_errors=True)  # a stopped run may have left half of it
        count = max(40, config.train.steps // 5)
        print(f"Making {count} videos with mistakes, then cleaning them ...", flush=True)
        make_messy_folder(folder, count, length, config.run.seed)
        clean, report = clean_folder(folder, length)
        (run.folder / "report.json").write_text(json.dumps(report, indent=1))
        metrics |= report_facts(report, clean)
        print(f"{len(clean)} clean clips. The reasons are in {run.folder / 'report.json'}")
        for name, clips in (("clean", clean), ("messy", careless_clips(folder, length))):
            model = train_on(clips, run, name)
            if run.hit_time_limit:
                print("Continue with --resume and a higher run.max_hours")
                return
            made, scores = look_at_new_clips(model, config, device)
            metrics |= {f"{name}_{key}": value for key, value in scores.items()}
            save_gif(run.samples / f"{name}.gif", grid(made[:12], columns=6))
            print(f"{run.minutes:.1f} minutes, {name}: {scores}", flush=True)
    run.finish(metrics)
    print(f"Look at your clips: {run.samples}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
