"""Trial T6, early pass: can a tiny model put impact sounds at the right moment?

Sound is reduced to its loudness: 32 values per frame of 100 ms, in 4 tokens of 8 values. A clip
with `--causal` may use only the past, as the capstone needs (research.md D19).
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
from flowworld.world.clip import make_clip  # noqa: E402
from flowworld.world.scores import FAINT, score  # noqa: E402

PER_FRAME = 32  # loudness values per frame, 3.1 ms each
SOFTEST = 0.4  # pixels per frame. A slower touch makes no sound, as it can hardly be seen
LIMIT = 120  # ms, the early pass bar in trial.toml


def loudness(clip):
    """A sharp start at each impact, then a fade over about 60 ms. -1 is silence."""
    ms = np.arange(16 * PER_FRAME) * 100 / PER_FRAME
    out = np.zeros(len(ms))
    for hit in clip.impacts:
        if hit["speed"] < SOFTEST:
            continue
        after = ms - hit["time_s"] * 1000
        out = np.maximum(out, np.where(after >= 0, np.exp(-after / 60), 0))
    return out * 2 - 1


def batch(seeds):
    clips = [make_clip(int(s)) for s in seeds]
    sound = np.stack([loudness(c) for c in clips]).reshape(len(clips), 64, 8)
    return np.stack([c.frames for c in clips]), sound.astype(np.float32), clips


def sound_starts(sound):
    """Times in ms at which the loudness jumps up."""
    y = sound.reshape(-1)
    rise = y[4:] - y[:-4]
    starts, i = [], 0
    while i < len(rise):
        if rise[i] > 0.7:
            peak = i + int(np.argmax(rise[i : i + 6]))
            starts.append((peak + 4) * 100 / PER_FRAME)
            i += 24
        else:
            i += 1
    return starts


def seen_impacts(frames):
    """Times in ms at which the drawn object turns around, from lines fitted before and after."""
    light = frames.max(-1).astype(float)
    light[light < FAINT] = 0  # as in the scores: a haze that nobody can see does not count
    total = np.maximum(light.sum((1, 2)), 1e-6)
    grid = np.arange(32)
    found = []
    for places in ((light.sum(1) * grid).sum(1) / total, (light.sum(2) * grid).sum(1) / total):
        steps = np.diff(places)
        for t in range(1, len(steps) - 1):
            before, after = steps[t - 1], steps[t + 1]
            if before * after < 0 and min(abs(before), abs(after)) > 0.35:
                if abs(abs(before) - abs(after)) < 0.4:
                    # Two lines: through frame t with `before`, and through frame t+1 with `after`.
                    cross = (places[t + 1] - after * (t + 1) - places[t] + before * t) / (
                        before - after
                    )
                    if t - 0.3 <= cross <= t + 1.3:
                        found.append(cross * 100)
    return sorted(found)


def gaps(frames, sounds):
    """Average gap in ms, measured both ways, and the number of visible impacts.

    From each impact to the nearest sound, and from each sound to the nearest impact. The second
    way matters: noise has a sound start everywhere, so it is always close to every impact. A
    missing partner counts as 500 ms. Clips without a clear object do not count as seen. An impact
    in the first or last 100 ms cannot be seen, so the second way leaves out sounds near the ends.
    """
    there, back = [], []
    for clip, sound in zip(frames, sounds, strict=True):
        starts = sound_starts(sound)
        impacts = seen_impacts(clip) if score(clip)["steady"] >= 0.8 else []
        there += [min([abs(i - s) for s in starts], default=500.0) for i in impacts]
        inside = [s for s in starts if 150 < s < 1350]
        back += [min([abs(i - s) for i in impacts], default=500.0) for s in inside]
    if not there or not back:
        return 500.0, len(there)
    return float((np.minimum(there, 500).mean() + np.minimum(back, 500).mean()) / 2), len(there)


@torch.no_grad()
def sample(model, n, device, steps=20):
    torch.manual_seed(1)
    x = torch.randn(n, 16, 3, 32, 32, device=device)
    s = torch.randn(n, 64, 8, device=device)
    for i in range(steps):
        t = torch.full((n, 16), i / steps, device=device)
        v, w = model(x, t, sound=s)
        x, s = x + v / steps, s + w / steps
    return to_frames(x), s.cpu().numpy()


@torch.no_grad()
def sample_causal(model, n, device, steps=8):
    """Frame by frame. Each frame and its 4 sound tokens are finished before the next one."""
    torch.manual_seed(1)
    x = torch.randn(n, 16, 3, 32, 32, device=device)
    s = torch.randn(n, 64, 8, device=device)
    for f in range(16):
        t = torch.zeros(n, 16, device=device)
        t[:, :f] = 1
        for i in range(steps):
            t[:, f] = i / steps
            v, w = model(x, t, sound=s)
            x[:, f] += v[:, f] / steps
            s[:, 4 * f : 4 * f + 4] += w[:, 4 * f : 4 * f + 4] / steps
    return to_frames(x), s.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    add_run_options(parser)
    args = parser.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)

    frames, sounds, clips = batch(range(200))
    real, count = gaps(frames, sounds)
    chance, _ = gaps(frames, np.roll(sounds, 1, axis=0))
    print(f"{sum(len(c.impacts) for c in clips)} true impacts, {count} seen")
    print(f"real clips: {real:.0f} ms. With the sound of another clip: {chance:.0f} ms", flush=True)
    noise = np.random.default_rng(0).normal(size=sounds.shape)
    print(f"real clips with noise as sound: {gaps(frames, noise)[0]:.0f} ms", flush=True)
    assert real <= 20

    model = VideoModel(width=144, depth=4, heads=6, causal=args.causal, sound=8).to(device)

    def loss(model, average, step):
        start = 1_000_000 + step * args.batch
        frames, sound, _ = batch(range(start, start + args.batch))
        x, s = to_model(frames, device), torch.tensor(sound, device=device)
        shape = x.shape[:2] if args.causal else (len(x), 1)
        t = flow_times(shape, device).expand(-1, 16)
        noisy, target = mix(x, t)
        noisy_s, target_s = mix(s, t.repeat_interleave(4, 1))
        v, w = model(noisy, t, sound=noisy_s)
        return ((v - target) ** 2).mean() + ((w - target_s) ** 2).mean()

    name = "t06-causal" if args.causal else "t06-whole"

    def evaluate(average):
        make = sample_causal if args.causal else sample
        frames, sound = make(average, 48, device)
        np.savez(RUNS / name / "samples.npz", frames=frames, sound=sound)
        sync, count = gaps(frames, sound)
        return {"sync_ms": round(sync, 1), "impacts_seen": count}

    def passed(s):
        return s["sync_ms"] <= LIMIT and s["impacts_seen"] >= 15

    every = min(3, args.minutes)
    _, scores, minutes = train(model, loss, args, evaluate, every, passed, name=name)
    print(f"passed={passed(scores)} minutes={minutes:.1f}")


if __name__ == "__main__":
    main()
