# Generated from chapters/ch09_data/main.py. Edit that file instead.
"""Library code explained in chapter 09."""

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
