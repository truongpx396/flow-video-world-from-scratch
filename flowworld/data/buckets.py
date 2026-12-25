# Generated from chapters/ch09_data/main.py. Edit that file instead.
"""Library code explained in chapter 09."""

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
