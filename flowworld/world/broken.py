"""Clips that are wrong on purpose. Each one must fail its matching score."""

from dataclasses import replace

import numpy as np

from flowworld.world.clip import Clip
from flowworld.world.colors import COLORS
from flowworld.world.render import coverage
from flowworld.world.scores import only_color


def frozen(clip: Clip) -> Clip:
    """Nothing moves: the first frame is repeated."""
    return replace(clip, frames=np.repeat(clip.frames[:1], len(clip.frames), axis=0))


def melting(clip: Clip) -> Clip:
    """The object grows and fades, as if it melts."""
    growth = np.linspace(1, 2, len(clip.frames))
    return _draw(clip, clip.objects[0]["color"], growth, fade=1 / growth)


def wrong_color(clip: Clip) -> Clip:
    """The object has another color than expected."""
    names = list(COLORS)
    other = names[(names.index(clip.objects[0]["color"]) + 1) % len(names)]
    return _draw(clip, other, np.ones(len(clip.frames)))


def teleporting(clip: Clip) -> Clip:
    """The object jumps to the opposite side of the picture every four frames."""
    size = clip.frames.shape[1]
    centers = clip.positions[:, 0].copy()
    jumped = (np.arange(len(centers)) // 4) % 2 == 1
    centers[jumped] = (centers[jumped] + size / 2) % size
    reach = 1.35 * clip.objects[0]["radius"]
    return _draw(
        clip,
        clip.objects[0]["color"],
        np.ones(len(centers)),
        centers=centers.clip(reach, size - 1 - reach),
    )


def jumping_crowd(clip: Clip) -> Clip:
    """Every fourth picture is replaced by one from another moment, so all objects jump."""
    order = np.arange(len(clip.frames))
    order[1::4] = (order[1::4] + len(order) // 2) % len(order)
    return replace(clip, frames=clip.frames[order])


def faded_crowd(clip: Clip) -> Clip:
    """All objects slowly disappear."""
    fade = np.linspace(1, 0.1, len(clip.frames))[:, None, None, None]
    return replace(clip, frames=np.rint(clip.frames * fade).astype(np.uint8))


def recolored_crowd(clip: Clip) -> Clip:
    """The first object has a color that no other object uses."""
    used = [thing["color"] for thing in clip.objects]
    old, new = COLORS[used[0]], COLORS[next(name for name in COLORS if name not in used)]
    mine = only_color(clip.frames, used[0])
    bright = mine.max(-1, keepdims=True) / max(old)
    return replace(clip, frames=np.rint(clip.frames - mine + bright * new).astype(np.uint8))


def _draw(clip: Clip, color: str, growth: np.ndarray, fade=1.0, centers=None) -> Clip:
    """Draw the clip's object again with changes."""
    thing = clip.objects[0]
    centers = clip.positions[:, 0] if centers is None else centers
    light = coverage(thing["shape"], centers, thing["radius"] * growth, clip.frames.shape[1])
    light = light * np.broadcast_to(fade, len(growth))[:, None, None]
    picture = light[..., None] * np.array(COLORS[color])
    return replace(clip, frames=np.rint(picture).astype(np.uint8))
