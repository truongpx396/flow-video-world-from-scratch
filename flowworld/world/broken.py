"""Clips that are wrong on purpose. Each one must fail its matching score."""

from dataclasses import replace

import numpy as np

from flowworld.world.clip import MOVES, YOUR_SPEED, Clip, draw
from flowworld.world.collide import play
from flowworld.world.colors import COLORS, WALL
from flowworld.world.render import SHAPES, coverage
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


def other_actions(clip: Clip) -> Clip:
    """Your object listens to somebody else: the same start, but reversed actions."""
    return _play_again(clip, clip.actions[::-1].copy())


def late_actions(clip: Clip) -> Clip:
    """Each action takes effect one frame too late."""
    return _play_again(clip, np.concatenate([[0], clip.actions[:-1]]))


def forgotten(clip: Clip) -> Clip:
    """An object that went behind the wall never comes back."""
    return replace(clip, frames=_draw_again(clip, change=None))


def swapped(clip: Clip) -> Clip:
    """What comes back from behind the wall has another shape."""

    def other_shape(thing, centers):
        return {**thing, "shape": SHAPES[SHAPES.index(thing["shape"]) - 1]}, centers

    return replace(clip, frames=_draw_again(clip, other_shape))


def misplaced(clip: Clip) -> Clip:
    """What comes back from behind the wall is at a wrong height."""
    size = clip.frames.shape[1]

    def other_height(thing, centers):
        flipped = np.where(
            centers[:, 1] > size / 2, centers[:, 1] - size / 3, centers[:, 1] + size / 3
        )
        return thing, np.stack([centers[:, 0], flipped], 1)

    return replace(clip, frames=_draw_again(clip, other_height))


def _draw_again(clip: Clip, change) -> np.ndarray:
    """Change each object after it was hidden for the first time. Without `change`, drop it."""
    size, frames = clip.frames.shape[1], clip.frames.copy()
    picture = np.zeros((*frames.shape[:3], 3))
    for k, thing in enumerate(clip.objects):
        gone = np.flatnonzero(clip.visible[:, k] <= 0.01)
        first = gone[0] if len(gone) else len(frames)
        centers = clip.positions[:, k].astype(float)
        light = coverage(thing["shape"], centers, thing["radius"], size)
        light[first:] = 0
        if change and first < len(frames):
            new, places = change(thing, centers[first:])
            light[first:] = coverage(new["shape"], places, new["radius"], size)
        picture = picture * (1 - light[..., None]) + light[..., None] * COLORS[thing["color"]]
    picture = np.rint(picture).astype(np.uint8)
    picture[:, :, slice(*clip.wall)] = WALL
    return picture


def _play_again(clip: Clip, actions: np.ndarray) -> Clip:
    """The same clip, but your object follows other actions."""
    scale, start = clip.frames.shape[1] / 32, clip.positions[0]
    moves = YOUR_SPEED * scale * MOVES[actions]
    crowd = len(clip.objects) > 2
    positions, _, _ = play(clip.objects, start, clip.velocities[0, :-1], clip.frames.shape[1],
                           len(clip.frames), moves, meet=crowd)  # fmt: skip
    return replace(clip, frames=draw(clip.objects, positions, clip.frames.shape[1], clip.wall)[0])
