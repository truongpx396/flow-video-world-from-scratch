"""Score clips against known answers. 1 is best, except for `speed_ratio`, where 1 is ideal.

Every scorer passes real clips and catches broken ones (tests/world/test_scores.py).
So far, clips have one object. Scores for more objects arrive with the `collisions` feature.
"""

from types import SimpleNamespace

import numpy as np

from flowworld.world.clip import FASTEST, SLOWEST, Clip
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES, SQUARE_HALF, TRIANGLE_TIP, coverage, extents

GOOD_FIT = 0.8  # overlap with a perfect drawing of the object
SOME_OBJECT = 0.7  # below this overlap, the frame shows no object at all
FAINT = 12  # darker light, out of 255, cannot be seen and is not part of the object
SAME_SIZE = 0.15  # allowed change of the area
SAME_SPEED = 0.35  # allowed change of the speed between frames, in pixels of a 32-pixel world
AREA = {"ball": np.pi, "square": 4 * SQUARE_HALF**2, "triangle": 0.75 * 3**0.5 * TRIANGLE_TIP**2}


def score(clip: np.ndarray | Clip, expected: Clip | None = None) -> dict[str, float]:
    """Score one clip. `expected` gives the true object and speed.

    Without `expected`, any object of the Practice World is accepted, if it stays the same in the
    whole clip. The speed is then compared with the average of all real clips.
    """
    frames = clip.frames if isinstance(clip, Clip) else np.asarray(clip)
    seen = look_at(frames)
    size = frames.shape[1]
    if expected is None:
        shape = SHAPES[seen["fit"].mean(1).argmax()]
        votes = np.bincount(seen["color"], minlength=len(COLORS))[: len(COLORS)]
        color = list(COLORS)[votes.argmax()]
        real_speed = (SLOWEST + FASTEST) / 2 * size / 32
    else:
        shape, color = expected.objects[0]["shape"], expected.objects[0]["color"]
        real_speed = np.linalg.norm(expected.velocities[0, 0])

    fit = seen["fit"][SHAPES.index(shape)]
    right_shape = (fit >= GOOD_FIT) & (fit >= seen["fit"].max(0) - 0.02)
    right_color = seen["color"] == list(COLORS).index(color)
    present = seen["fit"].max(0) >= SOME_OBJECT
    typical = np.median(seen["area"])
    steady = present & (np.abs(seen["area"] - typical) <= SAME_SIZE * typical)
    reach = extents(shape, np.sqrt(typical / AREA[shape]))
    straight, speed = follow(seen["centers"], reach, size)
    whole = present[:-2] & present[1:-1] & present[2:]
    return {
        "shape": float((right_shape & right_color).mean()),
        "steady": float(steady.mean()),
        "motion": float((straight & whole).mean()),
        "speed_ratio": float(speed / real_speed),
    }


def score_many(clips: np.ndarray, expected: list[Clip] | None = None) -> dict[str, float]:
    """Average scores of many clips with shape [N, T, H, W, 3]."""
    answers = expected or [None] * len(clips)
    rows = [score(clip, answer) for clip, answer in zip(clips, answers, strict=True)]
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def score_pictures(pictures: np.ndarray, labels) -> dict[str, float]:
    """Share of pictures [N, H, W, 3] that show what their label asks for."""
    seen, numbers = look_at(pictures), np.arange(len(pictures))
    shape, color = np.divmod(np.asarray(labels), len(COLORS))  # the order of LABELS
    fit = seen["fit"][shape, numbers]
    right_shape = (fit >= GOOD_FIT) & (fit >= seen["fit"].max(0) - 0.02)
    right_color = seen["color"] == color
    return {
        "right_color": float(right_color.mean()),
        "right_shape": float(right_shape.mean()),
        "right_object": float((right_shape & right_color).mean()),
    }


def score_asked(clips: np.ndarray, labels) -> dict[str, float]:
    """Average scores of clips [N, T, H, W, 3] that should show the objects of their labels.

    A label says nothing about the speed, so it is compared with the average of all real clips.
    """
    rows, colors = [], list(COLORS)
    speed = (SLOWEST + FASTEST) / 2 * clips.shape[2] / 32
    for clip, label in zip(clips, np.asarray(labels).tolist(), strict=True):
        thing = {"shape": SHAPES[label // len(colors)], "color": colors[label % len(colors)]}
        asked = SimpleNamespace(objects=[thing], velocities=np.array([[[speed, 0.0]]]))
        rows.append(score(clip, asked))
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def look_at(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Measure the object in each frame: center, area, color, and fit with every shape."""
    pixels = frames.astype(np.float64)
    light = pixels.max(-1)
    light = np.where(light < FAINT, 0, light)  # over 1,000 pixels, even a faint haze adds up
    total = np.maximum(light.sum((1, 2)), 1e-6)
    grid = np.arange(frames.shape[1])
    centers = np.stack([(light.sum(1) * grid).sum(1), (light.sum(2) * grid).sum(1)], -1)
    centers = centers / total[:, None]

    # The color comes from the brightest pixels. Edge pixels are darker, so they hardly count.
    weight = (light / np.maximum(light.max((1, 2), keepdims=True), 1e-6)) ** 8
    mean = (pixels * weight[..., None]).sum((1, 2)) / np.maximum(weight.sum((1, 2)), 1e-6)[:, None]
    palette = np.array(list(COLORS.values()), dtype=np.float64)
    gaps = np.linalg.norm(mean[:, None] - palette[None], axis=-1)
    color = np.where(gaps.min(1) < 60, gaps.argmin(1), len(COLORS))  # the last number: no match

    # Brightness from 0 to 1, where 1 is the full brightness of the nearest color.
    solid = np.minimum(light / palette[gaps.argmin(1)].max(1)[:, None, None], 1)
    area = solid.sum((1, 2))
    fit = np.zeros((len(SHAPES), len(frames)))
    for i, shape in enumerate(SHAPES):
        ideal = coverage(shape, centers, np.sqrt(area / AREA[shape]), frames.shape[1])
        fit[i] = np.minimum(solid, ideal).sum((1, 2))
        fit[i] /= np.maximum(np.maximum(solid, ideal).sum((1, 2)), 1e-6)
    return {"centers": centers, "area": area, "color": color, "fit": fit}


def follow(centers: np.ndarray, reach, size: int) -> tuple[np.ndarray, float]:
    """Check each group of three frames for steady motion, and measure the speed.

    Left-right and up-down are checked separately, because a wall turns only one of them around.
    """
    allowed = SAME_SPEED * size / 32
    steps = np.diff(centers, axis=0)
    typical = np.median(np.abs(steps), axis=0)
    usual = np.abs(np.abs(steps) - typical) <= allowed  # leaves out the steps with a bounce
    speeds = (np.abs(steps) * usual).sum(0) / usual.sum(0)
    straight = np.ones(len(centers) - 2, dtype=bool)
    left, right, up, down = reach
    for axis, (before, after) in enumerate(((left, right), (up, down))):
        x = centers[:, axis]
        steady = np.abs(steps[1:, axis] - steps[:-1, axis]) <= allowed
        gap = np.minimum(x - before + 0.5, size - 0.5 - after - x)
        near = np.minimum(np.minimum(gap[:-2], gap[1:-1]), gap[2:]) <= speeds[axis] + allowed
        slower = np.abs(steps[:, axis]) <= speeds[axis] + allowed  # a bounce never adds speed
        straight &= steady | (near & slower[1:] & slower[:-1])
    return straight, float(np.linalg.norm(speeds))
