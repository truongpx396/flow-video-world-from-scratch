"""Score clips against known answers. 1 is best, except for `speed_ratio`, where 1 is ideal.

Every scorer passes real clips and catches broken ones (tests/world/test_scores.py).
With several objects, each one is found by its color, because no two objects in a clip share one.
"""

import re
from types import SimpleNamespace

import numpy as np

from flowworld.world.clip import FAST_WORD, FASTEST, SLOWEST, Clip
from flowworld.world.collide import contact_shape, gap_to
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES, SQUARE_HALF, TRIANGLE_TIP, coverage, extents

GOOD_FIT = 0.8  # overlap with a perfect drawing of the object
SOME_OBJECT = 0.7  # below this overlap, the frame shows no object at all
FAINT = 12  # darker light, out of 255, cannot be seen and is not part of the object
SAME_SIZE = 0.15  # allowed change of the area
SAME_SPEED = 0.35  # allowed change of the speed between frames, in pixels of a 32-pixel world
HIGHEST = 4.5  # no collision makes an object faster than this, in pixels per frame
USUAL = 3.0  # a normal way between two frames when two objects run into each other
SMALLEST = 10  # fewer pixels, in a 32-pixel world, are only a speck
ALMOST = 0.15  # speeds this close to the border between slow and fast count as both
AREA = {"ball": np.pi, "square": 4 * SQUARE_HALF**2, "triangle": 0.75 * 3**0.5 * TRIANGLE_TIP**2}


def score(clip: np.ndarray | Clip, expected: Clip | None = None) -> dict[str, float]:
    """Score one clip. `expected` gives the true object and speed.

    Without `expected`, any object of the Practice World is accepted, if it stays the same in the
    whole clip. The speed is then compared with the average of all real clips.
    """
    frames = clip.frames if isinstance(clip, Clip) else np.asarray(clip)
    if expected is not None and len(expected.objects) > 1:
        return score_crowd(frames, expected)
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


def score_crowd(frames: np.ndarray, expected: Clip) -> dict[str, float]:
    """The same four scores for several objects, as an average over the objects."""
    size, looks, rows = frames.shape[1], [], []
    for thing in expected.objects:
        looks.append(look_at(only_color(frames, thing["color"])))
    radii = [
        np.sqrt(np.median(seen["area"]) / AREA[thing["shape"]])
        for seen, thing in zip(looks, expected.objects, strict=True)
    ]
    bodies = [
        {"shape": thing["shape"], "radius": radius}
        for thing, radius in zip(expected.objects, radii, strict=True)
    ]
    for k, seen in enumerate(looks):
        fit = seen["fit"][SHAPES.index(bodies[k]["shape"])]
        right_shape = (fit >= GOOD_FIT) & (fit >= seen["fit"].max(0) - 0.02)
        present = (seen["fit"].max(0) >= SOME_OBJECT) & big_enough(seen, size)
        typical = np.median(seen["area"])
        others = [(looks[i]["centers"], bodies[i]) for i in range(len(looks)) if i != k]
        free = follow_crowd(seen["centers"], bodies[k], others, size)
        whole = present[:-2] & present[1:-1] & present[2:]
        rows.append(
            (
                (right_shape & present).mean(),
                (present & (np.abs(seen["area"] - typical) <= SAME_SIZE * typical)).mean(),
                (free & whole).mean(),
            )
        )
    shape, steady, motion = np.mean(rows, axis=0)
    real = np.sqrt((expected.velocities[0].astype(np.float64) ** 2).sum(-1).mean())
    return {
        "shape": float(shape),
        "steady": float(steady),
        "motion": float(motion),
        "speed_ratio": float(common_speed([seen["centers"] for seen in looks], size) / real),
    }


def big_enough(seen: dict, size: int) -> np.ndarray:
    """In which frames is this more than a speck?"""
    return seen["area"] >= SMALLEST * (size / 32) ** 2


def common_speed(paths: list[np.ndarray], size: int) -> float:
    """One speed for all objects together. Collisions pass speed on, but never change this one.

    A step with a bounce looks too short. So each path counts its middle steps only.
    """
    energy, allowed = [], SAME_SPEED * size / 32
    for centers in paths:
        steps = np.diff(centers, axis=0)
        same = np.linalg.norm(steps[1:] - steps[:-1], axis=-1) <= allowed
        smooth = np.zeros(len(steps), dtype=bool)
        smooth[1:] |= same
        smooth[:-1] |= same
        energy.append((steps[smooth if smooth.any() else slice(None)] ** 2).sum(-1).mean())
    return float(np.sqrt(np.mean(energy)))


def follow_crowd(centers: np.ndarray, body: dict, others: list, size: int) -> np.ndarray:
    """Steady motion in each group of three frames. A change is allowed only at a contact.

    A contact can explain a change only if the way to it, seen from the middle frame, is not
    longer than one step. And no contact makes an object faster than HIGHEST. An object that is
    squeezed between two others turns around within a step, so its steps look too short. That is
    why every way of up to USUAL is short enough.
    """
    scale = size / 32
    allowed, highest, usual = SAME_SPEED * scale, HIGHEST * scale, USUAL * scale
    steps = np.diff(centers, axis=0)
    steady = np.abs(steps[1:] - steps[:-1]) <= allowed
    slow_enough = (np.linalg.norm(steps[1:], axis=-1) <= highest) & (
        np.linalg.norm(steps[:-1], axis=-1) <= highest
    )
    left, right, up, down = extents(body["shape"], body["radius"])
    for axis, (before, after) in enumerate(((left, right), (up, down))):
        x = centers[1:-1, axis]
        gap = np.minimum(x - before + 0.5, size - 0.5 - after - x)
        steady[:, axis] |= slow_enough & (
            gap <= np.maximum(longest_step(steps[:, axis]), usual) + allowed
        )
    straight = steady.all(1)
    for other_centers, other in others:
        outline = contact_shape(body, other)
        offsets = other_centers - centers
        gaps = np.array([gap_to(outline, offset) for offset in offsets[1:-1]])
        closing = longest_step(np.linalg.norm(np.diff(offsets, axis=0), axis=-1))
        straight |= slow_enough & (gaps <= np.clip(closing, usual, highest) + allowed)
    return straight


def longest_step(steps: np.ndarray) -> np.ndarray:
    """For each middle frame: the longest of the two steps before and the two steps after it."""
    around = np.pad(np.abs(steps), 1)
    return np.max([around[:-3], around[1:-2], around[2:-1], around[3:]], axis=0)


def only_color(frames: np.ndarray, color: str) -> np.ndarray:
    """Keep the pixels that look most like one color, and make all others black.

    Where a red and a blue object touch, one or two pixels look white. Such lonely pixels are left
    out: at least three of the eight pixels around must have the same color.
    """
    pixels = frames.astype(np.float64)
    palette = np.array(list(COLORS.values()), dtype=np.float64)
    palette /= np.linalg.norm(palette, axis=1, keepdims=True)
    likeness = pixels @ palette.T / np.maximum(np.linalg.norm(pixels, axis=-1), 1e-6)[..., None]
    mine = likeness.argmax(-1) == list(COLORS).index(color)
    mine &= pixels.max(-1) >= FAINT
    around = np.pad(mine, ((0, 0), (1, 1), (1, 1))).astype(np.uint8)
    rows = around[:, :-2] + around[:, 1:-1] + around[:, 2:]
    friends = rows[:, :, :-2] + rows[:, :, 1:-1] + rows[:, :, 2:] - mine
    return np.where((mine & (friends >= 3))[..., None], frames, 0).astype(np.uint8)


def read_caption(caption: str) -> tuple[list[tuple[str, str]], str | None]:
    """The objects as (color, shape), and the word slow or fast if there is one."""
    found = re.findall(rf"({'|'.join(COLORS)}) ({'|'.join(SHAPES)})", caption)
    speed = re.search(r"\b(slow|fast)\b", caption)
    return found, speed[1] if speed else None


def score_prompt(frames: np.ndarray, caption: str) -> dict[str, float]:
    """Does the clip show what the caption asks for? `prompt` is the average of the parts.

    `count`: the right number of objects. `color`: the right colors and no others. `shape`: each
    color has the right shape. `speed`: slow or fast. A caption without objects has no answer.
    """
    asked, word = read_caption(caption)
    if not asked:
        raise ValueError(f"the caption names no object: {caption!r}")
    size, there, paths = frames.shape[1], {}, []
    fits = {}
    for color in COLORS:
        seen = look_at(only_color(frames, color))
        there[color] = (seen["fit"].max(0) >= SOME_OBJECT) & big_enough(seen, size)
        fits[color] = seen["fit"]
        if there[color].mean() > 0.5:
            paths.append(seen["centers"])
    seen_colors = np.stack(list(there.values()))  # [colors, T]
    wanted = np.isin(list(COLORS), [color for color, _ in asked])[:, None]
    either = np.maximum((seen_colors | wanted).sum(0), 1)
    right_shape = []
    for color, shape in asked:
        fit = fits[color][SHAPES.index(shape)]
        good = (fit >= GOOD_FIT) & (fit >= fits[color].max(0) - 0.02) & there[color]
        right_shape.append(good.mean())
    parts = {
        "count": float((seen_colors.sum(0) == len(asked)).mean()),
        "color": float(((seen_colors & wanted).sum(0) / either).mean()),
        "shape": float(np.mean(right_shape)),
    }
    if word:
        speed = common_speed(paths, size) * 32 / size if paths else 0.0
        parts["speed"] = float(
            speed >= FAST_WORD - ALMOST if word == "fast" else 0 < speed <= FAST_WORD + ALMOST
        )
    return {"prompt": float(np.mean(list(parts.values()))), **parts}


def score_prompts(clips: np.ndarray, captions: list[str]) -> dict[str, float]:
    """Average prompt scores of many clips. Parts that a caption does not mention are left out."""
    rows = [score_prompt(clip, caption) for clip, caption in zip(clips, captions, strict=True)]
    names = dict.fromkeys(name for row in rows for name in row)
    return {name: float(np.mean([row[name] for row in rows if name in row])) for name in names}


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
