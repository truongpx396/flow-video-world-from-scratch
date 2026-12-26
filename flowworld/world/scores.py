"""Score clips against known answers. 1 is best, except for `speed_ratio`, where 1 is ideal.

Every scorer passes real clips and catches broken ones (tests/world/test_scores.py).
With several objects, each one is found by its color, because no two objects in a clip share one.
"""

import re
from types import SimpleNamespace

import numpy as np

from flowworld.world.clip import FAST_WORD, FASTEST, MOVES, SLOWEST, YOUR_SPEED, Clip
from flowworld.world.collide import contact_shape, gap_to, play
from flowworld.world.colors import COLORS, WALL
from flowworld.world.render import SHAPES, SQUARE_HALF, TRIANGLE_TIP, coverage, extents
from flowworld.world.sound import sound_starts

GOOD_FIT = 0.8  # overlap with a perfect drawing of the object
SOME_OBJECT = 0.7  # below this overlap, the frame shows no object at all
FAINT = 12  # darker light, out of 255, cannot be seen and is not part of the object
SAME_SIZE = 0.15  # allowed change of the area
SAME_SPEED = 0.35  # allowed change of the speed between frames, in pixels of a 32-pixel world
HIGHEST = 4.5  # no collision makes an object faster than this, in pixels per frame
USUAL = 3.5  # a normal way between two frames when two objects run into each other
SMALLEST = 10  # fewer pixels, in a 32-pixel world, are only a speck
ALMOST = 0.15  # speeds this close to the border between slow and fast count as both
PATIENCE = 20  # so many frames, an object may stay behind the wall without a question
SAME_STEP = 0.8  # allowed difference between your step and the one that the action asks for
TOGETHER = 50  # milliseconds. Impacts this close to each other may share one sound
SAME_PLACE = 3.0  # an object that comes back may be this far from its true place
AREA = {"ball": np.pi, "square": 4 * SQUARE_HALF**2, "triangle": 0.75 * 3**0.5 * TRIANGLE_TIP**2}


def score(clip: np.ndarray | Clip, expected: Clip | None = None) -> dict[str, float]:
    """Score one clip. `expected` gives the true object and speed.

    Without `expected`, any object of the Practice World is accepted, if it stays the same in the
    whole clip. The speed is then compared with the average of all real clips.
    """
    frames = clip.frames if isinstance(clip, Clip) else np.asarray(clip)
    if expected is not None:
        plain = len(expected.objects) == 1 and not expected.objects[0].get("yours")
        if not plain or any(expected.wall):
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


def score_crowd(frames: np.ndarray, expected: Clip, start: int = 0) -> dict[str, float]:
    """The scores for several objects, walls, and actions. Each is an average over the objects.

    The frames before `start` were given to the model, so they do not count.
    """
    looks, size, made = watch(frames, expected), frames.shape[1], slice(start, None)
    result = {name: average(rows, made) for name, rows in judge(looks, expected, size).items()}
    result["speed_ratio"] = free_speed(looks, expected, size, made)
    result["memory"] = returns(looks, expected, size, start)
    order = ("shape", "steady", "motion", "speed_ratio", "action", "memory")
    return {name: result[name] for name in order if not np.isnan(result.get(name, np.nan))}


def steps_judged(clips, expected: list[Clip], start: int = 0) -> int:
    """How many steps of your object stand behind the score `action`?

    Near a contact or a wall, nobody can say what the right step is. So in a full world, most steps
    do not count. A broken video can hide nearly all of them, and then `action` means nothing.
    """
    count = 0
    for frames, truth in zip(clips, expected, strict=True):
        rows = judge(watch(frames, truth), truth, frames.shape[1])
        count += sum(int(fair[start:].sum()) for _, fair in rows.get("action", []))
    return count


def average(rows: list, where=slice(None)) -> float:
    """The average over the frames that we can judge: first per object, then over the objects."""
    parts = [good[where][fair[where]].mean() for good, fair in rows if fair[where].any()]
    return float(np.mean(parts)) if parts else np.nan


def watch(frames: np.ndarray, expected: Clip) -> list[dict]:
    """Look at each object on its own, and note in which frames we can judge it (`fair`).

    We cannot judge an object that touches the wall or has gone behind it. Without collisions,
    your object can also stand in front of another one.
    """
    things = expected.objects
    cover = np.zeros(frames.shape[:3], dtype=bool)
    cover[:, :, slice(*expected.wall)] = True
    frames = np.where(cover[..., None], 0, frames).astype(np.uint8)
    in_front = sum(not thing.get("yours") for thing in things) == 1
    looks = []
    for k in reversed(range(len(things))):  # yours is the last one, in front of all others
        seen = look_around(frames, things[k]["color"], cover, expected.visible[:, k] >= 0.99)
        there, fair = seen["there"], seen["fair"]
        shape, some = things[k]["shape"], there & fair
        typical = np.median(seen["area"][some if some.any() else slice(None)])
        fit, best = seen["fit"][SHAPES.index(shape)], seen["fit"].max(0)
        present = (best >= SOME_OBJECT) & there
        looks.insert(0, {
            "centers": seen["centers"],
            "light": seen["light"],
            "body": {"shape": shape, "radius": np.sqrt(typical / AREA[shape])},
            "fair": fair,
            "present": present,
            "right": (fit >= GOOD_FIT) & (fit >= best - 0.02) & present,
            "steady": present & (np.abs(seen["area"] - typical) <= SAME_SIZE * typical),
        })  # fmt: skip
        if in_front and things[k].get("yours"):
            cover = cover | seen["light"]
    return looks


def look_around(frames, color: str, cover: np.ndarray, truly_open: np.ndarray) -> dict:
    """Look at one color. `cover` marks the pixels [T, H, W] that can hide it."""
    mine, size = only_color(frames, color), frames.shape[1]
    seen, light = look_at(mine), mine.any(-1)
    there, fair = big_enough(seen, size), np.ones(len(frames), dtype=bool)
    if cover.any():
        near = (light & grow(cover, int(np.ceil(HIGHEST * size / 32)))).any((1, 2))
        fair = ~excused(there, near, truly_open) & ~(light & grow(cover, 1)).any((1, 2))
    return {**seen, "light": light, "there": there, "fair": fair}


def excused(there: np.ndarray, near: np.ndarray, truly_open: np.ndarray) -> np.ndarray:
    """In which frames is an object missing for a good reason?

    It was last seen next to something that can hide it. After PATIENCE frames, this counts only
    if the true object is hidden, too.
    """
    result, hiding, gone = np.zeros(len(there), dtype=bool), not truly_open[0], 0
    for t in range(len(there)):
        if there[t]:
            hiding, gone = near[t], 0
        else:
            gone += 1
            result[t] = hiding and (gone <= PATIENCE or not truly_open[t])
    return result


def grow(mask: np.ndarray, steps: int) -> np.ndarray:
    """Make the marked area [T, H, W] larger by some pixels in each direction."""
    for axis in (1, 2):
        wider = mask.copy()
        for step in range(1, steps + 1):
            for one, other in (
                (slice(step, None), slice(-step)),
                (slice(-step), slice(step, None)),
            ):
                to, start = [slice(None)] * 3, [slice(None)] * 3
                to[axis], start[axis] = one, other
                wider[tuple(to)] |= mask[tuple(start)]
        mask = wider
    return mask


def judge(looks: list[dict], expected: Clip, size: int) -> dict[str, list]:
    """For each score, one pair per object: which frames are good, and which are fair to judge."""
    rows = {"shape": [], "steady": [], "motion": []}
    for k, seen in enumerate(looks):
        rows["shape"].append((seen["right"], seen["fair"]))
        rows["steady"].append((seen["steady"], seen["fair"]))
        others = [look for i, look in enumerate(looks) if i != k]
        fair, doubt = seen["fair"], near_a_hidden_one(seen, others, expected, size)
        if expected.objects[k].get("yours"):
            rows["action"] = [follow_actions(seen, others, fair & ~doubt, expected, size)]
            continue
        there, around = (
            seen["present"],
            [
                (look["centers"], look["body"], bool(thing.get("yours")))
                for i, (look, thing) in enumerate(zip(looks, expected.objects, strict=True))
                if i != k
            ],
        )
        good = follow_crowd(seen["centers"], seen["body"], around, size)
        good &= there[:-2] & there[1:-1] & there[2:]
        doubt = doubt[:-2] | doubt[1:-1] | doubt[2:]  # a hidden contact could explain a turn,
        ways = np.linalg.norm(np.diff(seen["centers"], axis=0), axis=-1)
        doubt &= np.maximum(ways[1:], ways[:-1]) <= HIGHEST * size / 32  # but never a jump
        rows["motion"].append((good, fair[:-2] & fair[1:-1] & fair[2:] & (good | ~doubt)))
    return rows


def near_a_hidden_one(seen: dict, others: list[dict], expected: Clip, size: int) -> np.ndarray:
    """Objects can meet at the edge of the wall, where we see only a part of the other one."""
    result = np.zeros(len(seen["fair"]), dtype=bool)
    if expected.wall == (0, 0) or not collide(expected):
        return result
    before, after, _, _ = extents(seen["body"]["shape"], seen["body"]["radius"])
    x, (left, right) = seen["centers"][:, 0], expected.wall
    for other in others:
        lit = other["light"].any(1)  # [T, W]: the columns in which we see a part of it
        columns = np.arange(size)
        out_left = np.where(lit[:, :left], left - columns[:left], 0).max(1)
        out_right = np.where(lit[:, right:], columns[right:] - right + 1, 0).max(1)
        gap = np.where(x < left, left - 0.5 - (x + after) - out_left,
                       x - before - (right - 0.5) - out_right)  # fmt: skip
        result |= ~other["fair"] & (gap <= (HIGHEST + YOUR_SPEED) * size / 32)
    return result


def collide(expected: Clip) -> bool:
    """Do the objects of this world meet? A single free object meets nobody."""
    return sum(not thing.get("yours") for thing in expected.objects) > 1


def follow_actions(seen, others, fair, expected, size) -> tuple[np.ndarray, np.ndarray]:
    """Does your object make the step that each action asks for?"""
    scale, centers = size / 32, seen["centers"]
    left, right, up, down = extents(expected.objects[-1]["shape"], expected.objects[-1]["radius"])
    low, high = np.array([left, up]) - 0.5, size - 0.5 - np.array([right, down])
    step = YOUR_SPEED * scale * MOVES[expected.actions[:-1]]
    wanted = np.clip(centers[:-1] + step, low, high)
    good = np.linalg.norm(centers[1:] - wanted, axis=-1) <= SAME_STEP * scale
    good &= seen["present"][1:] & seen["present"][:-1]
    fair = fair[1:] & fair[:-1]
    for other in others if collide(expected) else ():
        outline = contact_shape(seen["body"], other["body"])
        gaps = np.array([gap_to(outline, way) for way in other["centers"] - centers])
        way = np.pad(np.linalg.norm(np.diff(other["centers"], axis=0), axis=-1), 1)
        closing = np.max([way[:-2], way[1:-1], way[2:]], axis=0) + YOUR_SPEED * scale
        contact = np.minimum(gaps[1:], gaps[:-1]) <= closing + SAME_SPEED * scale
        fair &= ~(contact & other["fair"][1:] & other["fair"][:-1])
    return good, fair


def free_speed(looks: list[dict], expected: Clip, size: int, where=slice(None)) -> float:
    """The speed of the objects that move on their own, divided by the true one."""
    free = [k for k, thing in enumerate(expected.objects) if not thing.get("yours")]
    if not free:
        return np.nan
    real = np.sqrt((expected.velocities[0, free].astype(np.float64) ** 2).sum(-1).mean())
    paths, fair = ([looks[k][name][where] for k in free] for name in ("centers", "fair"))
    return common_speed(paths, size, fair) / real


def returns(looks: list[dict], expected: Clip, size: int, start: int = 0) -> float:
    """How many hidden objects come back with the right look, and at the right place?"""
    results = []
    for k, seen in enumerate(looks):
        away = np.linalg.norm(seen["centers"] - expected.positions[:, k], axis=-1)
        good = seen["right"] & (away <= SAME_PLACE * size / 32)
        hidden = False
        for t, share in enumerate(expected.visible[:, k]):
            if hidden and share >= 0.99 and t >= start:  # it may come back a moment too late
                results.append(good[t : t + 3][expected.visible[t : t + 3, k] >= 0.99].any())
            hidden = share <= 0.01 or (hidden and share < 0.99)
    return float(np.mean(results)) if results else np.nan


def score_over_time(clips, expected: list[Clip], window: int = 16) -> dict[str, list[float]]:
    """How good are long clips in each part of `window` frames? Averages over all clips."""
    curves = {}
    for frames, truth in zip(clips, expected, strict=True):
        looks, size = watch(frames, truth), frames.shape[1]
        rows = judge(looks, truth, size)
        for start in range(0, len(frames) - window + 1, window):
            part = slice(start, start + window)
            now = {name: average(pairs, part) for name, pairs in rows.items()}
            now["speed_ratio"] = free_speed(looks, truth, size, part)
            for name, value in now.items():
                curves.setdefault(name, {}).setdefault(start // window, []).append(value)
    return {
        name: [float(np.nanmean(v)) if not np.isnan(v).all() else np.nan for v in parts.values()]
        for name, parts in curves.items()
    }


def drift(curves: dict[str, list[float]], window: int = 16, fps: int = 10) -> dict[str, float]:
    """The change of each score per 10 seconds of video. Below 0, the video gets worse.

    `drift` is the average of shape, steady, and motion.
    """
    result = {}
    for name, curve in curves.items():
        time, curve = np.arange(len(curve)) * window / fps, np.asarray(curve)
        known = ~np.isnan(curve)
        if known.sum() > 1:
            result[name] = float(10 * np.polyfit(time[known], curve[known], 1)[0])
    main = [result[name] for name in ("shape", "steady", "motion") if name in result]
    return {**result, "drift": float(np.mean(main))} if main else result


def big_enough(seen: dict, size: int) -> np.ndarray:
    """In which frames is this more than a speck?"""
    return seen["area"] >= SMALLEST * (size / 32) ** 2


def common_speed(paths: list[np.ndarray], size: int, fair=None) -> float:
    """One speed for all objects together. Collisions pass speed on, but never change this one.

    A step with a bounce looks too short. So each path counts its middle steps only. `fair` can
    name the frames of each path that we can judge. Only the moments in which we see all objects
    count, because a hidden one may have taken over the speed of another one.
    """
    energy, allowed = [], SAME_SPEED * size / 32
    for centers in paths:
        known = np.ones(len(centers), bool) if fair is None else np.all(fair, axis=0)
        steps, known = np.diff(centers, axis=0), known[1:] & known[:-1]
        same = np.linalg.norm(steps[1:] - steps[:-1], axis=-1) <= allowed
        same &= known[1:] & known[:-1]
        smooth = np.zeros(len(steps), dtype=bool)
        smooth[1:] |= same
        smooth[:-1] |= same
        if not smooth.any():
            if not known.all():
                return np.nan  # we saw too little of this object
            smooth = known
        energy.append((steps[smooth] ** 2).sum(-1).mean())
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
    for other_centers, other, yours in others:
        outline = contact_shape(body, other)
        offsets = other_centers - centers
        gaps = np.array([gap_to(outline, offset) for offset in offsets[1:-1]])
        closing = longest_step(np.linalg.norm(np.diff(offsets, axis=0), axis=-1))
        extra = YOUR_SPEED * scale * yours  # yours turns around at once, so its steps look short
        straight |= slow_enough & (gaps <= np.clip(closing, usual, highest) + extra + allowed)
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
    size, there, looks, paths = frames.shape[1], {}, {}, []
    cover, yours = find_wall(frames), re.findall(r"your (\w+)", caption)
    frames = np.where(cover[..., None], 0, frames).astype(np.uint8)
    for color in sorted(COLORS, key=lambda name: name not in yours):  # yours stands in front
        seen = looks[color] = look_around(frames, color, cover, np.zeros(len(frames), bool))
        there[color] = (seen["fit"].max(0) >= SOME_OBJECT) & seen["there"]
        if color in [name for name, _ in asked]:
            there[color] |= ~seen["fair"]  # we cannot see all of it, for a good reason
        if there[color].mean() > 0.5 and color not in yours:
            paths.append((seen["centers"], seen["fair"]))
        if color in yours and len(asked) == 2:  # only then, it passes in front of the other one
            cover = cover | seen["light"]
    seen_colors = np.stack([there[color] for color in COLORS])  # [colors, T]
    wanted = np.isin(list(COLORS), [color for color, _ in asked])[:, None]
    either = np.maximum((seen_colors | wanted).sum(0), 1)
    right_shape = []
    for color, shape in asked:
        fits, fair = looks[color]["fit"], looks[color]["fair"]
        fit = fits[SHAPES.index(shape)]
        good = (fit >= GOOD_FIT) & (fit >= fits.max(0) - 0.02) & there[color]
        right_shape.append(good[fair].mean() if fair.any() else 1.0)
    parts = {
        "count": float((seen_colors.sum(0) == len(asked)).mean()),
        "color": float(((seen_colors & wanted).sum(0) / either).mean()),
        "shape": float(np.mean(right_shape)),
    }
    if word:
        speed = 0.0
        if paths:
            centers, fair = zip(*paths, strict=True)
            speed = common_speed(centers, size, fair) * 32 / size
        if not np.isnan(speed):  # hidden objects have no speed that we could see
            fast, slow = speed >= FAST_WORD - ALMOST, 0 < speed <= FAST_WORD + ALMOST
            parts["speed"] = float(fast if word == "fast" else slow)
    return {"prompt": float(np.mean(list(parts.values()))), **parts}


def find_wall(frames: np.ndarray) -> np.ndarray:
    """Mark the pixels [T, H, W] of columns that have the color of the wall nearly everywhere."""
    likely = np.linalg.norm(frames.astype(np.float64) - np.array(WALL), axis=-1) < 60
    columns = likely.mean((0, 1)) > 0.8
    return np.broadcast_to(columns, frames.shape[:3])


def score_prompts(clips: np.ndarray, captions: list[str]) -> dict[str, float]:
    """Average prompt scores of many clips. Parts that a caption does not mention are left out."""
    rows = [score_prompt(clip, caption) for clip, caption in zip(clips, captions, strict=True)]
    names = dict.fromkeys(name for row in rows for name in row)
    return {name: float(np.mean([row[name] for row in rows if name in row])) for name in names}


def score_many(clips: np.ndarray, expected: list[Clip] | None = None) -> dict[str, float]:
    """Average scores of many clips with shape [N, T, H, W, 3]."""
    answers = expected or [None] * len(clips)
    rows = [score(clip, answer) for clip, answer in zip(clips, answers, strict=True)]
    names = dict.fromkeys(name for row in rows for name in row)
    return {name: float(np.mean([row[name] for row in rows if name in row])) for name in names}


def variety(videos: np.ndarray, expected: list[Clip]) -> dict[str, float]:
    """How different are many videos from the same first picture? Scores one free object.

    `videos` has the shape [S, N, T, H, W, 3]: N videos after the first picture of each of the S
    clips in `expected`. One picture does not show where the object flies. So real worlds go on in
    all directions, and `variety` and `travel` compare the videos with them. 1 is ideal.
    """
    made, real, size, frames = [], [], videos.shape[3], videos.shape[2]
    for some, clip in zip(videos, expected, strict=True):
        free = [thing for thing in clip.objects if not thing.get("yours")]
        if len(free) != 1 or any(clip.wall):
            raise ValueError("variety needs a world with one free object, and without a wall")
        ways = [way_of(video, free[0]["color"]) for video in some]
        made.append(ways)
        real.append(real_ways(free, clip.positions[0, :1], size, frames))
    made, real = np.array(made), np.array(real)  # [S, N, 2]: from the first to the last frame

    def spread(ways):
        return np.sqrt(((ways - ways.mean(1, keepdims=True)) ** 2).sum(-1).mean())

    def length(ways):
        return np.linalg.norm(ways, axis=-1).mean()

    return {
        "variety": float(spread(made) / spread(real)),
        "travel": float(length(made) / length(real)),
    }


def way_of(video: np.ndarray, color: str) -> np.ndarray:
    """From where to where does this color move? What fades away or melts goes nowhere."""
    seen = look_at(only_color(video[[0, -1]], color))
    there = big_enough(seen, video.shape[1]).all() and seen["fit"][:, 1].max() >= SOME_OBJECT
    there = there and seen["area"][1] > 0.5 * seen["area"][0]
    return seen["centers"][1] - seen["centers"][0] if there else np.zeros(2)


def real_ways(thing: list[dict], start, size: int, frames: int) -> np.ndarray:
    """The ways of the real object, for 24 directions and 5 speeds."""
    ways = []
    for speed in np.linspace(SLOWEST, FASTEST, 5) * size / 32:
        for angle in np.arange(24) / 24 * 2 * np.pi:
            velocity = speed * np.array([[np.cos(angle), np.sin(angle)]])
            places, _, _ = play(thing, start.astype(float), velocity, size, frames)
            ways.append(places[-1, 0] - places[0, 0])
    return np.array(ways)


def score_sound(clips, sounds, expected: list[Clip], fps: int = 10, rate: int = 16_000) -> dict:
    """How far apart are the impacts that we see, and the sounds that we hear?

    Each impact gets one sound of its own, the closest pairs first. `sync_ms` is the average
    distance, over the impacts and over the sounds. An impact without a sound counts as 500 ms, and
    so does a sound without an impact. Otherwise, a sound that never stops would win.
    """
    to_sound, to_impact = [], []
    for video, sound, clip in zip(clips, sounds, expected, strict=True):
        exact, vague = seen_impacts(video, clip)  # in frames
        starts, last = sound_starts(np.asarray(sound), rate) * fps, len(video) - 1
        impacts, tones = pair_up(np.array(exact), starts, together=TOGETHER * fps / 1000)
        to_sound += impacts.tolist()
        # Near the ends, we cannot fit a path. So we do not ask for the impact of these sounds.
        for start, gap in zip(starts, tones, strict=True):
            hidden = any(first <= start <= end for first, end in vague)
            if 1.5 < start < last - 1.5 and not hidden:
                to_impact.append(gap)
    # Without any impact, or without any sound, there is nothing that could be in time.
    gaps = np.array(to_sound + to_impact) * 1000 / fps if to_sound and to_impact else [500.0]
    return {"sync_ms": float(np.minimum(gaps, 500).mean()), "impacts_seen": len(to_sound)}


def pair_up(impacts: np.ndarray, starts: np.ndarray, together: float):
    """The distance of each impact to its own sound, and the other way round.

    Two impacts at almost the same moment may share a sound, because we hear only one.
    """
    gaps = abs(impacts[:, None] - starts[None])
    if not gaps.size:
        return np.full(len(impacts), np.inf), np.full(len(starts), np.inf)
    there, back = gaps.min(1), gaps.min(0)
    there[there > together], back[back > together] = np.inf, np.inf
    left = gaps.copy()
    while np.isfinite(left.min()):
        one, other = np.unravel_index(left.argmin(), left.shape)
        there[one] = back[other] = left[one, other]
        left[one], left[:, other] = np.inf, np.inf
    return there, back


def seen_impacts(frames: np.ndarray, expected: Clip) -> tuple[list[float], list[tuple]]:
    """When do objects hit something? Found from their paths, in frames, and finer than one frame.

    Also returns the times (from, to) in which there may be an impact that we cannot place exactly,
    for example behind the wall, or two impacts right after each other.
    """
    exact, vague, scale = [], [], frames.shape[1] / 32
    for look, thing in zip(watch(frames, expected), expected.objects, strict=True):
        seen = look["present"] & look["fair"]
        find = your_impacts if thing.get("yours") else turns
        found, unsure = find(look, seen, expected.actions, scale, frames.shape[1])
        exact, vague = exact + found, vague + unsure
        # A path needs four pictures in a row, so one bad picture spoils the steps around it.
        vague += [(t - 2, t + 2) for t in np.flatnonzero(~look["fair"])]
    hits = []
    for hit in sorted(exact):  # two objects that meet turn at the same moment
        if not hits or hit - hits[-1] > 0.3:
            hits.append(hit)
    return hits, vague


def turns(look: dict, seen: np.ndarray, actions, scale: float, size: int) -> tuple[list, list]:
    """Where does a free object change its way? The lines before and after it cross there."""
    found, vague, place = {}, [], look["centers"] / scale
    for t in range(1, len(place) - 2):
        if not seen[t - 1 : t + 3].all():
            continue
        before, after = place[t] - place[t - 1], place[t + 2] - place[t + 1]
        turn = before - after
        if np.linalg.norm(turn) < 0.35:
            continue
        # At the time t + x, both lines are at the same place: place[t] + x * before, and
        # place[t + 1] + (x - 1) * after.
        apart = place[t + 1] - after - place[t]
        x = float(apart @ turn / (turn @ turn))
        miss = np.linalg.norm(x * turn - apart)
        if np.linalg.norm(turn) >= 1 and -0.1 <= x <= 1.1 and miss < 0.4:
            found[t] = x
        else:
            vague.append(t)
    # The steps before and after an impact also see a turn, but at their edge.
    exact, several = {}, []
    for t, x in sorted(found.items(), key=lambda one: abs(one[1] - 0.5)):
        if t - 1 in exact or t + 1 in exact:
            continue
        # At the edge, the next step must see the same turn. If not, there were several impacts.
        if 0.1 < x < 0.9 or t + (1 if x > 0.5 else -1) in found:
            exact[t] = t + x
        else:
            several.append((t + x - 0.5, t + x + 0.5))
    # An impact explains why the steps right before and after it look strange.
    unsure = [(t, t + 1) for t in vague if t - 1 not in exact and t + 1 not in exact]
    return list(exact.values()), several + unsure


def your_impacts(look, seen, actions, scale: float, size: int) -> tuple[list, list]:
    """When does your ball hit the edge? Then its step is shorter than the action asks for."""
    exact, vague, place = [], [], look["centers"]
    before, after, up, down = extents(look["body"]["shape"], look["body"]["radius"])
    low, high = np.array([before, up]) - 0.5, size - 0.5 - np.array([after, down])
    for t in range(1, len(place) - 1):
        axis = int(actions[t] in (1, 2))
        way = MOVES[actions[t]][axis]
        if not way or not seen[t : t + 2].all():
            continue
        share = float((place[t + 1] - place[t])[axis] * way / (YOUR_SPEED * scale))
        room = (high - place[t + 1])[axis] if way > 0 else (place[t + 1] - low)[axis]
        if share > 0.9 and room > 0.3 * scale:
            continue
        if 0.15 <= share <= 0.9 and room < 0.7 * scale:
            exact.append(t + share)
        else:
            vague.append((t, t + 1))
    # When your ball waits at the edge, its last impact explains why it does not move.
    return exact, [(a, b) for a, b in vague if all(abs(hit - a - 0.5) > 1.8 for hit in exact)]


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
        asked = SimpleNamespace(objects=[thing], velocities=np.array([[[speed, 0.0]]]), wall=(0, 0))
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
