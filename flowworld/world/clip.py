"""Make Practice World clips with known answers (contracts/practice-world.md)."""

import itertools
from dataclasses import dataclass

import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.collide import contact_shape, gap_to, simulate
from flowworld.world.colors import BACKGROUND, COLORS
from flowworld.world.render import SHAPES, coverage, extents

FEATURES = ("collisions", "hiding", "actions", "sound")
READY = ("collisions",)  # features that exist so far. Later slices add more
SLOWEST, FASTEST = 1.0, 2.5  # pixels per frame in a 32-pixel world
FAST_WORD = (SLOWEST + FASTEST) / 2  # from this speed on, the caption says "fast"
SLOW, FAST = (SLOWEST, 1.5), (2.0, FASTEST)  # with several objects, the words are far apart
DATA_VERSION = "practice-world-1"  # changes whenever the same seed would give another clip


@dataclass
class Clip:
    """A video together with everything that is true about it."""

    frames: np.ndarray  # uint8 [T, H, W, 3]
    positions: np.ndarray  # float32 [T, K, 2], object centers in pixels as (x, y)
    velocities: np.ndarray  # float32 [T, K, 2], pixels per frame
    visible: np.ndarray  # float32 [T, K], visible fraction of each object
    objects: list[dict]  # shape, color, and radius of each object
    actions: np.ndarray  # int64 [T], the action between frame t and t+1. 0 is "none"
    caption: str
    impacts: list[dict]  # time_s, objects, and speed of each contact
    audio: np.ndarray  # float32 [T * audio_rate / fps]


def make_clip(
    seed: int, features: list[str] | tuple[str, ...] = (), settings: WorldSettings | None = None
) -> Clip:
    """Make one clip. The same arguments always give the same clip."""
    settings = settings or WorldSettings()
    check_features(features)
    rng = np.random.default_rng(seed)
    if "collisions" in features:
        return several_objects(rng, settings)
    scale = settings.size / 32
    shape = SHAPES[rng.integers(len(SHAPES))]
    color = list(COLORS)[rng.integers(len(COLORS))]
    radius = float(rng.uniform(3, 5)) * scale
    speed = float(rng.uniform(SLOWEST, FASTEST))
    angle = float(rng.uniform(0, 2 * np.pi))
    velocity = speed * scale * np.array([np.cos(angle), np.sin(angle)])
    left, right, up, down = extents(shape, radius)
    # Pixel 0 covers the range from -0.5 to 0.5, so the walls are at -0.5 and size - 0.5.
    low = np.array([left, up]) - 0.5
    high = settings.size - 0.5 - np.array([right, down])
    start = rng.uniform(low, high)

    positions, velocities = bounce(start, velocity, low, high, settings.frames)
    light = coverage(shape, positions, radius, settings.size)[..., None]
    picture = np.array(BACKGROUND) * (1 - light) + np.array(COLORS[color]) * light
    return Clip(
        frames=np.rint(picture).astype(np.uint8),
        positions=positions[:, None].astype(np.float32),
        velocities=velocities[:, None].astype(np.float32),
        visible=np.ones((settings.frames, 1), np.float32),
        objects=[{"shape": shape, "color": color, "radius": radius}],
        actions=np.zeros(settings.frames, np.int64),
        caption=f"a {color} {shape}, {'fast' if speed >= FAST_WORD else 'slow'}",
        impacts=wall_impacts(start, velocity, low, high, settings),
        audio=np.zeros(settings.frames * settings.audio_rate // settings.fps, np.float32),
    )


def several_objects(rng, settings: WorldSettings) -> Clip:
    """Two or three objects that differ in shape and color, and bounce off each other."""
    scale, count = settings.size / 32, int(rng.integers(2, 4))
    shapes, colors = rng.permutation(SHAPES)[:count], rng.permutation(list(COLORS))[:count]
    objects = [
        {"shape": str(shape), "color": str(color), "radius": float(rng.uniform(3, 5)) * scale}
        for shape, color in zip(shapes, colors, strict=True)
    ]
    fast = bool(rng.integers(2))
    speeds = rng.uniform(*(FAST if fast else SLOW), count) * scale
    angles = rng.uniform(0, 2 * np.pi, count)
    velocity = speeds[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)
    start = free_places(rng, objects, settings.size)
    positions, velocities, contacts = simulate(
        objects, start, velocity, settings.size, settings.frames
    )
    picture = np.broadcast_to(
        np.array(BACKGROUND, float), (settings.frames, *(settings.size,) * 2, 3)
    )
    for k, thing in enumerate(objects):
        light = coverage(thing["shape"], positions[:, k], thing["radius"], settings.size)[..., None]
        picture = picture * (1 - light) + np.array(COLORS[thing["color"]]) * light
    impacts = [
        {"time_s": time / settings.fps, "objects": who, "speed": speed}
        for time, who, speed in contacts
        if 0 < time <= settings.frames - 1
    ]
    return Clip(
        frames=np.rint(picture).astype(np.uint8),
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        visible=np.ones((settings.frames, count), np.float32),
        objects=objects,
        actions=np.zeros(settings.frames, np.int64),
        caption=describe(objects, fast),
        impacts=impacts,
        audio=np.zeros(settings.frames * settings.audio_rate // settings.fps, np.float32),
    )


def free_places(rng, objects: list[dict], size: int) -> np.ndarray:
    """Random places in the room where no two objects touch."""
    reach = np.array([extents(thing["shape"], thing["radius"]) for thing in objects])
    low, high = reach[:, [0, 2]] - 0.5, size - 0.5 - reach[:, [1, 3]]
    pairs = list(itertools.combinations(range(len(objects)), 2))
    outlines = [contact_shape(objects[i], objects[j]) for i, j in pairs]
    while True:
        start = rng.uniform(low, high)
        gaps = [
            gap_to(outline, start[j] - start[i])
            for (i, j), outline in zip(pairs, outlines, strict=True)
        ]
        if min(gaps) > size / 32:
            return start


def describe(objects: list[dict], fast: bool) -> str:
    """The caption, such as "a red ball and a blue square, fast"."""
    names = [f"a {thing['color']} {thing['shape']}" for thing in objects]
    if len(names) > 2:
        names = [", ".join(names[:-1]) + ",", names[-1]]
    return f"{' and '.join(names)}, {'fast' if fast else 'slow'}"


def check_features(features) -> None:
    """Unknown names are errors. Known ones that are not built yet say so."""
    for name in features:
        if name not in FEATURES:
            raise ValueError(f"unknown feature `{name}`. Choose from {', '.join(FEATURES)}")
        if name not in READY:
            raise NotImplementedError(f"the feature `{name}` arrives in a later release slice")


def bounce(start, velocity, low, high, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact positions and velocities at each frame, however often the object hits a wall.

    Imagine the room mirrored again and again. In the mirrored rooms the path is one straight
    line. Folding it back into the real room gives the bounces.
    """
    room = high - low
    straight = (start - low) + velocity * np.arange(frames)[:, None]
    inside = np.mod(straight, 2 * room)
    mirrored = inside > room
    positions = low + np.where(mirrored, 2 * room - inside, inside)
    return positions, np.where(mirrored, -velocity, velocity)


def wall_impacts(start, velocity, low, high, settings: WorldSettings) -> list[dict]:
    """The exact time and speed of every wall contact, finer than one frame."""
    hits = []
    for axis in range(2):
        room, v, offset = (high - low)[axis], velocity[axis], (start - low)[axis]
        end = offset + v * (settings.frames - 1)
        # In the mirrored rooms, there is a wall at every multiple of the room size.
        first, last = sorted((offset / room, end / room))
        for wall in range(int(np.ceil(first)), int(np.floor(last)) + 1):
            frame = (wall * room - offset) / v
            if 0 < frame <= settings.frames - 1:
                hits.append(
                    {"time_s": float(frame / settings.fps), "objects": [0], "speed": float(abs(v))}
                )
    return sorted(hits, key=lambda hit: hit["time_s"])
