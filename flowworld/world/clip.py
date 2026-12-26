"""Make Practice World clips with known answers (contracts/practice-world.md)."""

import itertools
from dataclasses import dataclass, replace

import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.world.collide import contact_shape, gap_to, play, simulate
from flowworld.world.colors import BACKGROUND, COLORS, WALL
from flowworld.world.render import SHAPES, coverage, extents
from flowworld.world.sound import make_sound

FEATURES = ("collisions", "hiding", "actions", "sound")
SLOWEST, FASTEST = 1.0, 2.5  # pixels per frame in a 32-pixel world
FAST_WORD = (SLOWEST + FASTEST) / 2  # from this speed on, the caption says "fast"
SLOW, FAST = (SLOWEST, 1.5), (2.0, FASTEST)  # with several objects, the words are far apart
RADII, SMALL_RADII = (3.0, 5.0), (2.6, 3.2)  # the small ones fit behind the wall
HIDING_SPEED = 1.5  # at least this fast, so that objects come out from behind the wall in time
ACTIONS = ("none", "up", "down", "left", "right")
MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])  # (x, y) for each action
YOUR_SPEED = 2.0  # pixels per frame in a 32-pixel world
YOURS = {"shape": "ball", "color": "white"}  # the object that the learner controls
HOLD = 0.75  # how likely a random player keeps the same button for one more frame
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
    wall: tuple[int, int] = (0, 0)  # the first column of the wall, and the first one after it


def make_clip(
    seed: int,
    features: list[str] | tuple[str, ...] = (),
    settings: WorldSettings | None = None,
    actions=None,
) -> Clip:
    """Make one clip. The same arguments always give the same clip.

    `actions` holds one number from 0 to 4 per frame. Without it, a random player presses buttons.
    The same seed with other actions starts with the same picture.
    """
    settings = settings or WorldSettings()
    check_features(features)
    if actions is not None and "actions" not in features:
        raise ValueError("this world has no object for your actions. Add the feature `actions`")
    rng = np.random.default_rng(seed)
    if "hiding" in features or "actions" in features:
        clip = rich_world(rng, features, settings, actions)
    elif "collisions" in features:
        clip = several_objects(rng, settings)
    else:
        clip = one_object(rng, settings)
    if "sound" not in features:
        return clip
    hits, things, count = clip.impacts, clip.objects, len(clip.audio)
    return replace(clip, audio=make_sound(hits, things, count, settings.audio_rate, settings.size))


def one_object(rng, settings: WorldSettings) -> Clip:
    """One object that bounces off the edges of the picture."""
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


def beginning(clip: Clip, frames: int, fps: int = 10) -> Clip:
    """The first frames of a clip, with everything that is true about them."""
    share = len(clip.audio) // len(clip.frames)  # pieces of sound per frame
    names = ("frames", "positions", "velocities", "visible", "actions")
    return replace(
        clip,
        **{name: getattr(clip, name)[:frames] for name in names},
        impacts=[hit for hit in clip.impacts if hit["time_s"] * fps <= frames - 1],
        audio=clip.audio[: frames * share],
    )


def rich_world(rng, features, settings: WorldSettings, actions=None) -> Clip:
    """A world with a wall, with an object for the learner, or with both."""
    size, scale, frames = settings.size, settings.size / 32, settings.frames
    crowd, acting = "collisions" in features, "actions" in features
    wall = wall_columns(size) if "hiding" in features else (0, 0)
    objects, fast, speeds = free_objects(rng, crowd, acting, wall != (0, 0), scale)
    count = len(objects)
    if acting:
        radius = SMALL_RADII[1] if wall != (0, 0) else 4.0
        objects.append({**YOURS, "radius": radius * scale, "yours": True})
    start = free_places(rng, objects, size, wall)
    angles = rng.uniform(0, 2 * np.pi, count)
    if wall != (0, 0) and not crowd:  # straight to the wall, or up to 35 degrees away from it
        angles = rng.uniform(-0.6, 0.6, count) + np.pi * (start[:count, 0] > size / 2)
    velocity = speeds[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)
    actions = check_actions(actions, frames) if acting else np.zeros(frames, np.int64)
    if acting and actions is None:
        actions = random_actions(rng, frames)
    moves = YOUR_SPEED * scale * MOVES[actions] if acting else None
    positions, velocities, contacts = play(
        objects, start, velocity, size, frames, moves, meet=crowd
    )
    picture, visible = draw(objects, positions, size, wall)
    return Clip(
        frames=picture,
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        visible=visible,
        objects=objects,
        actions=actions,
        caption=describe(objects, fast),
        impacts=[
            {"time_s": time / settings.fps, "objects": who, "speed": speed}
            for time, who, speed in contacts
        ],
        audio=np.zeros(frames * settings.audio_rate // settings.fps, np.float32),
        wall=wall,
    )


def free_objects(rng, crowd: bool, acting: bool, hiding: bool, scale: float):
    """The objects that move on their own: what they are, and how fast they are."""
    shapes = [shape for shape in SHAPES if not (acting and shape == YOURS["shape"])]
    colors = [color for color in COLORS if not (acting and color == YOURS["color"])]
    count = (2 if acting else int(rng.integers(2, 4))) if crowd else 1
    objects = [
        {"shape": str(shape), "color": str(color)}
        for shape, color in zip(
            rng.permutation(shapes)[:count], rng.permutation(colors)[:count], strict=True
        )
    ]
    for thing in objects:  # behind the wall, there is only room for smaller objects
        thing["radius"] = float(rng.uniform(*(SMALL_RADII if hiding else RADII))) * scale
    if crowd:
        fast = bool(rng.integers(2))
        speeds = rng.uniform(*(FAST if fast else SLOW), count)
    else:
        speeds = rng.uniform(HIDING_SPEED if hiding else SLOWEST, FASTEST, count)
        fast = bool(speeds[0] >= FAST_WORD)
    return objects, fast, speeds * scale


def wall_columns(size: int) -> tuple[int, int]:
    """The wall stands in the middle. It is a little wider than the largest object behind it."""
    half = size // 8
    return size // 2 - half, size // 2 + half


def random_actions(rng, frames: int) -> np.ndarray:
    """A player who holds each button for a few frames."""
    actions = rng.integers(0, len(ACTIONS), frames)
    keep = rng.random(frames) < HOLD
    for t in range(1, frames):
        if keep[t]:
            actions[t] = actions[t - 1]
    return actions


def check_actions(actions, frames: int) -> np.ndarray | None:
    """One whole number from 0 to 4 for each frame."""
    if actions is None:
        return None
    actions = np.asarray(actions, dtype=np.int64)
    if actions.shape != (frames,):
        raise ValueError(f"{frames} frames need {frames} actions, not {actions.shape}")
    if actions.min() < 0 or actions.max() >= len(ACTIONS):
        raise ValueError("an action is a number from 0 to 4: " + ", ".join(ACTIONS))
    return actions


def draw(objects: list[dict], positions, size: int, wall) -> tuple[np.ndarray, np.ndarray]:
    """Draw all objects and the wall. Later objects stand in front of earlier ones.

    Returns the frames, and which fraction of each object can be seen.
    """
    frames = len(positions)
    picture = np.broadcast_to(np.array(BACKGROUND, float), (frames, size, size, 3))
    open_air = np.ones((frames, size, size))  # what nothing in front has taken yet
    open_air[:, :, slice(*wall)] = 0
    lights = [
        coverage(thing["shape"], positions[:, k], thing["radius"], size)
        for k, thing in enumerate(objects)
    ]
    visible = np.ones((frames, len(objects)), np.float32)
    for k in reversed(range(len(objects))):
        visible[:, k] = (lights[k] * open_air).sum((1, 2)) / lights[k].sum((1, 2))
        open_air = open_air * (1 - lights[k])
    for thing, light in zip(objects, lights, strict=True):
        picture = (
            picture * (1 - light[..., None]) + np.array(COLORS[thing["color"]]) * light[..., None]
        )
    picture = np.rint(picture).astype(np.uint8)
    picture[:, :, slice(*wall)] = WALL
    return picture, visible


def free_places(rng, objects: list[dict], size: int, wall=(0, 0)) -> np.ndarray:
    """Random places in the room where no two objects touch, and nothing is hidden."""
    reach = np.array([extents(thing["shape"], thing["radius"]) for thing in objects])
    low, high = reach[:, [0, 2]] - 0.5, size - 0.5 - reach[:, [1, 3]]
    pairs = list(itertools.combinations(range(len(objects)), 2))
    outlines = [contact_shape(objects[i], objects[j]) for i, j in pairs]
    if wall != (0, 0):  # the two places next to the wall, as ranges for the centers
        ends = np.stack([wall[0] - 0.5 - reach[:, 1], high[:, 0]])
        begins = np.stack([low[:, 0], wall[1] - 0.5 + reach[:, 0]])
    while True:
        if wall != (0, 0):
            side = rng.integers(0, 2, len(objects)), np.arange(len(objects))
            low[:, 0], high[:, 0] = begins[side], ends[side]
        start = rng.uniform(low, high)
        gaps = [
            gap_to(outline, start[j] - start[i])
            for (i, j), outline in zip(pairs, outlines, strict=True)
        ]
        if min(gaps, default=size) > size / 32:
            return start


def describe(objects: list[dict], fast: bool) -> str:
    """The caption, such as "a red ball and a blue square, fast"."""
    names = [
        f"{'your' if thing.get('yours') else 'a'} {thing['color']} {thing['shape']}"
        for thing in objects
    ]
    if len(names) > 2:
        names = [", ".join(names[:-1]) + ",", names[-1]]
    return f"{' and '.join(names)}, {'fast' if fast else 'slow'}"


def check_features(features) -> None:
    """Unknown names are errors."""
    for name in features:
        if name not in FEATURES:
            raise ValueError(f"unknown feature `{name}`. Choose from {', '.join(FEATURES)}")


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
