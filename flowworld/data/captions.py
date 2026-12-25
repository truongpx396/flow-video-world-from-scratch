# Generated from chapters/ch09_data/main.py. Edit that file instead.
"""Library code explained in chapter 09."""

from flowworld.world.clip import FAST_WORD, describe
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES
from flowworld.world.scores import SOME_OBJECT, big_enough, common_speed, look_at, only_color


def write_caption(frames):
    """Describe a clip [T, H, W, 3] of our world, such as "a red ball, fast"."""
    size, objects, paths = frames.shape[1], [], []
    for color in COLORS:
        seen = look_at(only_color(frames, color))
        there = (seen["fit"].max(0) >= SOME_OBJECT) & big_enough(seen, size)
        if there.mean() > 0.5:  # visible in most frames
            shape = SHAPES[seen["fit"].mean(1).argmax()]
            objects.append({"color": color, "shape": shape})
            paths.append(seen["centers"])
    if not objects:
        return ""
    return describe(objects, common_speed(paths, size) * 32 / size >= FAST_WORD)
