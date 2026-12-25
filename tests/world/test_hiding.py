"""Level 3: a wall that hides objects (contracts/practice-world.md)."""

import numpy as np
import pytest

from flowworld.world.clip import WALL, WorldSettings, make_clip, wall_columns
from flowworld.world.colors import COLORS
from flowworld.world.render import coverage, extents

SEEDS = range(80)
LONG = WorldSettings(frames=32)
WORLDS = (["hiding"], ["hiding", "actions"], ["hiding", "collisions"],
          ["hiding", "actions", "collisions"])  # fmt: skip


@pytest.mark.parametrize("features", WORLDS)
def test_the_same_seed_gives_the_same_clip(features):
    a, b = make_clip(7, features), make_clip(7, features)
    assert np.array_equal(a.frames, b.frames) and a.impacts == b.impacts
    assert not np.array_equal(a.frames, make_clip(8, features).frames)


@pytest.mark.parametrize("size", [32, 64])
def test_the_wall_stands_still_in_front_of_everything(size):
    for seed in range(20):
        clip = make_clip(seed, ["hiding", "collisions"], WorldSettings(size=size))
        left, right = clip.wall
        assert (left, right) == wall_columns(size)
        assert (clip.frames[:, :, left:right] == WALL).all()
        assert not (clip.frames[:, :, left - 1] == WALL).all(-1).any()


def test_there_is_no_wall_without_the_feature():
    for features in ([], ["collisions"], ["actions"]):
        clip = make_clip(0, features)
        assert clip.wall == (0, 0) and not (clip.frames == WALL).all(-1).any()


@pytest.mark.parametrize("features", WORLDS)
def test_visible_is_the_true_fraction(features):
    """Draw each object alone, take away what stands in front of it, and compare the light."""
    hidden = 0
    for seed in range(30):
        clip = make_clip(seed, features)
        open_air = np.ones((32, 32))
        open_air[:, slice(*clip.wall)] = 0
        for k in reversed(range(len(clip.objects))):  # the last object stands in front
            thing = clip.objects[k]
            light = coverage(thing["shape"], clip.positions[:, k], thing["radius"], 32)
            true = (light * open_air).sum((1, 2)) / light.sum((1, 2))
            assert np.allclose(clip.visible[:, k], true, atol=1e-4), (seed, k)
            open_air = open_air * (1 - light)
            hidden += (true < 0.01).sum()
    assert hidden > 10


def test_objects_start_in_the_open_and_can_hide_completely():
    returns = 0
    for seed in SEEDS:
        clip = make_clip(seed, ["hiding"], LONG)
        left, right = clip.wall
        thing, x = clip.objects[0], clip.positions[0, 0, 0]
        before, after, _, _ = extents(thing["shape"], thing["radius"])
        assert before + after < right - left
        assert x + after <= left - 0.5 + 1e-4 or x - before >= right - 0.5 - 1e-4
        assert clip.visible[0].min() == 1
        gone = np.flatnonzero(clip.visible[:, 0] < 0.01)
        returns += bool(len(gone)) and clip.visible[gone[0] :, 0].max() > 0.99
    assert returns > 0.9 * len(SEEDS)


def test_a_wall_changes_what_we_see_but_not_the_path():
    """Behind the wall, the object goes on in a straight line."""
    for seed in SEEDS:
        clip = make_clip(seed, ["hiding"], LONG)
        assert np.allclose(np.abs(clip.velocities[:, 0]), np.abs(clip.velocities[0, 0]), atol=1e-5)


def test_the_wall_has_its_own_color():
    assert WALL not in COLORS.values()
