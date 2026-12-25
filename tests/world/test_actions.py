"""Level 4: one object that the learner controls (contracts/practice-world.md)."""

import numpy as np
import pytest

from flowworld.world.clip import ACTIONS, YOUR_SPEED, WorldSettings, beginning, make_clip
from flowworld.world.render import extents

SEEDS = range(60)
UP, DOWN, LEFT, RIGHT = (ACTIONS.index(name) for name in ("up", "down", "left", "right"))
WORLDS = (["actions"], ["actions", "hiding"], ["actions", "collisions"],
          ["actions", "collisions", "hiding"])  # fmt: skip


def room(clip, size=32):
    """The smallest and largest place for the center of your object."""
    left, right, up, down = extents(clip.objects[-1]["shape"], clip.objects[-1]["radius"])
    return np.array([left, up]) - 0.5, size - 0.5 - np.array([right, down])


@pytest.mark.parametrize("features", WORLDS)
def test_the_last_object_is_yours_and_always_looks_the_same(features):
    for seed in SEEDS:
        clip = make_clip(seed, features)
        assert [bool(thing.get("yours")) for thing in clip.objects][-1]
        assert sum(bool(thing.get("yours")) for thing in clip.objects) == 1
        assert (clip.objects[-1]["shape"], clip.objects[-1]["color"]) == ("ball", "white")
        for name in ("shape", "color"):
            assert len({thing[name] for thing in clip.objects}) == len(clip.objects)
        assert "your white ball" in clip.caption


@pytest.mark.parametrize(
    "action, move", [(UP, (0, -1)), (DOWN, (0, 1)), (LEFT, (-1, 0)), (RIGHT, (1, 0)), (0, (0, 0))]
)
def test_each_action_moves_your_object_exactly(action, move):
    """Action t acts between frame t and frame t + 1."""
    for seed in range(20):
        actions = np.zeros(16, int)
        actions[5] = action
        path = make_clip(seed, ["actions"], actions=actions).positions[:, -1]
        low, high = room(make_clip(seed, ["actions"]))
        assert np.array_equal(path[:6], np.repeat(path[:1], 6, 0))
        assert np.allclose(path[6], np.clip(path[5] + YOUR_SPEED * np.array(move), low, high))
        assert np.array_equal(path[6:], np.repeat(path[6:7], 10, 0))


@pytest.mark.parametrize("size", [32, 64])
def test_your_object_stops_at_the_walls_of_the_room(size):
    for action, axis, side in ((UP, 1, 0), (DOWN, 1, 1), (LEFT, 0, 0), (RIGHT, 0, 1)):
        clip = make_clip(1, ["actions"], WorldSettings(size=size, frames=32), np.full(32, action))
        assert np.isclose(clip.positions[-1, -1, axis], room(clip, size)[side][axis])
        hits = [hit for hit in clip.impacts if hit["objects"] == [1]]
        assert len(hits) == 1 and np.isclose(hits[0]["speed"], YOUR_SPEED * size / 32)


def test_the_same_start_with_other_actions():
    """This is what a game needs: one world, and many ways to play it."""
    up, down = (make_clip(4, ["actions"], actions=np.full(16, a)) for a in (UP, DOWN))
    assert np.array_equal(up.frames[0], down.frames[0])
    assert np.array_equal(up.positions[:, 0], down.positions[:, 0])  # the free object
    assert up.positions[-1, 1, 1] < down.positions[-1, 1, 1]


def test_random_actions_use_every_button_and_hold_it_for_a_while():
    actions = np.stack([make_clip(seed, ["actions"]).actions for seed in range(200)])
    share = np.bincount(actions.ravel(), minlength=5) / actions.size
    assert share.min() > 0.1 and actions.dtype == np.int64
    assert 0.6 < (actions[:, 1:] == actions[:, :-1]).mean() < 0.9


def test_the_beginning_of_a_clip_is_a_shorter_clip():
    actions = np.arange(48) % 5
    long = make_clip(3, ["actions"], WorldSettings(frames=48), actions)
    short = make_clip(3, ["actions"], WorldSettings(frames=16), actions[:16])
    cut = beginning(long, 16)
    for name in ("frames", "positions", "velocities", "visible", "actions", "audio"):
        assert np.array_equal(getattr(cut, name), getattr(short, name)), name
    assert cut.impacts == short.impacts and cut.objects == short.objects


def test_wrong_actions_are_errors():
    with pytest.raises(ValueError, match="0 to 4"):
        make_clip(0, ["actions"], actions=[7] * 16)
    with pytest.raises(ValueError, match="16"):
        make_clip(0, ["actions"], actions=[0] * 3)
    with pytest.raises(ValueError, match="actions"):
        make_clip(0, [], actions=[0] * 16)


@pytest.mark.parametrize(
    "features", [["actions", "collisions"], ["actions", "collisions", "hiding"]]
)
def test_other_objects_fly_away_from_yours_and_keep_their_energy(features):
    met = 0
    for seed in SEEDS:
        clip = make_clip(seed, features, WorldSettings(frames=64))
        energy = (clip.velocities[:, :-1].astype(float) ** 2).sum((1, 2))
        assert np.allclose(energy, energy[0], rtol=1e-4), seed
        yours = len(clip.objects) - 1
        for hit in clip.impacts:
            assert hit["speed"] > 0
            met += len(hit["objects"]) == 2 and yours in hit["objects"]
        low, high = room(clip)
        assert (clip.positions[:, -1] >= low - 1e-3).all()
        assert (clip.positions[:, -1] <= high + 1e-3).all()
    assert met > 30


def test_a_trapped_object_does_not_stop_the_world():
    """You can press an object against a wall for as long as you want."""
    settings = WorldSettings(frames=300)
    for seed in range(12):
        for action in (UP, DOWN, LEFT, RIGHT):
            held = np.full(300, action)
            held[::7] = 0
            clip = make_clip(seed, ["actions", "collisions"], settings, held)
            assert len(clip.frames) == 300


def test_all_features_except_sound_work_together():
    clip = make_clip(0, ["hiding", "actions", "collisions"], WorldSettings(size=64, frames=32))
    assert len(clip.objects) == 3 and clip.wall != (0, 0) and clip.actions.any()
    assert clip.positions.shape == clip.velocities.shape == (32, 3, 2)
    with pytest.raises(NotImplementedError, match="sound"):
        make_clip(0, ["sound"])
