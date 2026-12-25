"""Level 2: several objects that collide (contracts/practice-world.md)."""

import itertools

import numpy as np
import pytest

from flowworld.world.clip import WorldSettings, make_clip
from flowworld.world.collide import contact_shape, gap_to, time_of_contact
from flowworld.world.render import extents

SEEDS = range(80)
WORLD = ["collisions"]


def pairs(clip):
    return itertools.combinations(range(len(clip.objects)), 2)


def test_the_same_seed_gives_the_same_clip():
    a, b = make_clip(7, WORLD), make_clip(7, WORLD)
    assert np.array_equal(a.frames, b.frames) and a.impacts == b.impacts
    assert not np.array_equal(a.frames, make_clip(8, WORLD).frames)


def test_one_object_clips_did_not_change():
    """Chapters 02 to 06 were built with these clips."""
    clip = make_clip(7)
    assert clip.caption == "a yellow triangle, fast"
    assert int(clip.frames.astype(np.int64).sum()) == 417566


def test_objects_in_one_clip_differ_in_shape_and_color():
    counts = set()
    for seed in SEEDS:
        things = make_clip(seed, WORLD).objects
        counts.add(len(things))
        for name in ("shape", "color"):
            assert len({thing[name] for thing in things}) == len(things)
    assert counts == {2, 3}


def test_fields_match_the_contract():
    clip = make_clip(0, WORLD, WorldSettings(size=64, frames=32))
    k = len(clip.objects)
    assert clip.frames.shape == (32, 64, 64, 3) and clip.frames.dtype == np.uint8
    assert clip.positions.shape == clip.velocities.shape == (32, k, 2)
    assert clip.visible.shape == (32, k) and (clip.visible == 1).all()


@pytest.mark.parametrize("size", [32, 64])
def test_objects_never_overlap_or_leave_the_room(size):
    for seed in SEEDS:
        clip = make_clip(seed, WORLD, WorldSettings(size=size, frames=32))
        for i, j in pairs(clip):
            outline = contact_shape(clip.objects[i], clip.objects[j])
            offsets = clip.positions[:, j] - clip.positions[:, i]
            assert min(gap_to(outline, offset) for offset in offsets) > -1e-3, seed
        for k, thing in enumerate(clip.objects):
            left, right, up, down = extents(thing["shape"], thing["radius"])
            x, y = clip.positions[:, k].T
            assert (x - left >= -0.501).all() and (x + right <= size - 0.499).all()
            assert (y - up >= -0.501).all() and (y + down <= size - 0.499).all()


def test_collisions_keep_momentum_and_energy():
    """All objects weigh the same, so both are plain sums. Walls may turn momentum around."""
    checked = 0
    for seed in SEEDS:
        clip = make_clip(seed, WORLD)
        energy = (clip.velocities.astype(float) ** 2).sum((1, 2))
        assert np.allclose(energy, energy[0], rtol=1e-5)
        times = [hit["time_s"] * 10 for hit in clip.impacts]
        for t in range(15):
            hits = [hit for hit, time in zip(clip.impacts, times, strict=True) if t < time <= t + 1]
            if hits and all(len(hit["objects"]) == 2 for hit in hits):
                before, after = clip.velocities[t : t + 2].astype(float).sum(1)
                assert np.allclose(before, after, atol=1e-4), seed
                assert not np.allclose(clip.velocities[t], clip.velocities[t + 1])
                checked += 1
    assert checked > 40


def test_contact_times_are_exact():
    """At the recorded moment, the two objects touch. A moment earlier, they do not."""
    checked = 0
    for seed in SEEDS:
        clip = make_clip(seed, WORLD)
        times = [hit["time_s"] * 10 for hit in clip.impacts]
        assert times == sorted(times) and all(0 < t <= 15 for t in times)
        meetings = [k for k, hit in enumerate(clip.impacts) if len(hit["objects"]) == 2]
        if not meetings or meetings[0] != 0:
            continue  # follow only the first event, because the paths before it are straight lines
        i, j = clip.impacts[0]["objects"]
        outline = contact_shape(clip.objects[i], clip.objects[j])
        offset = (clip.positions[0, j] - clip.positions[0, i]).astype(float)
        speed = (clip.velocities[0, j] - clip.velocities[0, i]).astype(float)
        assert abs(gap_to(outline, offset + speed * times[0])) < 1e-3
        assert gap_to(outline, offset + speed * (times[0] - 0.05)) > 1e-4
        assert 0 < clip.impacts[0]["speed"] <= np.linalg.norm(speed) + 1e-4
        checked += 1
    assert checked > 15


def test_two_balls_that_meet_head_on_by_hand():
    """Radius 3 and 4, centers 12 apart, closing at 2 per frame: contact after 2.5 frames."""
    outline = contact_shape({"shape": "ball", "radius": 3}, {"shape": "ball", "radius": 4})
    time, normal = time_of_contact(outline, np.array([12.0, 0.0]), np.array([-2.0, 0.0]))
    assert time == pytest.approx(2.5) and normal == pytest.approx([1, 0])
    assert time_of_contact(outline, np.array([12.0, 0.0]), np.array([2.0, 0.0])) is None
    assert time_of_contact(outline, np.array([12.0, 8.0]), np.array([-2.0, 0.0])) is None


def test_captions_name_every_object_and_the_speed():
    for seed in SEEDS:
        clip = make_clip(seed, WORLD)
        for thing in clip.objects:
            assert f"a {thing['color']} {thing['shape']}" in clip.caption
        typical = np.sqrt((clip.velocities[0] ** 2).sum(-1).mean())
        assert clip.caption.endswith(", fast" if typical > 1.75 else ", slow")
        assert not 1.5 < typical < 2, "the words slow and fast must be easy to tell apart"
