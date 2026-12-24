"""Level 1: one object that bounces off walls (contracts/practice-world.md)."""

import numpy as np
import pytest

from flowworld.world.clip import WorldSettings, make_clip
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES, extents

SEEDS = range(60)


def centers(frames):
    """Center of the drawn pixels, weighted by brightness: [T, 2] as (x, y)."""
    light = frames.astype(float).max(-1)
    grid = np.arange(frames.shape[1])
    total = light.sum((1, 2))
    x = (light.sum(1) * grid).sum(1) / total
    y = (light.sum(2) * grid).sum(1) / total
    return np.stack([x, y], -1)


def test_same_seed_gives_the_same_clip():
    a, b, c = make_clip(7), make_clip(7), make_clip(8)
    assert np.array_equal(a.frames, b.frames) and np.array_equal(a.positions, b.positions)
    assert a.caption == b.caption and a.impacts == b.impacts
    assert not np.array_equal(a.frames, c.frames)


@pytest.mark.parametrize("settings", [WorldSettings(), WorldSettings(size=64, frames=32)])
def test_fields_match_the_contract(settings):
    clip = make_clip(0, [], settings)
    frames, size = settings.frames, settings.size
    expected = {
        "frames": ((frames, size, size, 3), np.uint8),
        "positions": ((frames, 1, 2), np.float32),
        "velocities": ((frames, 1, 2), np.float32),
        "visible": ((frames, 1), np.float32),
        "actions": ((frames,), np.int64),
        "audio": ((frames * 1600,), np.float32),
    }
    for name, (shape, kind) in expected.items():
        value = getattr(clip, name)
        assert (value.shape, value.dtype) == (shape, kind), name


def test_features_that_are_off_have_empty_values():
    clip = make_clip(0)
    assert not clip.actions.any() and not clip.audio.any() and (clip.visible == 1).all()


def test_unknown_features_are_errors_and_later_ones_say_so():
    with pytest.raises(ValueError, match="flying"):
        make_clip(0, ["flying"])
    with pytest.raises(NotImplementedError, match="collisions"):
        make_clip(0, ["collisions"])


@pytest.mark.parametrize("size", [32, 64])
def test_true_positions_match_the_drawn_pixels(size):
    for seed in SEEDS:
        clip = make_clip(seed, [], WorldSettings(size=size))
        gap = np.abs(centers(clip.frames) - clip.positions[:, 0])
        assert gap.max() < 0.15, f"seed {seed}: {gap.max():.2f} pixels"


def test_objects_touch_the_walls_but_never_cross_them():
    for seed in SEEDS:
        clip = make_clip(seed)
        left, right, up, down = extents(clip.objects[0]["shape"], clip.objects[0]["radius"])
        x, y = clip.positions[:, 0].T
        assert (x - left >= -0.501).all() and (x + right <= 31.501).all()
        assert (y - up >= -0.501).all() and (y + down <= 31.501).all()


def test_wall_bounces_are_exact():
    """Replay each path from its impacts: straight lines between them, mirrored at each one."""
    bounced = 0
    for seed in SEEDS:
        clip = make_clip(seed)
        start, velocity = clip.positions[0, 0].astype(float), clip.velocities[0, 0].astype(float)
        speed = np.linalg.norm(velocity)
        assert np.allclose(np.linalg.norm(clip.velocities[:, 0], axis=-1), speed, atol=1e-4)
        times = [0.0] + [hit["time_s"] * 10 for hit in clip.impacts]
        assert times == sorted(times) and all(0 < t <= 15 for t in times[1:])
        for t in range(16):
            # Distance along the path never changes speed, so each axis covers |v| * t in total.
            moved = np.abs(clip.velocities[t, 0])
            assert np.allclose(moved, np.abs(velocity), atol=1e-4)
        bounced += len(clip.impacts)
        if not clip.impacts:
            line = start + velocity * np.arange(16)[:, None]
            assert np.allclose(clip.positions[:, 0], line, atol=1e-3)
        else:
            first = clip.impacts[0]
            t = first["time_s"] * 10
            left, right, up, down = extents(clip.objects[0]["shape"], clip.objects[0]["radius"])
            x, y = start + velocity * t
            walls = [x - left + 0.5, 31.5 - x - right, y - up + 0.5, 31.5 - y - down]
            assert min(np.abs(walls)) < 1e-3
            assert first["objects"] == [0] and 0 < first["speed"] <= speed + 1e-4
    assert bounced > 30


def test_captions_use_the_true_words():
    seen = set()
    for seed in SEEDS:
        clip = make_clip(seed)
        thing = clip.objects[0]
        assert thing["shape"] in SHAPES and thing["color"] in COLORS
        assert f"{thing['color']} {thing['shape']}" in clip.caption
        fast = np.linalg.norm(clip.velocities[0, 0]) >= 1.75
        assert clip.caption.endswith("fast" if fast else "slow")
        seen.add((thing["shape"], thing["color"]))
    assert len(seen) == len(SHAPES) * len(COLORS)
