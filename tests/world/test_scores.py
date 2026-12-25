"""Scorers are tested first: real clips pass, and every broken clip is caught."""

import numpy as np
import pytest

from flowworld.world import broken
from flowworld.world.clip import WorldSettings, make_clip
from flowworld.world.scores import score, score_many

FRACTIONS = ("shape", "steady", "motion")


@pytest.mark.parametrize(
    "settings", [WorldSettings(), WorldSettings(size=64), WorldSettings(size=64, frames=32)]
)
def test_real_clips_score_at_least_099(settings):
    for seed in range(200):
        clip = make_clip(seed, [], settings)
        for expected in (clip, None):  # with and without knowing which object to expect
            result = score(clip.frames, expected)
            assert min(result[k] for k in FRACTIONS) >= 0.99, (seed, result)
        assert abs(score(clip.frames, clip)["speed_ratio"] - 1) < 0.05, seed


@pytest.mark.parametrize(
    "make, name, low, high",
    [
        (broken.frozen, "speed_ratio", 0, 0.1),
        (broken.melting, "steady", 0, 0.8),
        (broken.melting, "shape", 0, 0.8),
        (broken.wrong_color, "shape", 0, 0.1),
        (broken.teleporting, "motion", 0, 0.9),
    ],
)
@pytest.mark.parametrize("size", [32, 64])
def test_each_broken_clip_fails_its_matching_score(make, name, low, high, size):
    for seed in range(60):
        clip = make_clip(seed, [], WorldSettings(size=size))
        value = score(make(clip).frames, clip)[name]
        assert low <= value <= high, (seed, value)


def test_a_frozen_clip_still_moves_in_a_straight_line():
    """This is why speed_ratio is always shown next to motion."""
    clip = make_clip(3)
    assert score(broken.frozen(clip).frames, clip)["motion"] == 1


@pytest.mark.parametrize("kind", ["black", "noise", "fragments"])
def test_clips_without_an_object_score_near_zero(kind):
    rng = np.random.default_rng(0)
    frames = np.zeros((16, 32, 32, 3), np.uint8)
    if kind == "noise":
        frames = rng.integers(0, 256, frames.shape, np.uint8)
    if kind == "fragments":  # what an undertrained model drew in our first trial
        frames[rng.random((16, 32, 32)) < 0.05] = (230, 60, 50)
    result = score(frames)
    assert max(result["shape"], result["motion"]) <= 0.1, result


def test_a_haze_that_nobody_can_see_does_not_spoil_a_good_clip():
    """Models leave tiny values on the black background. Once, they made good clips score 0."""
    rng = np.random.default_rng(0)
    for seed in range(60):
        clip = make_clip(seed)
        haze = rng.integers(0, 7, clip.frames.shape, np.uint8)
        result = score(np.maximum(clip.frames, haze), clip)
        assert min(result[k] for k in FRACTIONS) >= 0.99, (seed, result)


def test_a_haze_that_everybody_can_see_is_caught():
    clip = make_clip(0)
    haze = np.random.default_rng(0).integers(0, 60, clip.frames.shape, np.uint8)
    assert score(np.maximum(clip.frames, haze), clip)["shape"] <= 0.1


def test_many_clips_are_averaged():
    clips = [make_clip(seed) for seed in range(8)]
    result = score_many(np.stack([c.frames for c in clips]))
    assert result["motion"] == 1 and 0.6 < result["speed_ratio"] < 1.4
