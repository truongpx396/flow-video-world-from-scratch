"""Scorers are tested first: real clips pass, and every broken clip is caught."""

import numpy as np
import pytest

from flowworld.world import broken
from flowworld.world.clip import WorldSettings, make_clip
from flowworld.world.scores import read_caption, score, score_many, score_prompt, score_prompts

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


# ---- several objects, and captions ----

CROWD = ["collisions"]


@pytest.mark.parametrize(
    "settings", [WorldSettings(), WorldSettings(size=64), WorldSettings(size=64, frames=32)]
)
def test_real_clips_with_several_objects_score_at_least_099(settings):
    rows = []
    for seed in range(150):
        clip = make_clip(seed, CROWD, settings)
        rows.append(score(clip.frames, clip))
        rows[-1]["prompt"] = score_prompt(clip.frames, clip.caption)["prompt"]
        assert min(rows[-1][k] for k in (*FRACTIONS, "prompt")) >= 0.99, (seed, rows[-1])
        assert abs(rows[-1]["speed_ratio"] - 1) < 0.3, (seed, rows[-1])
    assert abs(np.mean([row["speed_ratio"] for row in rows]) - 1) < 0.03


@pytest.mark.parametrize("settings", [WorldSettings(), WorldSettings(size=64)])
def test_real_clips_with_one_object_match_their_captions(settings):
    for seed in range(150):
        clip = make_clip(seed, [], settings)
        assert score_prompt(clip.frames, clip.caption)["prompt"] >= 0.99, seed


@pytest.mark.parametrize(
    "make, name, low, high",
    [
        (broken.frozen, "speed_ratio", 0, 0.1),
        (broken.jumping_crowd, "motion", 0, 0.8),
        (broken.faded_crowd, "steady", 0, 0.8),
        (broken.recolored_crowd, "shape", 0, 0.7),
    ],
)
def test_each_broken_crowd_fails_its_matching_score(make, name, low, high):
    for seed in range(60):
        clip = make_clip(seed, CROWD)
        value = score(make(clip).frames, clip)[name]
        assert low <= value <= high, (seed, value)


def test_a_wrong_word_costs_points_in_the_matching_part():
    clip = make_clip(1, CROWD)
    assert clip.caption == "a white ball and a red square, fast"
    cases = {
        "a white ball, fast": "count",
        "a white ball and a blue square, fast": "color",
        "a white square and a red ball, fast": "shape",
        "a white ball and a red square, slow": "speed",
    }
    for caption, part in cases.items():
        parts = score_prompt(clip.frames, caption)
        assert parts[part] <= 0.5 and parts["prompt"] < 0.9, (caption, parts)


def test_frozen_and_empty_clips_do_not_match_a_caption():
    clip = make_clip(1, CROWD)
    assert score_prompt(broken.frozen(clip).frames, clip.caption)["speed"] == 0
    empty = score_prompt(np.zeros_like(clip.frames), clip.caption)
    assert empty["prompt"] == 0, empty


def test_shuffled_captions_show_what_luck_is_worth():
    """A model that ignores its prompt gets about this score. Never compare with 0."""
    clips = [make_clip(seed, CROWD) for seed in range(100)]
    frames = np.stack([clip.frames for clip in clips])
    captions = [clip.caption for clip in clips]
    assert score_prompts(frames, captions)["prompt"] >= 0.99
    assert 0.2 < score_prompts(frames, captions[1:] + captions[:1])["prompt"] < 0.6


def test_captions_without_a_speed_or_an_object():
    clip = make_clip(1, CROWD)
    assert set(score_prompt(clip.frames, "a white ball and a red square")) == {
        *("prompt", "count", "color", "shape")
    }
    assert read_caption("a red ball, slow") == ([("red", "ball")], "slow")
    with pytest.raises(ValueError, match="no object"):
        score_prompt(clip.frames, "something nice")
