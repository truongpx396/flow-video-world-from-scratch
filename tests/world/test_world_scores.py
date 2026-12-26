"""Scores for worlds with a wall, with actions, and for long clips. Real clips come first."""

import numpy as np
import pytest

from flowworld.world import broken
from flowworld.world.clip import WorldSettings, make_clip
from flowworld.world.scores import drift, score, score_many, score_over_time, score_prompt

PARTS = ("shape", "steady", "motion", "action", "memory")
WORLDS = (["hiding"], ["actions"], ["hiding", "actions"], ["hiding", "collisions"],
          ["actions", "collisions"], ["hiding", "actions", "collisions"])  # fmt: skip
LONG = WorldSettings(frames=48)


@pytest.mark.parametrize(
    "settings", [WorldSettings(), LONG, WorldSettings(size=64, frames=32)], ids=str
)
@pytest.mark.parametrize("features", WORLDS, ids="+".join)
def test_real_clips_score_at_least_099(features, settings):
    speeds, names = [], set()
    for seed in range(100):
        clip = make_clip(seed, features, settings)
        result = score(clip.frames, clip)
        names |= set(result)
        for name in PARTS:
            assert result.get(name, 1) >= 0.99, (seed, result)
        assert score_prompt(clip.frames, clip.caption)["prompt"] >= 0.99, seed
        speeds.append(result.get("speed_ratio", np.nan))
    assert abs(np.nanmean(speeds) - 1) < 0.05
    assert ("action" in names) == ("actions" in features)
    if "hiding" in features:
        assert "memory" in names


@pytest.mark.parametrize(
    "make, features, name, high",
    [
        (broken.other_actions, ["actions"], "action", 0.6),
        (broken.other_actions, ["actions", "collisions"], "action", 0.6),
        (broken.late_actions, ["actions"], "action", 0.9),
        (broken.forgotten, ["hiding"], "memory", 0),
        (broken.forgotten, ["hiding", "actions"], "memory", 0),
        (broken.swapped, ["hiding"], "memory", 0),
        (broken.misplaced, ["hiding"], "memory", 0),
        (broken.jumping_crowd, ["hiding"], "motion", 0.85),
        (broken.jumping_crowd, ["hiding", "collisions"], "motion", 0.65),
        (broken.faded_crowd, ["hiding", "actions"], "steady", 0.9),
    ],
)
def test_each_broken_clip_fails_its_matching_score(make, features, name, high):
    values = []
    for seed in range(60):
        clip = make_clip(seed, features, LONG)
        if name in score(clip.frames, clip):
            values.append(score(make(clip).frames, clip).get(name))
    values = [value for value in values if value is not None]
    assert len(values) > 20
    assert np.mean(values) <= high and (high > 0 or max(values) == 0), values


def test_a_model_that_ignores_the_buttons_gets_little():
    """There are five actions, so luck is worth about 0.2, and a still ball a little more."""
    clips = [make_clip(seed, ["actions"], LONG) for seed in range(60)]
    asleep = [make_clip(seed, ["actions"], LONG, np.zeros(48, int)) for seed in range(60)]
    rows = [score(a.frames, b)["action"] for a, b in zip(asleep, clips, strict=True)]
    assert 0.1 < np.mean(rows) < 0.45


def test_an_object_that_never_comes_back_is_noticed():
    """At first, it may be behind the wall. After two seconds, this excuse is over."""
    rows = []
    for seed in range(40):
        clip = make_clip(seed, ["hiding"], WorldSettings(frames=96))
        rows.append(score(broken.forgotten(clip).frames, clip)["shape"])
    assert max(rows) < 0.6


def test_many_clips_are_averaged_even_if_some_have_no_return():
    clips = [make_clip(seed, ["hiding"], WorldSettings(frames=10)) for seed in range(30)]
    alone = [score(clip.frames, clip) for clip in clips]
    assert 0 < sum("memory" in row for row in alone) < 30
    assert score_many(np.stack([clip.frames for clip in clips]), clips)["memory"] == 1


# ---- quality over time ----


@pytest.mark.parametrize("features", ([], ["hiding", "actions"], ["collisions"]), ids="+".join)
def test_real_clips_do_not_drift(features):
    clips = [make_clip(seed, features, WorldSettings(frames=96)) for seed in range(12)]
    curves = score_over_time([clip.frames for clip in clips], clips, window=16)
    assert all(len(curve) == 6 for curve in curves.values())
    for name in ("shape", "steady", "motion"):
        assert min(curves[name]) >= 0.99
    change = drift(curves, window=16, fps=10)
    assert abs(change["shape"]) < 0.01 and abs(change["drift"]) < 0.01


def test_a_fading_clip_drifts_down():
    clips = [make_clip(seed, ["actions"], WorldSettings(frames=96)) for seed in range(12)]
    curves = score_over_time([broken.faded_crowd(clip).frames for clip in clips], clips, window=16)
    assert curves["shape"][0] > 0.9 > 0.6 > curves["shape"][-1]
    assert drift(curves, window=16, fps=10)["shape"] < -0.3


def test_drift_by_hand():
    """From 1.0 to 0.7 in three windows of one second: 0.1 per second, so 1.0 per 10 seconds."""
    assert drift({"shape": [1.0, 0.9, 0.8, 0.7]}, window=10, fps=10)["shape"] == pytest.approx(-1)
