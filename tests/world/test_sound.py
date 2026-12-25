"""The sound of the world: exact starts, the right pitch, and louder for faster impacts."""

import numpy as np
import pytest

from flowworld.core.config import WorldSettings
from flowworld.world.clip import make_clip
from flowworld.world.sound import (
    PITCH,
    SOFTEST,
    loudness,
    make_sound,
    pitch_of,
    sound_starts,
)

RATE = 16_000
BALL = [{"shape": "ball", "color": "red", "radius": 4.0}]


def hit(time, speed=2.0, objects=(0,)):
    return {"time_s": time, "objects": list(objects), "speed": speed}


def test_the_same_seed_gives_the_same_sound_and_the_picture_does_not_change():
    one, two = (make_clip(3, ["sound"]) for _ in range(2))
    assert np.array_equal(one.audio, two.audio) and one.audio.dtype == np.float32
    assert one.audio.shape == (16 * 1600,) and np.abs(one.audio).max() <= 1
    silent = make_clip(3)
    assert np.array_equal(silent.frames, one.frames) and not silent.audio.any()


@pytest.mark.parametrize("time", [0.1, 0.12345, 0.7, 1.49999])
def test_a_sound_starts_at_the_exact_moment(time):
    sound = make_sound([hit(time)], BALL, 32_000, RATE)
    first = np.flatnonzero(sound)[0] / RATE
    assert 0 <= first - time < 2.1 / RATE  # the next piece of sound. The very first one can be 0
    (start,) = sound_starts(sound)
    assert abs(start - time) < 0.002


def test_a_clip_is_silent_until_its_first_impact():
    found = 0
    for seed in range(40):
        clip = make_clip(seed, ["sound"])
        loud = [i for i in clip.impacts if loudness(i["speed"])]
        if not loud:
            assert not clip.audio.any()
            continue
        first = min(i["time_s"] for i in loud)
        assert 0 <= np.flatnonzero(clip.audio)[0] / RATE - first < 2.1 / RATE
        found += 1
    assert found > 15


@pytest.mark.parametrize("shape", PITCH)
def test_the_pitch_depends_on_the_object(shape):
    sound = make_sound([hit(0.2)], [{"shape": shape}], 16_000, RATE)
    assert pitch_of(sound, 0.2) == pytest.approx(PITCH[shape], rel=0.03)


def test_when_two_objects_meet_we_hear_both():
    things = [{"shape": "ball"}, {"shape": "square"}]
    both = make_sound([hit(0.1, 3, (0, 1))], things, 8000, RATE)
    alone = [make_sound([hit(0.1, 3, (k,))], things, 8000, RATE) for k in (0, 1)]
    assert np.allclose(both, (alone[0] + alone[1]) / 2, atol=1e-6)


def test_faster_impacts_are_louder_and_soft_touches_are_silent():
    peaks = [np.abs(make_sound([hit(0.1, v)], BALL, 8000, RATE)).max() for v in (0.3, 0.5, 1, 2, 4)]
    assert peaks[0] == 0 and peaks[1] > 0.1 and (np.diff(peaks) > 0).all()
    assert loudness(SOFTEST) == pytest.approx(0.2) and loudness(99) == pytest.approx(0.8)


def test_a_larger_picture_sounds_the_same():
    small, large = (make_sound([hit(0.1, 2 * k)], BALL, 8000, RATE, 32 * k) for k in (1, 2))
    assert np.array_equal(small, large)


def test_starts_are_found_from_the_sound_alone():
    times = [0.2, 0.31, 0.75, 1.2]
    sound = make_sound([hit(t, v) for t, v in zip(times, (3, 4, 1, 2), strict=True)], BALL,
                       32_000, RATE)  # fmt: skip
    assert np.abs(sound_starts(sound) - times).max() < 0.004
    assert len(sound_starts(np.zeros(32_000))) == 0
    faint = np.random.default_rng(0).normal(0, 0.01, 32_000)
    assert np.abs(sound_starts(sound + faint) - times).max() < 0.006


def test_nothing_is_cut_at_the_end():
    sound = make_sound([hit(0.99)], BALL, 16_000, RATE)
    assert len(sound) == 16_000 and sound[-100:].any()
    assert not make_sound([hit(1.5)], BALL, 16_000, RATE).any()  # after the end


def test_other_sample_rates_keep_the_pitch():
    clip = make_clip(0, ["sound"], WorldSettings(audio_rate=8000))
    assert clip.audio.shape == (16 * 800,)
    sound = make_sound([hit(0.1)], BALL, 8000, 8000)
    assert pitch_of(sound, 0.1, 8000) == pytest.approx(PITCH["ball"], rel=0.03)
