"""The sound of the world: exact starts, the right pitch, and louder for faster impacts."""

import wave

import av
import numpy as np
import pytest
import torch

from flowworld.core.config import WorldSettings
from flowworld.world.batches import save_movie, tone_batch
from flowworld.world.clip import make_clip
from flowworld.world.collide import play
from flowworld.world.render import SHAPES
from flowworld.world.sound import (
    PITCH,
    SOFTEST,
    loudness,
    make_sound,
    pitch_of,
    save_wav,
    score_tones,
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


def test_random_tones_repeat_and_pass_their_score():
    torch.manual_seed(0)
    sounds, labels = tone_batch(60)
    torch.manual_seed(0)
    assert torch.equal(sounds, tone_batch(60)[0]) and sounds.shape == (60, 25_600)
    assert set(labels.tolist()) == {0, 1, 2}
    shapes = [SHAPES[label] for label in labels]
    result = score_tones(sounds.numpy(), shapes)
    assert result["pitch"] == 1 and result["clean"] > 0.97
    wrong = score_tones(sounds.numpy(), shapes[1:] + shapes[:1])
    assert wrong["pitch"] < 0.6 and wrong["clean"] < 0.7


def test_the_tone_score_catches_broken_sounds():
    torch.manual_seed(1)
    sounds, labels = tone_batch(30)
    sounds, shapes = sounds.numpy(), [SHAPES[label] for label in labels]
    noise = np.random.default_rng(0).normal(0, 0.3, sounds.shape)
    assert score_tones(0 * sounds, shapes) == {"pitch": 0, "clean": 0}
    assert score_tones(noise, shapes)["clean"] < 0.05
    assert score_tones(sounds + noise / 3, shapes)["clean"] < 0.6
    twice = np.repeat(sounds, 2, axis=1)[:, : sounds.shape[1]]  # the wrong sample rate
    assert score_tones(twice, shapes)["pitch"] < 0.05


def test_mixed_tones_contain_several_pitches():
    torch.manual_seed(0)
    sounds, _ = tone_batch(40, mixed=True)
    heard = {round(pitch_of(sound, sound_starts(sound)[0]), -2) for sound in sounds.numpy()}
    assert len(heard) == 3


def test_a_saved_sound_keeps_its_rate_and_its_numbers(tmp_path):
    sound = make_sound([hit(0.1)], BALL, 4000, RATE)
    save_wav(tmp_path / "ball.wav", sound, RATE)
    with wave.open(str(tmp_path / "ball.wav")) as file:
        assert file.getframerate() == RATE and file.getnframes() == 4000
        numbers = np.frombuffer(file.readframes(4000), "<i2") / 32767
    assert np.abs(numbers - sound).max() < 1e-4


def test_a_movie_keeps_picture_and_sound_together(tmp_path):
    clip = make_clip(1, ["sound"])
    save_movie(tmp_path / "movie.mp4", clip.frames.repeat(4, 1).repeat(4, 2), clip.audio)
    with av.open(str(tmp_path / "movie.mp4")) as file:
        frames = [frame.to_ndarray(format="rgb24") for frame in file.decode(video=0)]
    with av.open(str(tmp_path / "movie.mp4")) as file:
        parts = [part.to_ndarray()[0] for part in file.decode(audio=0) if part.pts >= 0]
        assert file.streams.audio[0].codec_context.sample_rate == RATE
    assert len(frames) == 16
    assert np.abs(frames[5][2::4, 2::4].astype(int) - clip.frames[5]).mean() < 6
    heard, true = sound_starts(np.concatenate(parts)), sound_starts(clip.audio)
    assert len(heard) == len(true) and np.abs(heard - true).max() < 0.01


def test_an_impact_at_the_end_of_a_frame_is_not_lost():
    """From wall to wall, your ball often needs a whole number of frames."""
    ball = [{"shape": "ball", "color": "white", "radius": 4.0}]
    moves = np.tile([2.0, 0.0], (20, 1))
    for start in (3.5, 5.5, 7.5):  # it reaches the wall at 27.5 after 12, 11, or 10 frames
        _, _, contacts = play(ball, [[start, 16.0]], np.zeros((0, 2)), 32, 20, moves)
        assert [(time, who) for time, who, _ in contacts] == [((27.5 - start) / 2, [0])]
