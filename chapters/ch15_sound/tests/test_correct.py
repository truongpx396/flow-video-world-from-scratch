"""Shapes, the sample rate, and both parts of the loss, checked by hand."""

import math

import numpy as np
import pytest
import torch

from flowworld.models.sound_autoencoder import (
    Snake,
    SoundAutoencoder,
    sound_distance,
    spectrogram,
    train_sound_autoencoder,
)
from flowworld.models.sound_dit import SoundDiT
from flowworld.world.batches import tone_batch
from flowworld.world.sound import make_sound, pitch_of, sound_starts

RATE = 16_000


def sine(pitch, count=RATE, height=1.0):
    return height * torch.sin(2 * math.pi * pitch * torch.arange(count) / RATE)[None]


@pytest.mark.parametrize("frames", [1, 8, 16])
def test_one_frame_of_sound_becomes_four_tokens(frames):
    model, sound = SoundAutoencoder(width=8), torch.randn(2, frames * RATE // 10)
    tokens = model.encode(sound)
    assert tokens.shape == (2, 4 * frames, 8)
    assert model.decode(tokens).shape == sound.shape


def test_a_token_depends_only_on_the_sound_around_it():
    torch.manual_seed(0)
    model, sound = SoundAutoencoder(width=8), torch.randn(1, 6400)
    changed = sound.clone()
    changed[:, 3200:3600] += 1  # the sound of token 8
    differs = (model.encode(sound) != model.encode(changed)).any(-1)[0].nonzero().flatten()
    assert 8 in differs and differs.min() >= 6 and differs.max() <= 10


def test_snake_by_hand():
    layer = Snake(1)
    x = torch.tensor([[[0.0, math.pi / 2, math.pi]]])
    assert torch.allclose(layer(x), torch.tensor([[[0.0, math.pi / 2 + 1, math.pi]]]), atol=1e-6)


def test_the_waveform_part_by_hand():
    waves, _ = sound_distance(torch.full((1, 2048), 0.5), torch.zeros(1, 2048))
    assert waves.item() == pytest.approx(0.5)


def test_the_spectrogram_shows_the_pitch_and_the_strength():
    for pitch in (500, 1000, 3000):
        strength = spectrogram(sine(pitch), 1024)[0, :, 20]
        assert strength.argmax().item() * RATE / 1024 == pytest.approx(pitch, abs=8)
        # A sine of height 1 puts half of the sum of the window, 512, into its pitch.
        assert strength.max().item() == pytest.approx(256 / math.sqrt(1024), rel=0.01)
    half = spectrogram(sine(1000, height=0.5), 256)
    assert torch.allclose(half, spectrogram(sine(1000), 256) / 2, atol=1e-5)


def test_a_small_move_changes_the_waveform_part_but_not_the_spectrogram_part():
    tone = sine(1000)
    waves, pitches = sound_distance(tone, tone.roll(8, 1))  # exactly half a vibration
    silent_waves, silent_pitches = sound_distance(tone, 0 * tone)
    assert waves.item() == pytest.approx(2 * silent_waves.item(), rel=1e-3)
    assert pitches < 0.05 * silent_pitches


def test_the_normal_range_is_exact_and_changes_nothing_else():
    torch.manual_seed(0)
    model, sound = SoundAutoencoder(width=8), tone_batch(8, 0.4)[0]
    train_sound_autoencoder(model, lambda: sound, steps=2)
    tokens = model.encode(sound)
    assert torch.allclose(tokens.mean((0, 1)), torch.zeros(8), atol=1e-4)
    assert torch.allclose(tokens.std((0, 1)), torch.ones(8), atol=1e-4)
    direct = model.rebuild(model.shrink(sound[:, None]))[:, 0]
    assert torch.allclose(model.decode(tokens), direct, atol=1e-5)


def test_the_sound_model_starts_with_zeros_and_knows_time_and_label():
    model = SoundDiT(width=32, depth=2, heads=2)
    x, t = torch.randn(3, 64, 8), torch.rand(3)
    assert (model(x, t) == 0).all()
    for weights in model.parameters():
        torch.nn.init.normal_(weights, std=0.1)
    plain = model(x, t)
    assert plain.shape == x.shape
    assert not torch.allclose(plain, model(x, t + 0.1))
    assert not torch.allclose(plain, model(x, t, torch.tensor([0, 1, 2])))
    assert torch.allclose(plain, model(x, t, torch.full((3,), 3)))  # 3 means "no label"
    assert not torch.allclose(plain, model(x.flip(1), t).flip(1))  # the order in time matters


def test_the_wrong_rate_doubles_the_pitch():
    hits = [{"time_s": 0.2, "objects": [0], "speed": 4}]
    recorded = make_sound(hits, [{"shape": "ball"}], 8000, 8000)
    right = pitch_of(recorded, sound_starts(recorded, 8000)[0], 8000)
    wrong = pitch_of(recorded, sound_starts(recorded, RATE)[0], RATE)
    assert right == pytest.approx(880, rel=0.02) and wrong == pytest.approx(1760, rel=0.02)
    assert np.isclose(sound_starts(recorded, RATE)[0], 0.1, atol=0.002)
