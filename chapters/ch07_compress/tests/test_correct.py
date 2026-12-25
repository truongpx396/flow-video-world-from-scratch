"""The autoencoder shrinks each frame alone, and its latents get a normal range."""

import pytest
import torch

from flowworld.models.frame_autoencoder import FrameAutoencoder, rebuild_loss, set_normal_range


@pytest.mark.parametrize("size", [32, 64])
@pytest.mark.parametrize("channels", [1, 4])
def test_shapes_there_and_back(size, channels):
    model = FrameAutoencoder(width=8, channels=channels)
    clips = torch.randn(2, 5, 3, size, size)
    latents = model.encode(clips)
    assert latents.shape == (2, 5, channels, size // 4, size // 4)
    assert model.decode(latents).shape == clips.shape
    assert torch.allclose(model.encode(clips[:, 0]), latents[:, 0], atol=1e-5)  # pictures work too


def test_each_frame_is_compressed_and_rebuilt_alone():
    model = FrameAutoencoder(width=8)
    torch.nn.init.normal_(model.rebuild[-1].weight)  # a new decoder answers black everywhere
    clips = torch.randn(1, 6, 3, 32, 32)
    changed = clips.clone()
    changed[:, 2] += 1
    before, after = model.encode(clips), model.encode(changed)
    assert (before != after).flatten(2).any(-1)[0].tolist() == [i == 2 for i in range(6)]
    difference = model.decode(before) != model.decode(after)
    assert difference.flatten(2).any(-1)[0].tolist() == [i == 2 for i in range(6)]


def test_a_new_decoder_starts_with_black_frames():
    assert (FrameAutoencoder(8).decode(torch.randn(2, 4, 8, 8)) == -1).all()


def test_the_normal_range_is_exact_and_changes_nothing_else():
    torch.manual_seed(0)
    model = FrameAutoencoder(width=8)
    torch.nn.init.normal_(model.rebuild[-1].weight)
    frames = 5 * torch.randn(8, 3, 32, 32) + 3
    before = model.decode(model.encode(frames))
    set_normal_range(model, frames)
    latents = model.encode(frames)
    assert torch.allclose(latents.mean((0, 2, 3)), torch.zeros(4), atol=1e-4)
    assert torch.allclose(latents.std((0, 2, 3)), torch.ones(4), atol=1e-4)
    assert torch.allclose(model.decode(latents), before, atol=1e-3)


def test_the_loss_of_a_perfect_autoencoder_is_only_the_price_of_the_size():
    class Perfect(torch.nn.Module):
        shrink = rebuild = staticmethod(lambda x: x)

    frames = torch.ones(2, 3, 8, 8)
    assert rebuild_loss(Perfect(), frames, noise=0, size=0.5).item() == pytest.approx(0.5)
