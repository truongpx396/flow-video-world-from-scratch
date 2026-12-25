"""Saved latents are the same as fresh ones, and belong to one autoencoder only."""

import pytest
import torch

from flowworld.core.config import WorldSettings
from flowworld.data.latent_cache import LatentCache, fingerprint, save_latents
from flowworld.models.frame_autoencoder import FrameAutoencoder
from flowworld.world.batches import clip_batch


def test_saved_latents_equal_fresh_ones(tmp_path):
    torch.manual_seed(0)
    model, batches = FrameAutoencoder(width=8), []

    def make_batch():
        batches.append(clip_batch(4, WorldSettings(frames=3)))
        return batches[-1]

    save_latents(tmp_path / "cache.safetensors", model, make_batch, count=10, data="test")
    cache = LatentCache(tmp_path / "cache.safetensors", model)
    clips, labels = (torch.cat(parts)[:10] for parts in zip(*batches, strict=True))
    assert cache.latents.shape == (10, 3, 4, 8, 8)
    with torch.no_grad():
        assert torch.allclose(cache.latents.float(), model.encode(clips), atol=1e-2)
    assert torch.equal(cache.labels, labels)


def test_a_batch_keeps_latents_and_labels_together(tmp_path):
    model = FrameAutoencoder(width=8)
    path = tmp_path / "cache.safetensors"
    save_latents(path, model, lambda: clip_batch(8, WorldSettings(frames=2)), 8, "test")
    cache = LatentCache(path, model)
    latents, labels = cache.batch(20)
    assert latents.shape == (20, 2, 4, 8, 8) and latents.dtype == torch.float32
    for one, label in zip(latents, labels, strict=True):
        match = (cache.latents.float() == one).flatten(1).all(1)
        assert label in cache.labels[match]


def test_latents_of_another_autoencoder_are_refused(tmp_path):
    model = FrameAutoencoder(width=8)
    path = tmp_path / "cache.safetensors"
    save_latents(path, model, lambda: clip_batch(2, WorldSettings(frames=2)), 2, "test")
    with torch.no_grad():
        model.spread[0] += 0.001  # even the smallest change counts
    with pytest.raises(ValueError, match="another autoencoder"):
        LatentCache(path, model)


def test_the_fingerprint_is_the_same_for_equal_weights():
    a, b = FrameAutoencoder(width=8), FrameAutoencoder(width=8)
    assert fingerprint(a) != fingerprint(b)
    b.load_state_dict(a.state_dict())
    assert fingerprint(a) == fingerprint(b)
