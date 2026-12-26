"""A correct model can learn one sound by heart. If it cannot, there is a bug."""

import torch

from flowworld.flow.paths import mix
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.sound_dit import SoundDiT
from flowworld.world.batches import tone_batch


def test_the_autoencoder_memorizes_one_sound():
    torch.manual_seed(0)
    sound, model = tone_batch(1, seconds=0.4)[0], SoundAutoencoder()
    train_sound_autoencoder(model, lambda: sound, steps=300)
    with torch.no_grad():
        miss = (model.decode(model.encode(sound)) - sound).square().sum() / sound.square().sum()
    assert miss < 0.1  # silence gives 1


def test_the_sound_model_memorizes_one_sound():
    torch.manual_seed(0)
    tokens, t = torch.randn(1, 64, 8).expand(8, -1, -1), torch.linspace(0.1, 0.8, 8)
    model = SoundDiT(width=96, depth=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 300))
        x_t, velocity = mix(tokens, torch.randn_like(tokens), t)
        loss = ((model(x_t, t) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.2  # it starts at 2
