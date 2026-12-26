# %% [markdown]
# # Chapter 15: solutions

# %%
import numpy as np
import torch

from flowworld.models.sound_autoencoder import Snake, SoundAutoencoder, train_sound_autoencoder
from flowworld.world.batches import tone_batch
from flowworld.world.render import SHAPES
from flowworld.world.sound import score_tones

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. 2 × 4 × 8 × 10 = 640 numbers become one token.
# 2. 48,000 / 640 = 75 tokens per second.
# 3. 640 numbers become 32 values, so there are 20 times fewer.
# 4. 75 / 24 = 3.125 tokens per frame. This is no whole number, and that is fine. The next chapter
#    counts positions in seconds, so tokens and frames need not fit together.

# %%
step = 2 * 4 * 8 * 10
print(f"{step} numbers per token, {48_000 // step} tokens per second")
print(f"{step // 32} times fewer, {48_000 / step / 24} tokens per frame")

# %% [markdown]
# ## Solution 2 (core)


# %%
def count_pitch(sound, rate):
    """Count the ways up through 0."""
    ways_up = (sound[:-1] < 0) & (sound[1:] >= 0)
    return ways_up.sum() * rate / len(sound)


time = np.arange(16_000) / 16_000
waves = {pitch: np.sin(2 * np.pi * pitch * time + 1) for pitch in (200, 440, 880)}
print("clean:", [round(count_pitch(wave, 16_000)) for wave in waves.values()])

noise = np.random.default_rng(0).normal(0, 0.3, 16_000)
noisy = {pitch: count_pitch(wave + noise, 16_000) for pitch, wave in waves.items()}
print("with noise, all are too high:", all(noisy[pitch] > 1.2 * pitch for pitch in noisy))

# %% [markdown]
# Near 0, a little noise makes the line go up and down several times, and we count each time. Low
# pitches suffer most, because they stay near 0 for longer. A
# spectrogram is much safer. It spreads the noise over all pitches, and the tone stays in one place.
#
# ## Solution 3 (stretch)


# %%
def with_silu(model):
    """Replace every `Snake` with a normal bend."""
    for part in (model.shrink, model.rebuild):
        for number, layer in enumerate(part):
            if isinstance(layer, Snake):
                part[number] = torch.nn.SiLU()
    return model


def clean_after(change, seed, steps=150):
    """Train an autoencoder, and score its rebuilt sounds."""
    torch.manual_seed(seed)
    model = change(SoundAutoencoder())
    train_sound_autoencoder(model, lambda: tone_batch(16, 0.4, mixed=True)[0], steps)
    torch.manual_seed(1)
    sounds, labels = tone_batch(24)
    with torch.no_grad():
        rebuilt = model.decode(model.encode(sounds)).numpy()
    return score_tones(rebuilt, [SHAPES[label] for label in labels])["clean"]


snake = [clean_after(lambda model: model, seed) for seed in range(3)]
silu = [clean_after(with_silu, seed) for seed in range(3)]
print("the sine wave helps:", np.mean(snake) > np.mean(silu) + 0.1)

# %% [markdown]
# Print both lists, too. `Snake` gives good tones with every seed. `SiLU` depends on luck: with some
# seeds the sound is rough, and with others it stays silent. After 300 steps, `SiLU` is sometimes as
# good as `Snake`, and sometimes still far behind. So `Snake` learns sounds faster, and it is more
# reliable. One seed alone could have fooled you.
