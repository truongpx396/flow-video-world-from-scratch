# Generated from chapters/ch15_sound/main.py. Edit that file instead.
"""Library code explained in chapter 15."""

import torch
from torch import nn


def spectrogram(sound, window):
    """How strong is each pitch, in each piece? [B, S] becomes [B, pitches, pieces]."""
    soft = torch.hann_window(window, device=sound.device)  # each piece starts and ends softly
    return torch.stft(sound, window, window // 4, window=soft, normalized=True,
                      return_complex=True).abs()  # fmt: skip


class Snake(nn.Module):
    """A bend with a wave in it. Each channel learns its own `a`."""

    def __init__(self, channels):
        super().__init__()
        self.a = nn.Parameter(torch.ones(channels, 1))

    def forward(self, x):
        return x + torch.sin(self.a * x) ** 2 / self.a


class SoundAutoencoder(nn.Module):
    """Shrinks sound: [B, samples] becomes tokens [B, samples / 400, channels]."""

    def __init__(self, width=16, channels=8):
        super().__init__()
        w = width
        self.shrink = nn.Sequential(
            nn.Conv1d(1, w, 8, 4, 2), Snake(w), nn.Conv1d(w, 2 * w, 8, 4, 2), Snake(2 * w),
            nn.Conv1d(2 * w, 4 * w, 9, 5, 2), Snake(4 * w), nn.Conv1d(4 * w, 4 * w, 9, 5, 2),
            Snake(4 * w), nn.Conv1d(4 * w, channels, 3, padding=1),
        )  # fmt: skip
        grow = nn.ConvTranspose1d  # a convolution in reverse: one number becomes several
        self.rebuild = nn.Sequential(
            nn.Conv1d(channels, 4 * w, 3, padding=1), Snake(4 * w),
            grow(4 * w, 4 * w, 9, 5, 2), Snake(4 * w), grow(4 * w, 2 * w, 9, 5, 2), Snake(2 * w),
            grow(2 * w, w, 8, 4, 2), Snake(w), grow(w, w, 8, 4, 2), Snake(w),
            nn.Conv1d(w, 1, 7, padding=3),
        )  # fmt: skip
        self.register_buffer("middle", torch.zeros(channels, 1))  # as in chapter 07
        self.register_buffer("spread", torch.ones(channels, 1))

    def encode(self, sound):
        """Sound to tokens in a normal range."""
        latents = self.shrink(sound[:, None])
        return ((latents - self.middle) / self.spread).transpose(1, 2)

    def decode(self, tokens):
        """Tokens back to sound."""
        return self.rebuild(tokens.transpose(1, 2) * self.spread + self.middle)[:, 0]


WINDOWS = (64, 256, 1024)


def sound_distance(one, other):
    """How different are two sounds [B, S]? Returns the waveform part and the spectrogram part."""
    waves = (one - other).abs().mean()
    pitches = [(spectrogram(one, w) - spectrogram(other, w)).abs().mean() for w in WINDOWS]
    return waves, sum(pitches)


def sound_loss(model, sound, noise=0.05, size=1e-4):
    """How much is lost when we shrink a sound, add a little noise, and rebuild it."""
    latents = model.shrink(sound[:, None])
    rebuilt = model.rebuild(latents + noise * torch.randn_like(latents))[:, 0]
    waves, pitches = sound_distance(rebuilt, sound)
    return 5 * waves + pitches + size * latents.square().mean()


def train_sound_autoencoder(model, make_sounds, steps, lr=3e-3):
    """Train on fresh sounds [B, S]. Then measure the range of the tokens."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.8, 0.99))
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 5 * (1 - step / steps))
        loss = sound_loss(model, make_sounds())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        latents = model.shrink(make_sounds()[:, None])
    model.middle.copy_(latents.mean((0, 2))[:, None])
    model.spread.copy_(latents.std((0, 2))[:, None])
    return loss.item()
