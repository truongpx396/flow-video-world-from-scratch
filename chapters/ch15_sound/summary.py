"""Generated from chapters/ch15_sound/main.py. Edit that file instead.

Run: python chapters/ch15_sound/summary.py --config chapters/ch15_sound/configs/smoke.toml
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.world.batches import tone_batch
from flowworld.world.render import SHAPES
from flowworld.world.sound import PITCH, make_sound, pitch_of, save_wav, score_tones, sound_starts

RATE = 16_000  # numbers per second


def show_sounds(sounds, names):
    """Draw one waveform below the other."""
    figure, axes = plt.subplots(len(sounds), 1, figsize=(9, 1.3 * len(sounds)), sharex=True, squeeze=False)
    for axis, sound, name in zip(axes[:, 0], sounds, names, strict=True):
        axis.plot(np.arange(len(sound)) / RATE, np.asarray(sound), linewidth=0.6)
        axis.set(ylim=(-1, 1), ylabel=name)
    axes[-1, 0].set_xlabel("seconds")
    plt.tight_layout()
    return figure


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


import torch
from torch import nn

from flowworld.models.conv_net import waves
from flowworld.models.dit import Block
from flowworld.models.video_dit import Turner


class SoundDiT(nn.Module):
    """A diffusion transformer that predicts the velocity of sound tokens [B, N, channels]."""

    def __init__(self, width=96, depth=4, heads=4, tokens=64, channels=8, labels=3):
        super().__init__()
        self.labels = labels  # this number itself means "no label"
        self.enter = nn.Linear(channels, width)
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.name = nn.Embedding(labels + 1, width)
        nn.init.normal_(self.name.weight, std=0.02)
        self.turn = Turner(torch.arange(tokens)[:, None], width // heads)  # positions in time
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def describe(self, t, label=None):
        """The condition [B, 1, D]: the flow time and the label."""
        if label is None:
            label = torch.full_like(t, self.labels, dtype=torch.long)
        return (self.clock(waves(t)) + self.name(label))[:, None]

    def forward(self, x_t, t, label=None):
        condition, x = self.describe(t, label), self.enter(x_t)
        for block in self.blocks:
            x = block(x, condition, self.turn)
        return self.leave(self.norm(x))


from flowworld.core.checkpoint import load_checkpoint, save_checkpoint
from flowworld.core.run import Run, guarded, parse_command
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.samplers import generate
from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.models.sound_dit import SoundDiT
from flowworld.train.loop import train


def make_autoencoder(steps, channels, device):
    """Train an autoencoder on short sounds, with all shapes mixed."""
    model = SoundAutoencoder(channels=channels).to(device)
    make = lambda: tone_batch(16, seconds=0.4, mixed=True, device=device)[0]  # noqa: E731
    train_sound_autoencoder(model, make, steps)
    return model


@torch.no_grad()
def score_rebuilt(model, device, count=48):
    """Shrink and rebuild new sounds, and score them."""
    generator_state = torch.get_rng_state()
    torch.manual_seed(0)
    sounds, labels = tone_batch(count, device=device)
    torch.set_rng_state(generator_state)
    rebuilt, gaps = model.decode(model.encode(sounds)).cpu().numpy(), []
    for sound, again in zip(sounds.cpu().numpy(), rebuilt, strict=True):
        found = sound_starts(again)
        gaps += [min(abs(found - start), default=0.5) for start in sound_starts(sound)]
    scores = score_tones(rebuilt, [SHAPES[label] for label in labels])
    moved = 1000 * float(np.minimum(gaps, 0.5).mean())
    return {f"rebuilt_{name}": value for name, value in scores.items()} | {"start_moves_ms": moved}


def prepare(run, config, device):
    """The trained autoencoder. After a pause, it comes from the run folder."""
    path = run.folder / "autoencoder.safetensors"
    if path.exists():
        autoencoder = SoundAutoencoder().to(device)
        autoencoder.load_state_dict(load_checkpoint(path)[0])
        return autoencoder
    print("Training the autoencoder ...", flush=True)
    autoencoder = make_autoencoder(config.train.steps // 10, 8, device)
    save_checkpoint(path, autoencoder.state_dict(), {"channels": 8}, run.data)
    return autoencoder


def save_sounds(run, name, sounds):
    """The first six sounds as one file, with their waveforms as a picture."""
    save_wav(run.samples / f"{name}.wav", np.concatenate(sounds[:6]), RATE)
    figure = show_sounds(sounds[:6], [SHAPES[k % 3] for k in range(6)])
    figure.savefig(run.samples / f"{name}.png")
    plt.close(figure)


def run_chapter(argv):
    """Train an autoencoder and a sound model, and score both."""
    config, device, resume = parse_command(argv)
    run = Run(config, "ch15", device=device, resume=resume, data="practice-world-1")
    size, seconds = config.model, config.world.frames / config.world.fps
    autoencoder, count = prepare(run, config, device), round(seconds * RATE) // 400
    model = SoundDiT(size.width, size.depth, size.heads, tokens=count).to(device)
    wishes = torch.arange(48, device=device) % 3
    noise = torch.randn(48, count, 8, generator=torch.Generator().manual_seed(0)).to(device)

    def make_loss():
        sounds, label = tone_batch(config.train.batch, seconds, device=device)
        with torch.no_grad():
            tokens = autoencoder.encode(sounds)
        return label_loss(model, tokens, label, config.flow.time_sampling)

    def draw():
        tokens = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
        with torch.no_grad():
            sounds = autoencoder.decode(tokens).cpu().numpy()
        return sounds, score_tones(sounds, [SHAPES[wish] for wish in wishes.tolist()])

    def show(step, loss):
        sounds, scores = draw()
        save_sounds(run, f"step_{step:06}", sounds)
        run.log(step, **scores)
        print(f"step {step}: loss {loss:.3f},", {k: round(v, 2) for k, v in scores.items()})

    train(run, model, make_loss, show)
    sounds, scores = draw()
    save_sounds(run, "sounds", sounds)
    scores |= score_rebuilt(autoencoder, device)
    for channels in (2, 8, 32):
        tried = make_autoencoder(config.train.steps // 10, channels, device)
        scores[f"clean_with_{channels}"] = score_rebuilt(tried, device)["rebuilt_clean"]
    run.finish(scores)
    print({name: round(value, 3) for name, value in scores.items()})
    print(f"Listen to the result: {run.samples / 'sounds.wav'}")


def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))


if __name__ == "__main__":
    raise SystemExit(main())
