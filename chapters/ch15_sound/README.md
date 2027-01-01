<!-- Generated from main.py. Edit that file instead. -->

# Chapter 15: Make sound

**In one sentence:** We turn sound into numbers, shrink it with a small network, and train a flow model that makes new sounds.

**Everyday analogy:** A song on paper is only a row of signs, but a musician can turn it back into music. Our network learns to write such a paper, and also to play from it.

## What you will make

![Diagram: a sound goes through the encoder and becomes 64 sound tokens. A sound model works only on these tokens and starts from noise. The decoder turns them back into a sound](media/overview.png)

Listen first: here are [three sounds of our world](media/original.wav), and [the same sounds after shrinking and rebuilding](media/rebuilt.wav).
![Two long waveforms, one above the other. Both show the same short sounds at the same moments, and each sound fades away](media/listen.png)

## At a glance

| | |
|---|---|
| **Reading time** | about 25 minutes |
| **You will learn to** | read a waveform and a spectrogram, shrink sound, train a sound model, and measure its pitch |
| **You need** | the video model (chapter 05) and the frame autoencoder (chapter 07) |
| **You do not need** | to know music, or the chapters 11 to 14 |
| **Last checked** | 2026-12-27 |

| Run | What for | Minutes | Memory of the whole computer, in GB | Cost |
|---|---|---|---|---|
| `configs/smoke.toml` | shows that everything works | not yet measured | not yet measured | none |
| `configs/laptop.toml` | a good autoencoder and a good sound model | not yet measured | not yet measured | none |

**How to use this page.** Read it from top to bottom, and run each piece of code yourself. This command opens the page as a notebook in your browser:

```bash
uv run --with jupyterlab jupyter lab chapters/ch15_sound/main.ipynb
```

Click on a cell and press Shift + Enter to run it. Your output should look like the **Expected output** below it.

**The plan.** First we look at sound as numbers (1), and at the pitches inside it (2). Then we build a network that shrinks and rebuilds sound (3), and train it (4). A small flow model learns to make new sounds (5). At the end, we do the real run (6).

## 1. Sound is a row of numbers

**The idea.** Sound is air that moves back and forth. A microphone measures the place of the air many times per second. So a sound is only a long row of numbers from -1 to 1. Drawn as a line, it is called a **waveform**.

How many times per second? This number is the **sample rate**. We use 16,000. That is enough for our tones, and for clear speech. Music files usually have 44,100 or 48,000.

In our world, every impact makes a short tone. A ball sounds high, a triangle lower, and a square even lower. We count the vibrations per second, and the unit is called hertz. A faster impact is louder.

**By hand.** How many numbers do we need?

| What | Calculation | Numbers |
|---|---|---|
| one frame of our video | 16,000 / 10 | 1,600 |
| one clip with 16 frames | 16 × 1,600 | 25,600 |
| one vibration of the ball's tone, 880 hertz | 16,000 / 880 | about 18 |

```python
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
```

Let us make the sound of one ball that hits the wall twice, first fast and then slowly.

```python
hits = [{"time_s": 0.2, "objects": [0], "speed": 4}, {"time_s": 0.6, "objects": [0], "speed": 1}]
ball = make_sound(hits, [{"shape": "ball"}], samples=16_000, rate=RATE)
print("numbers:", ball.shape, "| the tones start at:", sound_starts(ball).round(2), "seconds")

figure, axes = plt.subplots(1, 2, figsize=(9, 2.2), sharey=True)
time = np.arange(len(ball)) / RATE
axes[0].plot(time, ball, linewidth=0.6)
axes[0].set(title="one second", xlabel="seconds", ylim=(-1, 1))
axes[1].plot(1000 * (time[3200:3280] - 0.2), ball[3200:3280], marker=".")
axes[1].set(title="the first 5 milliseconds of a tone", xlabel="milliseconds")
plt.tight_layout()
plt.show()
```

**Expected output:** `numbers: (16000,) | the tones start at: [0.2 0.6] seconds`

![Two charts. Left: one second of silence with two short sounds. The first one is loud, the second one softer, and both fade away. Right: the first 5 milliseconds of a tone, a smooth wave with a little more than 4 vibrations](media/waveform.png)

**How to listen.** A computer needs the numbers and the sample rate. `save_wav("ball.wav", ball, RATE)` writes a file that any player can open. In a notebook, you can also run `from IPython.display import Audio`, and then `Audio(ball, rate=RATE)`.

## 2. See the pitches

**The idea.** A waveform shows when something sounds, but we can hardly see how high it is. So we cut the sound into short pieces, and ask for each piece: how strong is each pitch? The answer is a picture, called a **spectrogram**. Time goes to the right, and pitch goes up.

The pieces are called windows. There is a price for their length, and no choice is perfect:

| Window | Lasts | Pitches must differ by at least |
|---|---|---|
| 64 numbers | 4 ms | 250 hertz |
| 1,024 numbers | 64 ms | about 16 hertz |

A short window knows **when**, and a long window knows **how high**. That is why we will use several of them.

```python
import torch
from torch import nn


def spectrogram(sound, window):
    """How strong is each pitch, in each piece? [B, S] becomes [B, pitches, pieces]."""
    soft = torch.hann_window(window, device=sound.device)  # each piece starts and ends softly
    return torch.stft(sound, window, window // 4, window=soft, normalized=True,
                      return_complex=True).abs()  # fmt: skip
```

Now we look at three tones, one for each shape. The sound starts with the ball, then come the triangle and the square.

```python
things = [{"shape": shape} for shape in PITCH]
hits = [{"time_s": 0.1 + 0.3 * k, "objects": [k], "speed": 4} for k in range(3)]
three = torch.tensor(make_sound(hits, things, 16_000, RATE))

figure, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for axis, window in zip(axes, (64, 1024), strict=True):
    strength = spectrogram(three[None], window)[0]
    axis.imshow(strength.sqrt(), origin="lower", aspect="auto", extent=(0, 1, 0, RATE / 2))
    axis.set(title=f"window: {window} numbers", xlabel="seconds", ylim=(0, 2500))
axes[0].set_ylabel("pitch, in hertz")
plt.tight_layout()
plt.show()

highest = spectrogram(three[None], 1024)[0].argmax(0) * RATE / 1024
print("strongest pitches:", [round(highest[int(62.5 * t)].item(), -1) for t in (0.15, 0.45, 0.75)])
```

**Expected output:** `strongest pitches: [880.0, 590.0, 390.0]`

![Two spectrograms of three tones. With a short window, the starts are sharp, but the pitch is a wide smear. With a long window, each tone is a thin line at its pitch, with a weaker line at twice the pitch, but the starts are blurred](media/spectrogram.png)

Each tone also has a weaker line at twice its pitch. This is an overtone. Real instruments have many of them, and they make a violin sound different from a flute.

## 3. A network that shrinks sound

**The idea.** One clip has 25,600 numbers of sound. That is far too much for a transformer. So we do the same as with frames in chapter 07: an encoder shrinks the sound, and a decoder rebuilds it. For sound, such a pair is often called a **codec**.

**By hand.** Our encoder has four layers. Each one takes steps of several numbers:

| Layer | Step | One result stands for |
|---|---|---|
| 1 | 4 | 4 numbers |
| 2 | 4 | 16 numbers |
| 3 | 5 | 80 numbers |
| 4 | 5 | 400 numbers, or 25 ms |

So one frame of 1,600 numbers gives 1,600 / 400 = **4 sound tokens**, and a clip gives 64. Each token has 8 values. That is 512 values instead of 25,600, or 50 times fewer.

**One part is new.** Our networks bend numbers with functions like `SiLU`. They are good at edges, but waves are hard for them. A sound goes up and down hundreds of times, always in the same way. So we put a sine wave into the network: x + sin²(a · x) / a. This is called **Snake**, because its line winds like a snake. The network learns the number `a`, which sets how tight the waves are.

```python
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
```

**The test.** We check the shapes, and we count the numbers.

```python
torch.manual_seed(0)
sounds, labels = tone_batch(6)
tokens = SoundAutoencoder().encode(sounds)
print("sound:", list(sounds.shape), "-> tokens:", list(tokens.shape))
print("back:", list(SoundAutoencoder().decode(tokens).shape))
print("times fewer numbers:", sounds.numel() // tokens.numel())
```

**Expected output:**

```text
sound: [6, 25600] -> tokens: [6, 64, 8]
back: [6, 25600]
times fewer numbers: 50
```

## 4. Train it: two ways to compare sounds

**The idea.** For frames, we compared every pixel. For sound, this is not enough. Take a tone, and move it by half a vibration. That is half a millisecond, and nobody can hear the difference. But now every hill lies on a valley. So a comparison of the waveforms says "completely wrong".

The spectrogram does not care about such a small move. But it forgets where exactly the hills are. So we use both together:

1. **Waveform:** the average distance between the numbers. It keeps the exact timing.
2. **Spectrogram:** the average distance between the strengths, for three window lengths. It keeps what we hear.

```python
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
```

**The test.** We compare a tone with itself, with silence, and with the same tone half a vibration later.

```python
long_tone = torch.sin(2 * torch.pi * 880 * torch.arange(16_000) / RATE)[None]
later = long_tone.roll(9, dims=1)  # 9 numbers are about half a vibration
for name, other in (("itself", long_tone), ("silence", 0 * long_tone), ("half a vibration later", later)):
    waves, pitches = sound_distance(long_tone, other)
    print(f"{name}: waveform {waves:.2f}, spectrogram {pitches:.2f}")
```

**Expected output:**

```text
itself: waveform 0.00, spectrogram 0.00
silence: waveform 0.64, spectrogram 0.23
half a vibration later: waveform 1.27, spectrogram 0.00
```

Look at the last two rows. For the waveform, the moved tone is twice as bad as silence. For the spectrogram, it is nearly perfect, as for your ears.

The training loop is the one of chapter 07. At the end, we measure the average and the spread of the tokens, so that `encode` gives a normal range.

```python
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
```

Now we train it. Short sounds of 0.4 seconds are enough, because the network looks at one small piece after the other. With `mixed=True`, all three shapes can sound in the same clip.

```python
def short_sounds():
    """16 fresh sounds of 0.4 seconds, with all shapes mixed."""
    return tone_batch(16, seconds=0.4, mixed=True)[0]


torch.manual_seed(0)
autoencoder = SoundAutoencoder()
train_sound_autoencoder(autoencoder, short_sounds, steps=500)

torch.manual_seed(1)
sounds, labels = tone_batch(24)
shapes = [SHAPES[label] for label in labels]
with torch.no_grad():
    rebuilt = autoencoder.decode(autoencoder.encode(sounds)).numpy()
scores = score_tones(rebuilt, shapes)
print("all pitches are right:", scores["pitch"] == 1)
print("the tones are clean:", scores["clean"] > 0.8)
show_sounds([sounds[0], rebuilt[0]], ["original", "rebuilt"])
plt.show()
```

**Expected output:**

```text
all pitches are right: True
the tones are clean: True
```

![Two waveforms that look almost the same: the original with short sounds that fade away, and the rebuilt one](media/rebuilt.png)

**Two scores for our tones.** `score_tones` knows the answer, because we know the shape:

- `pitch`: how many sounds have the right pitch?
- `clean`: how much of the sound is a tone that starts sharply and fades away? Noise gives 0.

**Listen, too.** A score can miss a soft hiss or a click that your ears find at once. Section 6 saves sound files for this.

**How many values per token?** The laptop run tries three sizes:

| Values per token | `clean` after rebuilding |
|---|---|
| 2 | not yet measured |
| 8 (our choice) | not yet measured |
| 32 | not yet measured |

**Try an open one (optional).** The [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) works for speech, music, and all other sounds. The file [bonus/open_codec.py](bonus/open_codec.py) sends our tones through it. It needs one extra package and a download of about 300 MB:

```bash
uv run --group compare python chapters/ch15_sound/bonus/open_codec.py
```

## 5. A model that makes sounds

**The idea.** A sound is now a row of 64 tokens. That is much easier than a video: there is only one direction, time. So we need only one kind of block, and every token looks at all others. The rest is what you know: flow times, a label, and rotary positions.

The label says which shape we want to hear.

```python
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
```

**The test.** One token holds only 25 ms. To make a tone that fades away smoothly, tokens must know about each other. So a change in token 10 should reach all others, before and after.

```python
torch.manual_seed(0)
small = SoundDiT(width=48, depth=2)
for weights in small.parameters():
    torch.nn.init.normal_(weights, std=0.1)  # a new model answers only zeros
x, t = torch.randn(1, 64, 8), torch.tensor([0.5])
changed = x.clone()
changed[:, 10] += 1
with torch.no_grad():
    differs = (small(x, t) - small(changed, t)).abs().amax(-1)[0] > 1e-6
print("velocity:", list(small(x, t).shape), "| tokens that notice the change:", differs.sum().item())
```

**Expected output:** `velocity: [1, 64, 8] | tokens that notice the change: 64`

Now we train it on the tokens of our autoencoder. The loss, the guidance, and the sampler are exactly those of chapter 03. They never asked if the data is a picture.

```python
from flowworld.flow.guidance import guided, label_loss
from flowworld.flow.samplers import generate


def sound_tokens(count):
    """Fresh sounds as tokens, and the shapes that made them."""
    sounds, labels = tone_batch(count)
    with torch.no_grad():
        return autoencoder.encode(sounds), labels


torch.manual_seed(0)
model, steps = SoundDiT(width=64, depth=3), 700
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(steps):
    optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 20, 3 * (1 - step / steps))
    loss = label_loss(model, *sound_tokens(16), "logit-normal")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

wishes = torch.arange(24) % 3
tokens = generate(guided(model, wishes, 2.0), torch.randn(24, 64, 8), steps=10)
with torch.no_grad():
    new_sounds = autoencoder.decode(tokens).numpy()
scores = score_tones(new_sounds, [SHAPES[wish] for wish in wishes])
print("the pitches follow our wishes:", scores["pitch"] > 0.7)
show_sounds(new_sounds[:3], SHAPES)
plt.show()
```

**Expected output:** `the pitches follow our wishes: True`

![Three new waveforms, for a ball, a square, and a triangle. Most of their short sounds start suddenly and fade away](media/new_sounds.png)

These sounds have never existed before. After such a short training, a few of them still start too softly. Each has its own number of impacts, at its own moments. But nothing tells the model **when** something hits a wall, because it sees no picture. That is the topic of the next chapter.

## 6. The real run

The run has two parts. It trains the autoencoder first, and then the sound model on fresh sounds. One helper is new: it measures how far the starts of the tones move when we shrink and rebuild a sound. In the next chapter, we want sound and picture to fit together, so every millisecond counts.

```python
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
```

`prepare` keeps the trained autoencoder in the run folder, so a stopped run can continue. `save_sounds` writes a sound file, and a picture of its waveforms.

```python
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
```

`run_chapter` follows the same steps as in chapter 07.

```python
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
```

<details>
<summary>What changed</summary>

**What changed** compared with `run_chapter` in chapter 07:

```diff
 def run_chapter(argv):
-    """Train an autoencoder, save latents, train on them, and score the result."""
+    """Train an autoencoder and a sound model, and score both."""
     config, device, resume = parse_command(argv)
-    run = Run(config, "ch07", device=device, resume=resume, data="practice-world-1")
-    autoencoder, cache = prepare(run, config, device)
-    model, pixel_model = make_models(config, device)
-    wishes = torch.arange(48, device=device) % len(LABELS)
-    shape = (48, *cache.latents.shape[1:])
-    noise = torch.randn(shape, generator=torch.Generator().manual_seed(0)).to(device)
+    run = Run(config, "ch15", device=device, resume=resume, data="practice-world-1")
+    size, seconds = config.model, config.world.frames / config.world.fps
+    autoencoder, count = prepare(run, config, device), round(seconds * RATE) // 400
+    model = SoundDiT(size.width, size.depth, size.heads, tokens=count).to(device)
+    wishes = torch.arange(48, device=device) % 3
+    noise = torch.randn(48, count, 8, generator=torch.Generator().manual_seed(0)).to(device)
 
     def make_loss():
-        latents, label = cache.batch(config.train.batch)
-        return label_loss(model, latents, label, config.flow.time_sampling)
+        sounds, label = tone_batch(config.train.batch, seconds, device=device)
+        with torch.no_grad():
+            tokens = autoencoder.encode(sounds)
+        return label_loss(model, tokens, label, config.flow.time_sampling)
 
     def draw():
-        latents = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
+        tokens = generate(guided(model, wishes, config.flow.guidance), noise, config.flow.steps)
         with torch.no_grad():
-            return to_frames(autoencoder.decode(latents))
+            sounds = autoencoder.decode(tokens).cpu().numpy()
+        return sounds, score_tones(sounds, [SHAPES[wish] for wish in wishes.tolist()])
 
     def show(step, loss):
-        clips = draw()
-        save_gif(run.samples / f"step_{step:06}.gif", grid(clips[:12], 4, scale=2))
-        scores = score_asked(clips, wishes.cpu())
+        sounds, scores = draw()
+        save_sounds(run, f"step_{step:06}", sounds)
         run.log(step, **scores)
     train(run, model, make_loss, show)
-    clips = draw()
-    save_gif(run.samples / "movie.gif", grid(clips[:12], 4, scale=2))
-    scores = score_asked(clips, wishes.cpu()) | score_rebuilt(autoencoder, config.world, device)
-    scores |= compare_sizes(config, device)
-    pixels = clip_batch(4, config.world, device)[0]
-    scores["pixels_step_time"] = pixels_step_time(model, pixel_model, cache.batch(4)[0], pixels)
+    sounds, scores = draw()
+    save_sounds(run, "sounds", sounds)
+    scores |= score_rebuilt(autoencoder, device)
+    for channels in (2, 8, 32):
+        tried = make_autoencoder(config.train.steps // 10, channels, device)
+        scores[f"clean_with_{channels}"] = score_rebuilt(tried, device)["rebuilt_clean"]
     run.finish(scores)
     print({name: round(value, 3) for name, value in scores.items()})
-    print(f"Watch the result: {run.samples / 'movie.gif'}")
+    print(f"Listen to the result: {run.samples / 'sounds.wav'}")
```

</details>

Only the start of the program is missing.

```python
def main(argv=None):
    """Run the chapter from the command line."""
    return guarded(lambda: run_chapter(argv))
```

Try it in a terminal, from the project folder:

```bash
uv run python chapters/ch15_sound/summary.py --config chapters/ch15_sound/configs/smoke.toml
```

The quick run trains for only a few steps. So its sounds are nearly silent. That is normal. This run only shows that everything works.

Then start the real run, with the charger plugged in:

```bash
uv run python chapters/ch15_sound/summary.py --config chapters/ch15_sound/configs/laptop.toml
```

These are its measured scores, as the lowest and highest of 3 seeds. The first column shows the limit that the autoencoder sets:

| Score | Rebuilt sounds | Our sound model |
|---|---|---|
| `pitch` | not yet measured | not yet measured |
| `clean` | not yet measured | not yet measured |

After rebuilding, a tone starts not yet measured ms away from its true moment, on average.

## Break it on purpose

Somebody gives you a folder with sounds. They were recorded with 8,000 numbers per second, but nobody told you. You read them like all others, with 16,000.

**Predict first.** A ball should sound at 880 hertz. What will you hear? And will the loss of a model that learns from these sounds tell you?

```python
hits = [{"time_s": 0.2, "objects": [0], "speed": 4}]
recorded = make_sound(hits, [{"shape": "ball"}], samples=8_000, rate=8_000)  # one second

start = sound_starts(recorded, rate=RATE)[0]  # the bug: these numbers have another rate
print("the sound seems to last", len(recorded) / RATE, "seconds")
print("the ball seems to sound at", round(pitch_of(recorded, start, RATE), -1), "hertz")
show_sounds([make_sound(hits, [{"shape": "ball"}], 16_000, RATE), recorded], ["right", "wrong rate"])
plt.show()
```

**Expected output:**

```text
the sound seems to last 0.5 seconds
the ball seems to sound at 1760.0 hertz
```

![Two waveforms. The upper one is right: the tone starts at 0.2 seconds. In the lower one, with the wrong rate, the whole sound lasts only half as long, and the tone starts at 0.1 seconds](media/wrong_rate.png)

**Everything is twice as fast, and twice as high.** The numbers themselves are fine. Only their meaning is wrong. A model learns these sounds just as well, so its loss looks normal. It will make perfect tones with the wrong pitch, and in a video, every sound comes too early.

**How to detect it:** measure what you know. How long should the sound be? What pitch should it have? And listen to a few files before you train.

**How to fix it:** keep the sample rate together with the numbers. If it is not yours, calculate the numbers in between:

```python
def change_rate(sound, old, new):
    """The same sound with another number of samples per second."""
    count = round(len(sound) * new / old)
    return np.interp(np.arange(count) / new, np.arange(len(sound)) / old, sound)


repaired = change_rate(recorded, 8_000, RATE)
start = sound_starts(repaired)[0]
print("now it lasts", len(repaired) / RATE, "second, at", round(pitch_of(repaired, start), -1), "hertz")
```

**Expected output:** `now it lasts 1.0 second, at 880.0 hertz`

This simple way draws straight lines between the numbers. It is good enough when we go up. To go **down**, for example from 48,000 to 16,000, first remove all pitches above half of the new rate. Otherwise they come back as wrong, lower tones. Sound libraries do this for you.

## Common problems

| What you see | Why | What to do |
|---|---|---|
| All sounds are too high and too short | The wrong sample rate | Read the rate from the file, and change it if needed |
| The rebuilt sound is silent | Silence is a good first guess, because most of the clip is silent | Train longer, use `Snake`, and check that the spectrogram part is in the loss |
| The pitch is right, but it sounds rough | Too little training, or too few values per token | Train longer, or use more values per token |
| A loud click at the start or the end | Numbers outside of -1 to 1 were cut off, or the sound does not start at 0 | Look at the waveform, and make the sound a little softer |
| The loss of the sound model stays high | Some of the remaining loss is normal, as for videos | Judge with `pitch`, `clean`, and your ears |

## In real models

The [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) has the same parts as ours. Look at the classes `Encoder` and `Decoder` in its file [dac.py](https://github.com/descriptinc/descript-audio-codec/blob/main/dac/model/dac.py).

- **The same:** convolutions with growing steps, and the same `Snake` with a sine wave. Its version for 16,000 numbers per second joins 320 of them in one token.
- **Different:** it turns each token into 12 whole numbers from a list, like words from a dictionary. So the sound becomes a very small file. It also learns with a second network that tries to tell real sounds from rebuilt ones. That removes the last bit of noise.

## Scale-up path

- **10 times larger:** real sounds instead of tones. Then the autoencoder needs hours of many kinds of sound, and a judge network as in the Descript Audio Codec.
- **100 times larger:** two channels for left and right, and 48,000 numbers per second. Most teams do not train this part themselves. They take an open codec, and check its license first.

## Recap

- Sound is a row of numbers. They mean something only together with the sample rate.
- A spectrogram shows how strong each pitch is. Short windows know when, and long windows know how high.
- A sound autoencoder needs two comparisons: the waveform for the timing, and the spectrogram for what we hear.
- With a sine wave inside, a network learns sounds faster and more reliably.
- Once sound is a row of tokens, the flow model from the first chapters makes new sounds.

## Check yourself

Think of your answer first, then open the solution.

**Question 1.** A clip has 24 frames, at 10 frames per second. The sound has 16,000 numbers per second, and 400 of them become one token. How many sound tokens are there?

- A. 24
- B. 96
- C. 38,400

<details>
<summary>Show the answer</summary>

**B.** 24 frames last 2.4 seconds. That is 38,400 numbers, and 38,400 / 400 = 96. So each frame has 4 sound tokens.

</details>

**Question 2.** Two sounds are the same, but one starts half a millisecond later. What do the two parts of our loss say?

- A. Both say that the sounds are nearly the same
- B. The waveform part is large, and the spectrogram part is small
- C. The waveform part is small, and the spectrogram part is large

<details>
<summary>Show the answer</summary>

**B.** In the waveform, hills now meet valleys. The spectrogram only asks how strong each pitch is, and that has hardly changed.

</details>

**Question 3.** You want to see exactly when a click happens. Which window do you choose for the spectrogram?

- A. A short one
- B. A long one
- C. The window does not matter

<details>
<summary>Show the answer</summary>

**A.** A short window knows when, and a long window knows how high.

</details>

**Question 4.** Your model makes perfect tones, but all of them are twice as high as they should be. The loss is low. What do you check first?

- A. The learning rate
- B. The sample rate of the training sounds
- C. The number of values per token

<details>
<summary>Show the answer</summary>

**B.** The model has learned its data well. But the data were read with the wrong rate, so they were already too high.

</details>

## Exercises

Open [exercises.py](exercises.py). There is an easy one, a core one, and a stretch one. Worked answers are in [solutions.py](solutions.py).

## Further reading

- [Joint audio and video](../../docs/resources.md#9-joint-audio-and-video): papers and code for sound, and for sound with video.
- [License traps](../../docs/resources.md#15-license-traps): read this before you take an open codec.
- [Efficiency](../../docs/resources.md#11-efficiency-train-and-sample-faster): what else makes training cheaper.

## Feedback

Was something hard to understand? Tell us on the [feedback page](../../docs/feedback.md). Your answer helps the next learner.
