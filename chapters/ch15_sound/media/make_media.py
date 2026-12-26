"""Make all pictures and sounds of this chapter from its own code.

Run: python chapters/ch15_sound/media/make_media.py
"""

import sys
import wave
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

MEDIA = Path(__file__).resolve().parent
sys.path.insert(0, str(MEDIA.parents[2]))
from flowworld.core.device import pick_device  # noqa: E402
from flowworld.world.batches import tone_batch  # noqa: E402
from flowworld.world.sound import save_wav  # noqa: E402
from tools.diagrams import DATA, MODEL, NOISE, box_diagram  # noqa: E402
from tools.run_page import run_page  # noqa: E402

FIGURES = ("waveform", "spectrogram", "rebuilt", "new_sounds", "wrong_rate")


def overview():
    """The way of a sound through encoder, sound model, and decoder."""
    boxes = {
        "sound": (0, 1, "sound\n25,600 numbers", DATA),
        "encoder": (2.2, 1, "encoder", None),
        "tokens": (4.2, 1, "64 tokens\nof 8 values", DATA),
        "model": (6.3, 1, "sound model", MODEL),
        "noise": (6.3, -0.2, "noise", NOISE),
        "new": (8.4, 1, "64 new\ntokens", DATA),
        "decoder": (10.2, 1, "decoder", None),
        "result": (12.3, 1, "new sound\n25,600 numbers", DATA),
    }
    ways = [("sound", "encoder"), ("encoder", "tokens"), ("tokens", "model"), ("noise", "model")]
    ways += [("model", "new"), ("new", "decoder"), ("decoder", "result")]
    box_diagram(MEDIA / "overview.png", boxes, ways, size=(13, 2.6))


def listen():
    """An original sound and its rebuilt version, from the autoencoder of the laptop run."""
    from chapters.ch15_sound.summary import make_autoencoder

    device = pick_device()
    torch.manual_seed(0)
    model = make_autoencoder(3000, 8, device)
    torch.manual_seed(5)
    sounds = tone_batch(3, device=device)[0]
    with torch.no_grad():
        rebuilt = model.decode(model.encode(sounds))
    for name, sound in (("original", sounds), ("rebuilt", rebuilt)):
        save_wav(MEDIA / f"{name}.wav", sound.flatten().cpu().numpy())
    draw_sounds()


def draw_sounds():
    """The same two sound files as waveforms, for everyone who cannot hear them."""
    _, axes = plt.subplots(2, 1, figsize=(8, 2.8), sharex=True, sharey=True)
    for axis, name in zip(axes, ("original", "rebuilt"), strict=True):
        with wave.open(str(MEDIA / f"{name}.wav")) as file:
            sound = np.frombuffer(file.readframes(file.getnframes()), "<i2") / 32767
            axis.plot(np.arange(len(sound)) / file.getframerate(), sound, linewidth=0.5)
        axis.set_ylabel(name)
    axes[1].set_xlabel("seconds")
    plt.tight_layout()
    plt.savefig(MEDIA / "listen.png")


def main():
    names = iter(FIGURES)  # in the order of the page
    run_page(MEDIA.parent / "main.py", lambda f: f.savefig(MEDIA / f"{next(names)}.png"))
    overview()
    listen()


if __name__ == "__main__":
    main()
