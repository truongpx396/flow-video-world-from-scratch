"""Optional: send our tones through the open Descript Audio Codec.

Run: uv run --group compare python chapters/ch15_sound/bonus/open_codec.py
It downloads about 300 MB once, and works on a processor alone. License: MIT.
"""

import sys

import numpy as np
import torch

from flowworld.core.reused import NotInstalled, load_reused
from flowworld.world.batches import tone_batch
from flowworld.world.render import SHAPES
from flowworld.world.sound import save_wav, score_tones


@torch.no_grad()
def main():
    """Shrink and rebuild six sounds, and score them."""
    try:
        model = load_reused("dac-16khz", "transformers", "DacModel")
    except NotInstalled as message:
        print(message, file=sys.stderr)
        return 1
    torch.manual_seed(0)
    sounds, labels = tone_batch(6)
    codes = model.encode(sounds[:, None]).audio_codes  # whole numbers [B, 12, tokens]
    rebuilt = model.decode(audio_codes=codes).audio_values.reshape(6, -1)[:, : sounds.shape[1]]
    print(f"sound {list(sounds.shape)} -> codes {list(codes.shape)}, from 0 to 1023")
    small, large = codes[0].numel() * 10, sounds[0].numel() * 16  # bits
    print(f"{large / small:.0f} times smaller as a file")
    scores = score_tones(rebuilt.numpy(), [SHAPES[label] for label in labels])
    print({name: round(value, 2) for name, value in scores.items()})
    save_wav("open_codec.wav", np.concatenate([sounds[0].numpy(), rebuilt[0].numpy()]))
    print("First the original, then the rebuilt sound. Saved as open_codec.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
