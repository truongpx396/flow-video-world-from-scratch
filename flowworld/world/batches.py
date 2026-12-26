"""Batches of Practice World pictures and clips for training, and the way back to files."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from flowworld.core.config import WorldSettings
from flowworld.world.clip import Clip, make_clip
from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES
from flowworld.world.sound import SOFTEST, make_sound

LABELS = [f"{color} {shape}" for shape in SHAPES for color in COLORS]
TRAIN_SEEDS = 1_000_000  # training uses seeds from here on, so smaller seeds are always new


def label_of(clip: Clip) -> int:
    """The number of the clip's object in LABELS."""
    return LABELS.index(f"{clip.objects[0]['color']} {clip.objects[0]['shape']}")


def clip_batch(
    count: int, settings: WorldSettings | None = None, device="cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random training clips [B, T, C, H, W] from -1 to 1, and their labels [B].

    The random numbers come from PyTorch, so a resumed run continues with the same clips.
    """
    clips = random_clips(count, settings)
    labels = torch.tensor([label_of(clip) for clip in clips], device=device)
    return to_model(np.stack([clip.frames for clip in clips]), device), labels


def random_clips(count: int, settings: WorldSettings | None = None) -> list[Clip]:
    """Random training clips with everything that is true about them."""
    settings = settings or WorldSettings()
    seeds = torch.randint(TRAIN_SEEDS, 2**31, (count,)).tolist()
    return [make_clip(seed, settings.features, settings) for seed in seeds]


def caption_batch(
    count: int, settings: WorldSettings | None = None, device="cpu"
) -> tuple[torch.Tensor, list[str]]:
    """Random training clips [B, T, C, H, W] from -1 to 1, and their captions."""
    clips = random_clips(count, settings)
    frames = np.stack([clip.frames for clip in clips])
    return to_model(frames, device), [clip.caption for clip in clips]


def action_batch(
    count: int, settings: WorldSettings, device="cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random training clips [B, T, C, H, W] from -1 to 1, and their actions [B, T]."""
    clips = random_clips(count, settings)
    actions = torch.as_tensor(np.stack([clip.actions for clip in clips]), device=device)
    return to_model(np.stack([clip.frames for clip in clips]), device), actions


def tone_batch(
    count: int, seconds: float = 1.6, mixed: bool = False, rate: int = 16_000, device="cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random sounds [B, samples] with 1 to 3 impacts, and the number of the shape in SHAPES [B].

    With `mixed`, each impact has its own shapes, and two objects may meet. The label then tells
    only the shape of the first one.
    """
    sounds, labels = [], []
    for seed in torch.randint(2**31, (count,)).tolist():
        rng = np.random.default_rng(seed)
        kinds = rng.permutation(len(SHAPES)) if mixed else [rng.integers(len(SHAPES))]
        things, hits = [{"shape": SHAPES[kind]} for kind in kinds], []
        for _ in range(rng.integers(1, 4)):
            who = rng.permutation(len(things))[: rng.integers(1, 3)]
            start, speed = rng.uniform(0, seconds - 0.05), rng.uniform(SOFTEST, 4.5)
            hits.append({"time_s": start, "objects": who.tolist(), "speed": speed})
        sounds.append(make_sound(hits, things, round(seconds * rate), rate))
        labels.append(int(kinds[0]))
    return torch.as_tensor(np.stack(sounds), device=device), torch.tensor(labels, device=device)


def picture_batch(count: int, size: int = 32, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Random training pictures [B, C, H, W] from -1 to 1, and their labels [B]."""
    clips, labels = clip_batch(count, WorldSettings(size=size, frames=1), device)
    return clips[:, 0], labels


def to_model(frames: np.ndarray, device="cpu") -> torch.Tensor:
    """Turn frames [..., H, W, C] from 0 to 255 into numbers [..., C, H, W] from -1 to 1."""
    x = torch.as_tensor(frames, device=device).float() / 127.5 - 1
    return x.movedim(-1, -3)


def to_frames(x: torch.Tensor) -> np.ndarray:
    """The way back: whole numbers from 0 to 255, with the colors last."""
    x = x.detach().float().cpu().movedim(-3, -1)
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()


def grid(frames: np.ndarray, columns: int, scale: int = 3, gap: int = 1) -> np.ndarray:
    """Put pictures [N, H, W, C] or clips [N, T, H, W, C] into one large picture or clip."""
    frames = np.asarray(frames)
    around = [(0, 0)] * (frames.ndim - 3) + [(gap, gap), (gap, gap), (0, 0)]
    framed = np.pad(frames, around, constant_values=90)  # a thin gray frame around each one
    rows = [
        np.concatenate(list(framed[i : i + columns]), axis=-2)
        for i in range(0, len(framed) // columns * columns, columns)
    ]
    return np.concatenate(rows, axis=-3).repeat(scale, -3).repeat(scale, -2)


def save_gif(path: str | Path, clip: np.ndarray, fps: float = 10) -> None:
    """Save one clip [T, H, W, C] as an endless animation."""
    pictures = [Image.fromarray(frame) for frame in np.asarray(clip)]
    pictures[0].save(
        path, save_all=True, append_images=pictures[1:], duration=round(1000 / fps), loop=0
    )


def save_movie(path, clip: np.ndarray, sound: np.ndarray, fps: int = 10, rate=16_000) -> None:
    """Save a clip [T, H, W, C] with its sound as a movie (MP4). Height and width must be even."""
    with av.open(str(path), "w") as file:
        pictures = file.add_stream("libx264", rate=fps, options={"crf": "16"})
        coder = pictures.codec_context
        coder.height, coder.width, coder.pix_fmt = *clip.shape[1:3], "yuv420p"
        # The default search of this encoder never ends for some perfectly clean tones.
        tones = file.add_stream("aac", rate=rate, layout="mono", options={"aac_coder": "fast"})
        for frame in clip:
            picture = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")
            file.mux(pictures.encode(picture))
        numbers = np.clip(np.asarray(sound, dtype=np.float32), -1, 1)[None]
        for start in range(0, numbers.shape[1], 1024):  # AAC wants pieces of this length
            part = np.ascontiguousarray(numbers[:, start : start + 1024])
            audio = av.AudioFrame.from_ndarray(part, format="fltp", layout="mono")
            audio.sample_rate, audio.pts, audio.time_base = rate, start, Fraction(1, rate)
            file.mux(tones.encode(audio))
        for stream in (pictures, tones):
            file.mux(stream.encode())  # what is still waiting
