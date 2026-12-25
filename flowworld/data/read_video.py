# Generated from chapters/ch09_data/main.py. Edit that file instead.
"""Library code explained in chapter 09."""

from pathlib import Path

import av
import numpy as np
from PIL import Image

ENDINGS = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def find_videos(folder):
    """All video files in a folder and its subfolders, always in the same order."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in ENDINGS)


def read_video(path, size=32, fps=10, square=True):
    """Frames uint8 [T, H, W, 3] at a steady speed. The shorter side gets `size` pixels."""
    frames, wanted = [], 0.0
    with av.open(str(path)) as file:
        for frame in file.decode(video=0):
            if frame.time is None or frame.time < wanted - 1e-4:
                continue  # this moment is not needed
            picture = frame.to_image()
            wide, high = picture.size
            side = min(wide, high)
            left, top = ((wide - side) // 2, (high - side) // 2) if square else (0, 0)
            box = (left, top, wide - left, high - top)
            shape = (size, size) if square else (wide * size // side, high * size // side)
            picture = np.asarray(picture.resize(shape, Image.Resampling.BOX, box=box))
            while frame.time >= wanted - 1e-4:  # a slow video repeats its frames
                frames.append(picture)
                wanted += 1 / fps
    if not frames:
        raise ValueError("the file has no frames")
    return np.stack(frames)


def save_video(path, frames, fps=10, quality=20):
    """Write frames [T, H, W, 3] to a file. A lower `quality` number means a better picture."""
    with av.open(str(path), "w") as file:
        stream = file.add_stream("libx264", rate=fps, options={"crf": str(quality)})
        coder = stream.codec_context
        coder.height, coder.width, coder.pix_fmt = *frames.shape[1:3], "yuv420p"
        for frame in frames:
            file.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        file.mux(stream.encode())  # the frames that are still waiting
