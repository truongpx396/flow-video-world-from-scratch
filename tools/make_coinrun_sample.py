"""Turn a small part of the CoinRun dataset into one file that needs only NumPy (T090).

For maintainers. Learners get the finished file. See data/cards/coinrun.md for license and credits.

    uv run --with array-record==0.10.0 python tools/make_coinrun_sample.py \\
        DOWNLOADED.array_record data/coinrun_sample.npz --clips 64 --frames 32

The recordings are stored as Python pickles. A pickle can run any code when it is opened, so this
tool opens them with a reader that accepts nothing but plain numbers, bytes, and arrays.
"""

import argparse
import hashlib
import io
import pickle
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

SIZE = 64
CAPTION = "a small figure runs and jumps through a colorful level"
HARMLESS = {
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class CarefulReader(pickle.Unpickler):
    """Opens a pickle, but refuses everything that is not a plain value or array."""

    def find_class(self, module, name):
        if (module, name) not in HARMLESS:
            raise pickle.UnpicklingError(f"refused: the file wants to use {module}.{name}")
        return super().find_class(module, name)


def read_episode(record: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Frames uint8 [T, 64, 64, 3] and actions [T] of one recording."""
    episode = CarefulReader(io.BytesIO(record)).load()
    frames = np.frombuffer(episode["raw_video"], dtype=np.uint8)
    frames = frames.reshape(episode["sequence_length"], SIZE, SIZE, 3)
    actions = np.asarray(episode["actions"]).reshape(-1)
    if len(actions) != len(frames) or not 0 <= actions.min() <= actions.max() < 15:
        raise ValueError("the actions do not fit the frames")
    return frames, actions.astype(np.int64)


def cut_clips(records: Iterable[bytes], clips: int, frames: int) -> dict[str, np.ndarray]:
    """One clip from the middle of each recording that is long enough."""
    videos, actions = [], []
    for record in records:
        video, action = read_episode(record)
        start = (len(video) - frames) // 2
        if start >= 0:
            videos.append(video[start : start + frames])
            actions.append(action[start : start + frames])
        if len(videos) == clips:
            return {"frames": np.stack(videos), "actions": np.stack(actions)}
    raise ValueError(f"found only {len(videos)} recordings with {frames} frames")


def read_records(path: Path) -> Iterator[bytes]:
    """All recordings in one ArrayRecord file."""
    from array_record.python.array_record_module import ArrayRecordReader

    reader = ArrayRecordReader(str(path))
    for number in range(reader.num_records()):
        yield reader.read([number])[0]
    reader.close()


def save_sample(path: Path, sample: dict[str, np.ndarray], source: str) -> None:
    """Write one file that `numpy.load(path, allow_pickle=False)` can read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **sample, caption=np.array(CAPTION), source=np.array(source))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the small CoinRun sample.")
    parser.add_argument("source", type=Path, help="one downloaded .array_record file")
    parser.add_argument("target", type=Path, help="the .npz file to write")
    parser.add_argument("--clips", type=int, default=64)
    parser.add_argument("--frames", type=int, default=32)
    args = parser.parse_args(argv)
    sample = cut_clips(read_records(args.source), args.clips, args.frames)
    save_sample(args.target, sample, f"p-doom/coinrun-dataset, {args.source.name}, CC0-1.0")
    content = args.target.read_bytes()
    print(f"wrote {args.target}: {list(sample['frames'].shape)}, {len(content)} bytes")
    print(f"sha256 = {hashlib.sha256(content).hexdigest()}")
    print("Next: the owner looks at the clips, publishes the file, and adds it to the manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
