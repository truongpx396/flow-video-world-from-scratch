"""Optional: clean recordings of a real game, CoinRun, with the tools of this chapter.

Run: uv run python chapters/ch09_data/bonus/real_game.py
It needs the file data/coinrun_sample.npz. The data card explains how to get it.
"""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from flowworld.data.clean import clean_folder
from flowworld.data.read_video import save_video

SAMPLE = Path("data/coinrun_sample.npz")


def main():
    """Write the recordings as video files, some of them glued together, and clean them."""
    if not SAMPLE.exists():
        print(f"{SAMPLE} is missing. See data/cards/coinrun.md: How to get the sample.")
        return 1
    videos = np.load(SAMPLE, allow_pickle=False)["frames"]
    folder = Path(tempfile.mkdtemp())
    for i in range(0, len(videos) - 1, 2):  # each file holds two recordings, so it has one cut
        save_video(folder / f"game_{i:03}.mp4", np.concatenate(videos[i : i + 2]))
    clips, report = clean_folder(folder, length=16, size=64)
    reasons = Counter(line["reason"].split(" of ")[0] or "kept" for line in report)
    print(f"{len(videos) // 2} files, {len(clips)} clips kept")
    print(json.dumps(reasons, indent=2))
    print("Copies show the same place in the same level. Look at some of them in this folder:")
    print(folder)
    for line in [line for line in report if "copy" in line["reason"]][:5]:
        print(f"  {line['file']}, frame {line['first']}: {line['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
