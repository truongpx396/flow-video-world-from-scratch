"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, FOLDER / "summary.py", "--config", FOLDER / "configs/smoke.toml"]


def run(folder, *more):
    return subprocess.run(
        [*map(str, COMMAND), "--device", "cpu", *more],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )


def scores_of(folder):
    return json.loads((folder / "result.json").read_text())["metrics"]


def test_smoke_run_makes_sounds_and_scores_and_repeats(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch15"
    with wave.open(str(folder / "samples" / "sounds.wav")) as sound:
        assert sound.getframerate() == 16_000 and sound.getnframes() == 6 * 12_800
    assert (folder / "samples" / "sounds.png").exists()
    metrics = scores_of(folder)
    names = {"pitch", "clean", "rebuilt_pitch", "rebuilt_clean", "start_moves_ms"}
    assert set(metrics) >= names | {"clean_with_2", "clean_with_8", "clean_with_32"}

    (tmp_path / "part").mkdir()
    stopped = run(tmp_path / "part", "run.max_hours=0")  # stops after the first step
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    again = scores_of(tmp_path / "part" / "runs" / "ch15")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits
