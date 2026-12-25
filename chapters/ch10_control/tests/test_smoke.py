"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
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


def test_smoke_run_makes_samples_and_scores_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch10"
    for name in ("movie.gif", "from_pictures.gif", "prompts.txt"):
        assert (folder / "samples" / name).exists()
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    names = {"prompt", "prompt_of_another_clip", "prompt_without_guidance", "prompt_with_picture"}
    assert set(metrics) >= names
    assert second.returncode == 0, second.stderr
    again = json.loads((tmp_path / "runs" / "ch10-2" / "result.json").read_text())["metrics"]
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


def test_a_stopped_run_continues(tmp_path):
    whole = run(tmp_path)
    assert whole.returncode == 0, whole.stderr
    (tmp_path / "part").mkdir()
    stopped = run(tmp_path / "part", "run.max_hours=0")  # stops after the first step
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert resumed.returncode == 0, resumed.stderr
    results = [json.loads((d / "runs/ch10/result.json").read_text())["metrics"]
               for d in (tmp_path, tmp_path / "part")]  # fmt: skip
    assert results[0] == pytest.approx(results[1], abs=1e-3)
