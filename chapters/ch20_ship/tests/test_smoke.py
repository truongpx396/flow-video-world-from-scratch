"""The small run works on a processor alone, within 10 minutes (FR-027), and can be resumed."""

import json
import subprocess
import sys
from pathlib import Path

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


def test_smoke_run_measures_all_ways_and_can_be_resumed(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time: " in first.stdout.split("original:")[0]
    folder = tmp_path / "runs" / "ch20"
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    sizes = [metrics[f"{name}_mb"] for name in ("original", "8_bits", "4_bits_everywhere")]
    assert sizes[0] > 2 * sizes[1] > 2 * sizes[2]
    assert metrics["original_flicker"] == 0 < metrics["stream_first_ms"] < metrics["stream_last_ms"]

    second = run(tmp_path, "--resume")  # the training is done, so only the exam runs again
    assert second.returncode == 0, second.stderr
    again = json.loads((folder / "result.json").read_text())["metrics"]
    assert abs(again["original_shape"] - metrics["original_shape"]) < 1e-6
