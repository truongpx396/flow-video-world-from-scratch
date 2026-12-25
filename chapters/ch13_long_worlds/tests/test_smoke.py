"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, FOLDER / "summary.py", "--config", FOLDER / "configs/smoke.toml"]

STOP = """
import sys
sys.path.insert(0, {folder!r})
import summary
from flowworld.core.run import Run

steps = Run.steps

def few_steps(run, *parts):
    for step in steps(run, *parts):
        if step == {step}:
            run.config.run.max_hours = 0  # as if the time was over
        yield step

Run.steps = few_steps
sys.exit(summary.main(sys.argv[1:]))
"""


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


def test_smoke_run_compares_three_methods_and_repeats(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout.split("step 0")[0]
    folder = tmp_path / "runs" / "ch13"
    metrics = scores_of(folder)
    for name in ("true", "noisy", "own"):
        assert (folder / "samples" / f"{name}.gif").exists()
        ends = {f"{name}_{score}_at_the_end" for score in ("shape", "motion", "action")}
        assert set(metrics) >= {*ends, f"{name}_drift"}
    assert (folder / "samples" / "quality.png").exists()
    assert second.returncode == 0, second.stderr
    again = scores_of(tmp_path / "runs" / "ch13-2")
    assert again == pytest.approx(metrics, abs=1e-3)  # threads may change the last digits


@pytest.mark.parametrize("stop", ["base", "noisy"])
def test_a_stopped_run_continues(tmp_path, stop):
    """The run can stop while the base learns, or while one of the methods learns."""
    script = tmp_path / "stop.py"
    script.write_text(STOP.format(folder=str(FOLDER), step={"base": 5, "noisy": 50}[stop]))
    whole = run(tmp_path)
    (tmp_path / "part").mkdir()
    stopped = subprocess.run(
        [sys.executable, str(script), *map(str, COMMAND[2:]), "--device", "cpu"],
        cwd=tmp_path / "part", capture_output=True, text=True, encoding="utf-8", timeout=600,
    )  # fmt: skip
    assert "Time limit reached" in stopped.stdout, stopped.stderr
    resumed = run(tmp_path / "part", "--resume")
    assert whole.returncode == resumed.returncode == 0, whole.stderr + resumed.stderr
    results = [scores_of(folder / "runs" / "ch13") for folder in (tmp_path, tmp_path / "part")]
    assert results[0] == pytest.approx(results[1], abs=1e-3)
