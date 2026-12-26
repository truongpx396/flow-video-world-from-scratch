"""The small run works on a processor alone, within 10 minutes (FR-027), and can be resumed."""

import json
import subprocess
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1]
COMMAND = [sys.executable, FOLDER / "summary.py", "--config", FOLDER / "configs/smoke.toml"]


def run(folder, *more):
    return subprocess.run(
        [*map(str, COMMAND), *more],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
    )


def test_smoke_run_measures_the_efficiency_and_can_be_resumed(tmp_path):
    first = run(tmp_path)
    assert first.returncode == 0, first.stderr
    assert "Expected time" in first.stdout and "scaling efficiency" in first.stdout
    folder = tmp_path / "runs" / "ch18"
    done = json.loads((folder / "trainings.json").read_text())
    assert list(done) == ["one", "two", "same-data"]
    metrics = json.loads((folder / "result.json").read_text())["metrics"]
    assert 0 < metrics["efficiency"] < 2 and metrics["two_talk_ms"] > 0

    (folder / "trainings.json").write_text(json.dumps({"one": done["one"]}))
    second = run(tmp_path, "--resume")
    assert second.returncode == 0, second.stderr
    again = json.loads((folder / "trainings.json").read_text())
    assert again["one"] == done["one"]  # finished trainings do not run again
    assert abs(again["two"]["error"] - done["two"]["error"]) < 1e-3
