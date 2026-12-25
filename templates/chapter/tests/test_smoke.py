"""The whole chapter runs on a processor alone, within 10 minutes (FR-027)."""

import json
import subprocess
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1]


def test_smoke_run(tmp_path):
    command = [sys.executable, str(FOLDER / "summary.py"), "--device", "cpu"]
    command += ["--config", str(FOLDER / "configs" / "smoke.toml")]
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    result = json.loads((tmp_path / "runs" / "chNN" / "result.json").read_text())
    assert result["metrics"]["score"] > 0.5
