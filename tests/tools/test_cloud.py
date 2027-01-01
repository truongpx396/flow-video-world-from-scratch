"""The cloud notebook keeps results, and continues them in another session."""

import ast
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tools import cloud

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "cloud_start.ipynb"

# Stands in for a trial: each session adds 5 minutes, and the run needs 10.
TRIAL = """
import json, os, pathlib, sys
folder = pathlib.Path(os.environ["TRIAL_RUNS"]) / "demo"
folder.mkdir(parents=True, exist_ok=True)
file = folder / "summary.json"
minutes = json.loads(file.read_text())["minutes"] + 5 if file.exists() else 5
print("words", sys.argv[1:])
(folder / "resume.pt").write_text(str(minutes))
facts = {"name": "demo", "minutes": minutes, "scores": {}, "finished": minutes >= 10}
file.write_text(json.dumps(facts))
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "trials").mkdir()
    (tmp_path / "trials" / "demo.py").write_text(TRIAL)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    monkeypatch.setattr(cloud, "JOBS", {"demo": ["trials/demo.py --minutes 10"]})
    return tmp_path


def save(folder, minutes, **more):
    folder.mkdir(parents=True, exist_ok=True)
    facts = {"name": folder.name, "minutes": minutes, "scores": {}, **more}
    (folder / "summary.json").write_text(json.dumps(facts))


def session(root, inputs="none"):
    return cloud.run("demo", python=sys.executable, store=root / "drive", inputs=root / inputs)


def test_a_job_continues_after_the_machine_is_gone(root, capsys):
    assert not session(root)
    assert "--resume" in capsys.readouterr().out
    cloud.shutil.rmtree(root / "runs")  # the next session starts on an empty machine
    assert session(root)
    assert (root / "drive" / "trials" / "demo" / "resume.pt").read_text() == "10"


def test_kaggle_continues_from_an_earlier_output(root):
    assert not session(root)
    cloud.shutil.rmtree(root / "runs")
    (root / "input" / "my-notebook").mkdir(parents=True)
    (root / "drive").rename(root / "input" / "my-notebook" / "flow-video-world")
    assert session(root, "input")


def test_a_failed_command_is_named_at_the_end(root, capsys):
    """The commands after it still run, so its own error is far above the last line."""
    (root / "trials" / "broken.py").write_text("raise SystemExit(3)")
    cloud.JOBS["demo"].insert(0, "trials/broken.py")
    assert not session(root)
    end = capsys.readouterr().out.split("FAILED")[1]
    assert "trials/broken.py" in end and "trials/demo.py" not in end


def test_results_are_saved_when_the_job_is_stopped(root, monkeypatch):
    def stopped(command, log, env):
        save(Path(env["TRIAL_RUNS"]) / "demo", 1)
        raise KeyboardInterrupt

    monkeypatch.setattr(cloud, "stream", stopped)
    with pytest.raises(KeyboardInterrupt):
        session(root)
    assert (root / "drive" / "trials" / "demo" / "summary.json").exists()


def test_the_longest_copy_wins_and_local_runs_stay(tmp_path):
    save(tmp_path / "a" / "one", 5)
    save(tmp_path / "b" / "one", 9)
    save(tmp_path / "a" / "two", 9)
    save(tmp_path / "runs" / "two", 1)
    cloud.restore([tmp_path / "a", tmp_path / "b"], tmp_path / "runs")
    minutes = {
        folder.name: facts["minutes"] for folder, facts in cloud.summaries(tmp_path / "runs")
    }
    assert minutes == {"one": 9, "two": 1}


def test_the_packed_file_has_no_models(tmp_path):
    save(tmp_path / "trials" / "t04", 5)
    (tmp_path / "trials" / "t04" / "model.pt").write_text("large")
    names = zipfile.ZipFile(cloud.pack(tmp_path)).namelist()
    assert names == ["trials/t04/summary.json"]


def test_no_graphics_card_gives_a_clear_message(monkeypatch):
    monkeypatch.setattr(cloud, "CHECK_GPU", "raise RuntimeError('no card')")
    with pytest.raises(SystemExit, match="T4 GPU"):
        cloud.find_python()


def test_preview_makes_a_moving_picture(tmp_path):
    np.save(tmp_path / "samples.npy", np.zeros((9, 4, 32, 32, 3), np.uint8))
    assert cloud.preview(tmp_path).read_bytes()[:3] == b"GIF"
    assert cloud.preview(tmp_path / "nothing") is None


def test_every_job_names_files_that_exist():
    for commands in cloud.JOBS.values():
        for command in commands:
            first = cloud.split(command)[0]
            assert first == "-m" or (ROOT / first).exists()
    assert cloud.split("-m pytest -m 'not network'")[-1] == "not network"


def test_the_notebook_is_clean_and_its_code_is_valid():
    book = json.loads(NOTEBOOK.read_text("utf-8"))
    cells = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
    for cell in cells:
        ast.parse("".join(cell["source"]))
        assert cell["outputs"] == [] and cell["execution_count"] is None
    text = "".join("".join(cell["source"]) for cell in book["cells"])
    assert all(f"| `{job}` |" in text for job in cloud.JOBS if job not in cloud.CHAPTERS)
    assert f"| `{min(cloud.CHAPTERS)}` to `{max(cloud.CHAPTERS)}` |" in text


def test_the_notebook_installs_the_newest_course():
    assert "--branch" not in NOTEBOOK.read_text("utf-8")


def test_our_programs_can_draw_on_colab(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    assert cloud.environment()["MPLBACKEND"] == "agg"


def test_a_chapter_runs_without_a_graphics_card_and_keeps_its_results(root, monkeypatch):
    job = "chapter 05"
    (root / "trials" / "demo.py").write_text(
        "import pathlib\n"
        "for name in ('ch05', 'ch06'):\n"
        "    folder = pathlib.Path('runs', name)\n"
        "    folder.mkdir(parents=True)\n"
        "    (folder / 'result.json').write_text('{}')\n"
    )
    monkeypatch.setattr(cloud, "JOBS", {job: ["trials/demo.py"]})
    monkeypatch.setattr(cloud, "CHECK_GPU", "raise RuntimeError('no card')")
    monkeypatch.setattr(cloud, "CHECK_ANY", "print('fine')")
    assert cloud.run(job, store=root / "drive", inputs=root / "none")
    saved = [path.parent.name for path in (root / "drive").rglob("result.json")]
    assert saved == ["ch05"]
