"""A long run of a chapter goes on in another session, on another machine."""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tools import cloud, long_runs

ROOT = Path(__file__).resolve().parents[2]

# Stands in for a chapter: it uses the course's own `Run`, and dies after 3 of 6 steps.
CHAPTER = """
import os, sys
import torch
from flowworld.core.config import load_config
from flowworld.core.run import Run

config = load_config(sys.argv[1])
run = Run(config, "ch05", device="cpu", resume="--resume" in sys.argv)
model = torch.nn.Linear(2, 1)
steps = []
for step in run.steps(model, torch.optim.AdamW(model.parameters())):
    steps.append(step)
    run.log(step, loss=1.0)
    if step == 3 and "--resume" not in sys.argv:
        os._exit(9)
(run.samples / "movie.gif").write_text("picture")
run.finish({"first": float(steps[0]), "last": float(steps[-1])})
"""


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "chapter.py").write_text(CHAPTER)
    settings = "[run]\nseed = 0\n[train]\nsteps = 6\n[log]\nsave_every_minutes = 0\n"
    (tmp_path / "laptop.toml").write_text(settings)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    command = f"{tmp_path.as_posix()}/chapter.py {tmp_path.as_posix()}/laptop.toml"
    monkeypatch.setattr(cloud, "LONG", {"chapter 05 long": ("ch05", command)})
    environment = {**os.environ, "PYTHONPATH": str(ROOT)}
    monkeypatch.setattr(cloud, "environment", lambda **more: environment)
    return tmp_path


def session(root, inputs="none", **more):
    places = {"store": root / "drive", "inputs": root / inputs}
    return cloud.run("chapter 05 long", python=sys.executable, **places, **more)


def scores(root):
    return json.loads((root / "drive/long/ch05/result.json").read_text())["metrics"]


def test_a_long_run_continues_on_a_new_machine(root, capsys):
    assert not session(root)
    assert "FAILED" in capsys.readouterr().out
    shutil.rmtree(root / "runs")
    assert session(root)
    assert scores(root) == {"first": 3.0, "last": 5.0}  # step 3 was not saved, so it runs again
    lines = (root / "drive/long/ch05/log.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(6))


def test_a_finished_run_is_not_trained_again(root, capsys):
    assert not session(root)
    assert session(root)
    shutil.rmtree(root / "runs")
    (root / "chapter.py").write_text("raise SystemExit('must not start')")
    assert session(root)
    assert "already FINISHED" in capsys.readouterr().out


def test_a_damaged_save_costs_only_the_last_minutes(root):
    assert not session(root)
    saves = root / "drive/long/ch05/checkpoints"
    good = (saves / "save-1.zip").read_bytes()
    (saves / "save-2.zip").write_bytes(good[: len(good) // 2])  # the session ended during a copy
    shutil.rmtree(root / "runs")
    assert session(root)
    assert scores(root)["first"] == 3.0


def test_kaggle_takes_the_newest_of_its_inputs(root):
    for name in ("one", "two"):
        assert not session(root)
        (root / "input" / name).mkdir(parents=True)
        shutil.copytree(root / "drive", root / "input" / name / "flow-video-world")
        shutil.rmtree(root / "runs")
        shutil.rmtree(root / "drive")
    note = root / "input/two/flow-video-world/long/ch05/copied.json"
    (note.parent / "settings.json").write_text("{}")  # the older copy must not be used
    note.write_text('{"time": 1}')
    assert session(root, "input")
    assert scores(root)["first"] == 3.0


def test_the_job_pauses_when_the_session_is_over(root, capsys):
    (root / "chapter.py").write_text("import time\nprint('start', flush=True)\ntime.sleep(60)\n")
    assert not session(root, session_minutes=0.05)
    shown = capsys.readouterr().out
    assert "session is over" in shown and "FAILED" not in shown


def checkpoint(run, number):
    last = run / "checkpoints" / "last"
    last.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "training.safetensors"):
        (last / name).write_text(f"{name} {number}")
        os.utime(last / name, (number, number))


def test_two_files_are_overwritten_in_turns_and_nothing_is_deleted(tmp_path):
    run, target, known = tmp_path / "run", tmp_path / "drive", {}
    times = []
    for number in (1000, 1000, 2000, 3000):
        checkpoint(run, number)
        long_runs.keep_run(run, target, known)
        saves = [long_runs.read_save(target / "checkpoints" / name) for name in long_runs.SAVES]
        times.append([save and save[0] for save in saves])
    assert times == [[1000, None], [1000, None], [1000, 2000], [3000, 2000]]
    assert long_runs.bring_back([target], tmp_path / "new")
    text = (tmp_path / "new/checkpoints/last/model.safetensors").read_text()
    assert text == "model.safetensors 3000"


def test_a_copy_never_mixes_two_saves(tmp_path):
    """The training replaces its checkpoint all the time, while we read it."""
    last, stop = tmp_path / "last", threading.Event()

    def train():
        number = 0
        while not stop.is_set():
            number += 1
            new = tmp_path / "new"
            new.mkdir()
            for name in ("model", "training"):
                (new / name).write_text(str(number))
            if last.exists():
                os.replace(last, tmp_path / "old")
            os.replace(new, last)
            shutil.rmtree(tmp_path / "old", ignore_errors=True)
            stop.wait(0.002)

    trainer = threading.Thread(target=train)
    trainer.start()
    try:
        packed = [long_runs.pack_checkpoint(last, tries=20) for _ in range(20)]
    finally:
        stop.set()
        trainer.join()
    found = 0
    for save in filter(None, packed):
        (tmp_path / "save.zip").write_bytes(save[1])
        file = long_runs.read_save(tmp_path / "save.zip")[1]
        assert file.read("model") == file.read("training")
        found += 1
    assert found


def test_every_long_job_names_files_that_exist():
    assert set(cloud.LONG) == {f"chapter {number:02} long" for number in range(2, 22)}
    for _, command in cloud.LONG.values():
        files = [word for word in cloud.split(command) if word.endswith((".py", ".toml"))]
        assert all(Path(file).exists() for file in files)


def test_the_capstone_starts_in_this_way():
    command = cloud.split(cloud.LONG["chapter 21 long"][1])
    assert command[:5] == ["-m", "flowworld", "capstone", "--tier", "laptop"]
    help_text = subprocess.run(
        [sys.executable, *command[:3], "--help"], cwd=ROOT, capture_output=True, text=True
    ).stdout
    assert "--resume" in help_text and "laptop" in help_text
