"""Trainings are shared between cards, and only complete results are written."""

import json
import threading
import time

from flowworld.core.results import check_result
from tools import measure_cloud
from tools.measure_cloud import Job, collect, keep, make_jobs, train, work_through


def job(name, minutes):
    return Job(name, 0, [], minutes)


def test_two_cards_work_at_the_same_time():
    both = threading.Barrier(2, timeout=10)  # breaks if one card waits for the other
    seen = {}

    def do(one, card):
        both.wait()
        seen[one.chapter] = card

    jobs = [job(name, 1) for name in ("a", "b", "c", "d")]
    assert not work_through(jobs, ["0", "1"], do, time.monotonic() + 3600)
    assert set(seen) == {"a", "b", "c", "d"} and set(seen.values()) == {"0", "1"}


def test_a_training_that_does_not_fit_is_not_started():
    done = []
    jobs = [job("long", 90), job("short", 20)]
    late = work_through(
        jobs, ["0"], lambda one, _: done.append(one.chapter), time.monotonic() + 3600
    )
    assert done == ["short"] and [one.chapter for one in late] == ["long"]


def test_every_chapter_with_a_long_run_has_an_expected_time(tmp_path):
    chapters = [
        p.parent.parent.name[:4] for p in measure_cloud.ROOT.glob("chapters/*/configs/laptop.toml")
    ]
    known = set(measure_cloud.MINUTES) | {"ch08"}  # ch08 writes the efficiency ledger
    assert set(chapters) <= known
    jobs = make_jobs(["ch02", "trials"], "laptop", [0, 1], tmp_path)
    assert [one.name for one in jobs] == ["ch02-seed0", "ch02-seed1", "trials-seed0"]


def test_the_long_trials_are_known_and_need_no_three_seeds(tmp_path):
    names = list(measure_cloud.LONG_TRIALS)
    for name, one in zip(names, make_jobs(names, "laptop", [0, 1, 2], tmp_path), strict=True):
        assert one.chapter == name and one.minutes >= 200
        assert all((measure_cloud.ROOT / command[0]).exists() for command in one.commands)
    assert collect(names, "laptop", [0, 1, 2], tmp_path, "t4") == []


def test_a_trial_stops_at_the_first_command_that_fails(tmp_path, capsys):
    good, bad = ["-c", "print('made it')"], ["-c", "raise SystemExit(3)"]
    later = ["-c", "print('too late')"]
    one = Job("t10", 0, [good, bad, later], 1)
    train(one, "all", tmp_path / "out", tmp_path / "work", time.monotonic() + 60)
    printed = capsys.readouterr().out
    assert "made it" in printed and "too late" not in printed and "exit code 3" in printed


def test_only_a_chapter_with_all_seeds_gets_a_result(tmp_path, capsys):
    facts = {"device": "cuda", "torch": "2", "minutes": 1.0, "peak_memory_gb": 0.1}
    for name, seed in (("ch02", 0), ("ch02", 1), ("ch02", 2), ("ch03", 0)):
        folder = tmp_path / "runs" / f"{name}-seed{seed}"
        folder.mkdir(parents=True)
        one = {**facts, "seed": seed, "metrics": {"on_shape": 0.5 + seed / 10}}
        (folder / "result.json").write_text(json.dumps(one))
    assert collect(["ch02", "ch03"], "laptop", [0, 1, 2], tmp_path, "t4") == ["ch03"]
    result = json.loads((tmp_path / "results" / "ch02-t4.json").read_text())
    assert not check_result(result)
    assert result["metrics"]["on_shape"] == {"low": 0.5, "high": 0.7, "unit": "0-1"}
    assert "RESULT {" in capsys.readouterr().out


def test_data_is_not_kept(tmp_path):
    for name in ("result.json", "messy/a.mp4", "latents.safetensors", "samples/movie.gif"):
        path = tmp_path / "run" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    keep(tmp_path / "run", tmp_path / "out")
    kept = {p.name for p in (tmp_path / "out").rglob("*") if p.is_file()}
    assert kept == {"result.json", "movie.gif"}
