"""Several runs become one honest result."""

from flowworld.core.results import check_result
from tools import measure

FACTS = {
    "id": "ch02-laptop",
    "owner": "ch02",
    "command": "python chapters/ch02_flow_points/summary.py",
    "settings_sha": "a" * 64,
    "git_commit": "b" * 40,
    "hardware": "a made-up machine",
}


def one_run(seed, score, minutes, memory):
    return {
        "seed": seed,
        "torch": "2.16.0",
        "minutes": minutes,
        "peak_memory_gb": memory,
        "metrics": {"on_shape": score, "sync_ms": 40 + seed},
    }


def test_shows_the_full_range_and_the_worst_time_and_memory():
    runs = [one_run(0, 0.95, 1.0, 9.0), one_run(1, 0.9, 1.5, 8.0), one_run(2, 0.97, 1.2, 9.5)]
    result = measure.combine(runs, **FACTS)
    assert check_result(result) == []
    assert result["seeds"] == [0, 1, 2]
    assert result["metrics"]["on_shape"] == {"low": 0.9, "high": 0.97, "unit": "0-1"}
    assert result["metrics"]["sync_ms"]["unit"] == "ms"
    assert (result["minutes"], result["peak_memory_gb"]) == (1.5, 9.5)


def test_a_very_short_run_does_not_take_zero_minutes():
    runs = [one_run(seed, 0.9, 0.02, 8.0) for seed in range(3)]
    assert measure.combine(runs, **FACTS)["minutes"] == 0.1


def test_laptop_measurement_does_not_start_on_a_full_computer(monkeypatch, capsys):
    monkeypatch.setattr(measure, "git", lambda *_: "")
    monkeypatch.setattr(measure, "memory_in_use_gb", lambda: 20.0)
    assert measure.main(["ch02", "laptop"]) == 2
    assert "Close some programs" in capsys.readouterr().out


def test_uncommitted_work_is_not_measured(monkeypatch, capsys):
    monkeypatch.setattr(measure, "git", lambda *_: " M file.py")
    assert measure.main(["ch02", "smoke"]) == 2
    assert "Commit" in capsys.readouterr().out
