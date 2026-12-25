"""Result files are the only source of numbers shown to learners (Principle VII)."""

import copy

import pytest

from flowworld.core.results import NOT_MEASURED, check_result, quote, read_result, write_result

GOOD = {
    "id": "ch05-laptop",
    "kind": "reference",
    "owner": "ch05",
    "command": "python chapters/ch05_video/summary.py",
    "settings_sha": "a" * 64,
    "git_commit": "b" * 40,
    "seeds": [0, 1, 2],
    "hardware": "Apple M4 Pro, 24 GB",
    "torch": "2.16.0",
    "date": "2026-12-25",
    "metrics": {"motion": {"low": 0.91, "high": 0.95, "unit": "0-1"}},
    "minutes": 12,
    "peak_memory_gb": 11.5,
    "cost_usd": 0,
}


def changed(**changes):
    return {**copy.deepcopy(GOOD), **changes}


def test_a_good_result_is_saved_and_read_back(tmp_path):
    write_result(GOOD, tmp_path)
    assert read_result("ch05-laptop", tmp_path) == GOOD


@pytest.mark.parametrize(
    "bad, problem",
    [
        (changed(seeds=[0, 1]), "3 seeds"),
        (changed(seeds=[0, 0, 0]), "3 seeds"),
        (changed(kind="guess"), "kind"),
        (changed(settings_sha="…"), "settings_sha"),
        (changed(git_commit="abc"), "git_commit"),
        (changed(date="yesterday"), "date"),
        (changed(metrics={}), "metrics"),
        (changed(metrics={"motion": {"low": 2, "high": 1, "unit": "0-1"}}), "motion"),
        (changed(metrics={"motion": 0.9}), "motion"),
        (changed(peak_memory_gb=16), "16 GB"),
        (changed(extra=1), "extra"),
        ({k: v for k, v in GOOD.items() if k != "hardware"}, "hardware"),
    ],
)
def test_bad_results_are_refused(bad, problem, tmp_path):
    assert any(problem in p for p in check_result(bad))
    with pytest.raises(ValueError):
        write_result(bad, tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_trial_may_use_one_seed():
    assert check_result(changed(kind="trial", seeds=[0])) == []


def test_quotes_are_ranges_or_say_not_yet_measured(tmp_path):
    write_result(GOOD, tmp_path)
    write_result(
        changed(id="same", metrics={"sync_ms": {"low": 80, "high": 80, "unit": "ms"}}), tmp_path
    )
    assert quote("ch05-laptop.motion", tmp_path) == "0.91 to 0.95"
    assert quote("same.sync_ms", tmp_path) == "80 ms"
    assert quote("ch05-laptop.minutes", tmp_path) == "12"
    assert quote("ch07-laptop.motion", tmp_path) == NOT_MEASURED
    assert quote("ch05-laptop.shape", tmp_path) == NOT_MEASURED
