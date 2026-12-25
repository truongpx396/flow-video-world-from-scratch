"""The efficiency ledger: complete entries, honest failures, and never two devices in one table."""

import copy

import pytest

from flowworld.core.results import LEDGER_FIELDS, check_result, read_ledger, write_result
from tools.build_reference import ledger

GOOD = {
    "id": "ledger-mps-baseline",
    "kind": "ledger",
    "owner": "ch08",
    "command": "flowworld ledger",
    "settings_sha": "a" * 64,
    "git_commit": "b" * 40,
    "seeds": [0],
    "hardware": "a made-up laptop",
    "torch": "2.16.0",
    "date": "2026-12-25",
    "metrics": {"seconds_per_step": {"low": 0.2, "high": 0.2, "unit": "s"}},
    "minutes": 5,
    "peak_memory_gb": 9,
    "cost_usd": 0,
    "technique": "Baseline",
    "chapter": "ch08",
    "baseline_id": "ledger-mps-baseline",
    "speed_ratio": 1.0,
    "memory_ratio": 1.0,
    "quality_change": 0.0,
    "helped": "depends",
}


def entry(name, device="mps", **changes):
    base = f"ledger-{device}-baseline"
    facts = {"id": f"ledger-{device}-{name}", "technique": name, "baseline_id": base}
    hardware = {"mps": "a made-up laptop", "cuda": "a made-up graphics card"}[device]
    return copy.deepcopy(GOOD) | facts | {"hardware": hardware} | changes


def save(folder, *entries):
    for item in entries:
        write_result(item, folder / "results")
    return folder


def test_a_good_entry_passes():
    assert check_result(GOOD) == []


@pytest.mark.parametrize("name", LEDGER_FIELDS)
def test_every_field_is_required(name):
    assert any(name in p for p in check_result({k: v for k, v in GOOD.items() if k != name}))


def test_other_results_may_not_have_ledger_fields():
    assert any("speed_ratio" in p for p in check_result(GOOD | {"kind": "trial"}))


def test_wrong_values_are_refused():
    assert any("helped" in p for p in check_result(GOOD | {"helped": "maybe"}))
    assert any("above 0" in p for p in check_result(GOOD | {"speed_ratio": 0}))


def test_techniques_that_did_not_help_stay_in_the_table(tmp_path):
    slow = entry("Slow idea", speed_ratio=0.8, helped="no", id="ledger-mps-slow")
    text = ledger(save(tmp_path, entry("baseline"), slow))
    assert "| Slow idea | 0.80 | 1.00 | +0.00 | no | 8 |" in text


def test_each_device_has_its_own_table(tmp_path):
    entries = [entry("baseline"), entry("a"), entry("baseline", "cuda"), entry("b", "cuda")]
    devices = read_ledger(save(tmp_path, *entries) / "results")
    assert {name: [e["technique"] for e in group] for name, group in devices.items()} == {
        "a made-up laptop": ["baseline", "a"],
        "a made-up graphics card": ["baseline", "b"],
    }
    assert ledger(tmp_path).count("## a made-up") == 2


def test_an_entry_is_never_compared_with_another_device(tmp_path):
    mixed = entry("a", baseline_id="ledger-cuda-baseline")
    with pytest.raises(ValueError, match="another device"):
        read_ledger(save(tmp_path, entry("baseline", "cuda"), mixed) / "results")


def test_a_missing_baseline_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="not measured"):
        read_ledger(save(tmp_path, entry("a")) / "results")


def test_without_measurements_the_page_says_so(tmp_path):
    assert "not yet measured" in ledger(tmp_path)
