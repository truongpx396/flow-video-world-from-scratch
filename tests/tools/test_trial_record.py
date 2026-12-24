"""Trial records say what was asked, and which numbers count as a pass, before the run."""

import pytest

from tools.records import ROOT, check_trial, read_toml

GOOD = {
    "question": "Can the laptop train it?",
    "pass_bar": {"motion": {"min": 0.9}, "minutes": {"max": 600}},
    "fallback": "Fewer frames",
    "blocks": ["slice 1"],
    "outcome": "open",
    "result": "",
}


def test_a_good_record_passes():
    assert check_trial(GOOD) == []
    early = {"early": {"action": {"min": 0.5}}, "full": {"action": {"min": 0.9}}}
    assert check_trial({**GOOD, "pass_bar": early}) == []


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"question": ""}, "question"),
        ({"pass_bar": {}}, "pass_bar"),
        ({"pass_bar": {"motion": "good"}}, "motion"),
        ({"pass_bar": {"motion": {"about": 1}}}, "motion"),
        ({"fallback": ""}, "fallback"),
        ({"blocks": []}, "blocks"),
        ({"outcome": "maybe"}, "outcome"),
        ({"outcome": "passed"}, "result"),
        ({"notes": "x"}, "notes"),
    ],
)
def test_problems_are_named(change, problem):
    assert any(problem in p for p in check_trial({**GOOD, **change}))


@pytest.mark.parametrize("name", list(GOOD))
def test_every_field_is_required(name):
    record = {k: v for k, v in GOOD.items() if k != name}
    assert any(name in p for p in check_trial(record))


def test_every_trial_in_the_project_is_valid():
    paths = sorted(ROOT.glob("trials/t*/trial.toml"))
    assert paths
    for path in paths:
        record = read_toml(path)
        assert check_trial(record) == [], path
        if record["result"]:
            assert (ROOT / "results" / f"{record['result']}.json").exists(), path
