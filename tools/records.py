"""Check the small TOML records of the course (data-model.md): trials."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TRIAL_FIELDS = {
    "question": str,
    "pass_bar": dict,
    "fallback": str,
    "blocks": list,
    "outcome": str,
    "result": str,
}
TRIAL_OUTCOMES = ("open", "passed", "failed", "changed")


def read_toml(path: Path) -> dict:
    """Read one TOML file."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def check_fields(record: dict, fields: dict) -> list[str]:
    """Problems with missing, unknown, or wrongly typed fields."""
    problems = [f"missing field: {name}" for name in fields if name not in record]
    problems += [f"unknown field: {name}" for name in record if name not in fields]
    for name, kind in fields.items():
        if name in record and type(record[name]) is not kind:
            problems.append(f"{name} must be {kind.__name__}")
    return problems


def check_trial(record: dict) -> list[str]:
    """Problems with one `trial.toml` (data-model.md, section 2)."""
    problems = check_fields(record, TRIAL_FIELDS)
    if problems:
        return problems
    for name in ("question", "pass_bar", "fallback", "blocks"):
        if not record[name]:
            problems.append(f"{name} is empty")
    bars = record["pass_bar"]
    if set(bars) <= {"early", "full"}:
        bars = {f"{when}.{name}": bar for when, group in bars.items() for name, bar in group.items()}
    for name, bar in bars.items():
        numbers = isinstance(bar, dict) and bar and set(bar) <= {"min", "max"}
        if not numbers or not all(isinstance(value, int | float) for value in bar.values()):
            problems.append(f"pass_bar {name} needs a number for min, max, or both")
    if record["outcome"] not in TRIAL_OUTCOMES:
        problems.append(f"outcome must be one of {', '.join(TRIAL_OUTCOMES)}")
    elif record["outcome"] != "open" and not record["result"]:
        problems.append("a finished trial needs its result id")
    return problems
