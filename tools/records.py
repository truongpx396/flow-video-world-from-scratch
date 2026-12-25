"""Check the TOML records of trials and chapters (data-model.md, sections 1 and 2)."""

import datetime
import re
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

CHAPTER_FIELDS = {
    "id": str,
    "slug": str,
    "title": str,
    "part": str,
    "slice": int,
    "status": str,
    "goals": list,
    "ideas": list,
    "needs": list,
    "tracks": dict,
    "runs": list,
    "exports": list,
    "starts_from": list,
    "real_model_links": list,
    "references": list,
    "last_checked": datetime.date,
}
OPTIONAL_FIELDS = {"milestone": int}
APPENDIX_FIELDS = {
    name: CHAPTER_FIELDS[name]
    for name in ("id", "slug", "title", "part", "slice", "status", "references", "last_checked")
}
STATUSES = ("planned", "draft", "ready", "released", "stale")
TRACKS = {"laptop", "single_gpu", "scale_up", "practitioner"}
PARTS = {"0": range(0, 2), "I": range(2, 7), "II": range(7, 11), "III": range(11, 15)}
PARTS |= {"IV": range(15, 17), "V": range(17, 22)}
MILESTONES = {"ch05": 1, "ch10": 2, "ch12": 3, "ch14": 4, "ch16": 5}
NOT_A_VERB = {"a", "an", "the", "this", "that", "how", "what", "why", "about", "understanding"}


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
        groups = bars.items()
        bars = {f"{when}.{name}": bar for when, group in groups for name, bar in group.items()}
    for name, bar in bars.items():
        numbers = isinstance(bar, dict) and bar and set(bar) <= {"min", "max"}
        if not numbers or not all(isinstance(value, int | float) for value in bar.values()):
            problems.append(f"pass_bar {name} needs a number for min, max, or both")
    if record["outcome"] not in TRIAL_OUTCOMES:
        problems.append(f"outcome must be one of {', '.join(TRIAL_OUTCOMES)}")
    elif record["outcome"] != "open" and not record["result"]:
        problems.append("a finished trial needs its result id")
    return problems


def check_chapter(record: dict, folder: str) -> list[str]:
    """Problems with one `chapter.toml` that can be seen without other files."""
    appendix = str(record.get("id", "")).startswith("app")
    fields = APPENDIX_FIELDS if appendix else CHAPTER_FIELDS
    extra = {} if appendix else {k: v for k, v in OPTIONAL_FIELDS.items() if k in record}
    problems = check_fields(record, fields | extra)
    if problems:
        return problems
    name = record["id"]
    if not re.fullmatch(r"ch\d\d|app[A-Z]", name) or folder != f"{name}_{record['slug']}":
        problems.append(f"id and slug must match the folder name {folder}")
    if record["status"] not in STATUSES:
        problems.append(f"status must be one of {', '.join(STATUSES)}")
    if record["slice"] not in range(1, 6):
        problems.append("slice must be 1 to 5")
    if appendix:
        return problems + ([] if record["part"] == "appendix" else ["part must be appendix"])

    number = int(name[2:]) if name[2:].isdigit() else -1
    if number not in PARTS.get(record["part"], ()):
        problems.append(f"part {record['part']} does not contain {name}")
    if not 3 <= len(record["goals"]) <= 5:
        problems.append("goals needs 3 to 5 entries")
    for goal in record["goals"]:
        if goal.split(" ")[0].lower() in NOT_A_VERB:
            problems.append(f"goals must start with a verb: {goal}")
    if len(record["ideas"]) > 5:
        problems.append("ideas may have at most 5 entries")
    problems += [f"needs must be earlier chapters: {n}" for n in record["needs"] if n >= name]
    tracks = record["tracks"]
    if set(tracks) != TRACKS or not set(tracks.values()) <= {"required", "optional", "skip"}:
        problems.append("tracks must say required, optional, or skip for all four tracks")
    if record.get("milestone") != MILESTONES.get(name):
        problems.append(f"milestone must be {MILESTONES.get(name, 'left out')}")
    for run in record["runs"]:
        if set(run) != {"config", "hardware", "result"}:
            problems.append("runs need config, hardware, and result")
    if not record["real_model_links"] and number > 1:
        problems.append("real_model_links needs at least 1 link")
    if len(record["references"]) < 3:
        problems.append("references needs at least 3 headings from docs/resources.md")
    return problems
