"""Check `flowworld/components.toml`, the list of reused parts (data-model.md, section 10)."""

import re
from pathlib import Path

from tools.records import check_fields, read_toml

PART_FIELDS = dict.fromkeys(
    "id source revision purpose license limits taught_in scratch_option".split(), str
)
# Each purpose, and the only place where a chapter may use such a part (FR-053).
PURPOSES = {
    "video_compression": None,
    "sound_compression": None,
    "text_understanding": None,
    "training_features": "ch08",
    "evaluation": "ch21",  # only to score results, in the pro tier
    "practitioner": "appG",
}


def check_components(root: Path) -> list[str]:
    """Problems with all reused parts."""
    path = root / "flowworld/components.toml"
    if not path.exists():
        return []
    record = read_toml(path)
    problems = [f"unknown entry: {name}" for name in record if name != "parts"]
    parts = record.get("parts", [])
    names = [part.get("id") for part in parts]
    problems += [f"id is used twice: {name}" for name in set(names) if names.count(name) > 1]
    for part in parts:
        found = check_fields(part, PART_FIELDS)
        found += [f"{name} is empty" for name, value in part.items() if not value]
        found = found or check_part(part, root)
        problems += [f"{part.get('id', 'a part without id')}: {problem}" for problem in found]
    return problems


def check_part(part: dict, root: Path) -> list[str]:
    """Problems with one part that has all its fields."""
    problems = []
    if not part["source"].startswith("https://"):
        problems.append("source must be an https link")
    if not re.fullmatch(r"[0-9a-f]{40}", part["revision"]):
        problems.append("revision must be the full 40 characters, so that it can never change")
    if part["purpose"] not in PURPOSES:
        problems.append(f"purpose must be one of {', '.join(PURPOSES)}")
    elif PURPOSES[part["purpose"]] not in (None, part["taught_in"]):
        allowed = PURPOSES[part["purpose"]]
        problems.append(f"purpose {part['purpose']} is allowed in {allowed} only")
    if not (root / part["scratch_option"]).is_file():
        problems.append(f"scratch_option not found: {part['scratch_option']}")
    return problems
