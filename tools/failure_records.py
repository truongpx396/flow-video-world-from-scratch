"""Check `failures.toml`, the "Break it on purpose" bugs of a chapter (data-model.md, section 7)."""

from pathlib import Path

from tools.records import check_fields

FAILURE_FIELDS = {
    "id": str,
    "title": str,
    "bug": str,
    "looks_like": dict,  # text, and a preview file
    "loss_looks": str,
    "caught_by": str,
    "fix": str,
}
LOSS_LOOKS = ("normal", "high", "explodes", "too good")


def check_failures(record: dict, folder: Path) -> list[str]:
    """Problems with all bugs of one chapter."""
    bugs = record.get("failures", [])
    if not bugs:
        return ["failures.toml: needs at least one bug"]
    problems = []
    for name in ("id", "title"):
        values = [bug.get(name) for bug in bugs]
        problems += [f"{name} is used twice: {v}" for v in set(values) if values.count(v) > 1]
    for number, bug in enumerate(bugs, 1):
        found = check_fields(bug, FAILURE_FIELDS)
        found += [f"{name} is empty" for name, value in bug.items() if not value]
        if not found:
            if bug["loss_looks"] not in LOSS_LOOKS:
                found.append(f"loss_looks must be one of {', '.join(LOSS_LOOKS)}")
            if set(bug["looks_like"]) != {"text", "preview"}:
                found.append("looks_like needs text and preview")
            elif not (folder / bug["looks_like"]["preview"]).is_file():
                found.append(f"preview not found: {bug['looks_like']['preview']}")
        problems += [f"bug {number}: {problem}" for problem in found]
    return [f"failures.toml: {problem}" for problem in problems]
