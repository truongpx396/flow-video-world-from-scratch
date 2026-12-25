"""Result files: the only source of the numbers shown to learners (Principle VII)."""

import datetime
import json
import re
from pathlib import Path

NOT_MEASURED = "not yet measured"
RESULTS = Path(__file__).resolve().parents[2] / "results"
LAPTOP_LIMIT_GB = 16

FIELDS = {
    "id": str,
    "kind": str,
    "owner": str,
    "command": str,
    "settings_sha": str,
    "git_commit": str,
    "seeds": list,
    "hardware": str,
    "torch": str,
    "date": str,
    "metrics": dict,
    "minutes": (int, float),
    "peak_memory_gb": (int, float),
    "cost_usd": (int, float),
}
LEDGER_FIELDS = {  # extra fields of `kind = "ledger"` (data-model.md, section 8)
    "technique": str,
    "chapter": str,
    "baseline_id": str,
    "speed_ratio": (int, float),  # 2 means twice as fast as the baseline
    "memory_ratio": (int, float),  # 0.5 means half of the memory
    "quality_change": (int, float),  # added to the main score. 0 means equal
    "helped": str,
}
HELPED = ("yes", "no", "depends")
PATTERNS = {
    "id": r"[a-z0-9][a-z0-9-]*",
    "kind": r"trial|reference|ledger",
    "settings_sha": r"[0-9a-f]{64}",
    "git_commit": r"[0-9a-f]{40}",
    "date": r"\d{4}-\d{2}-\d{2}",
}


def check_result(result: dict) -> list[str]:
    """Every problem with one result. An empty list means that it is fine."""
    fields = FIELDS | (LEDGER_FIELDS if result.get("kind") == "ledger" else {})
    problems = [f"missing: {name}" for name in fields if name not in result]
    problems += [f"unknown: {name}" for name in result if name not in fields]
    for name, kind in fields.items():
        if name in result and not isinstance(result[name], kind):
            problems.append(f"{name} has the wrong type")
    if problems:
        return problems
    for name, pattern in PATTERNS.items():
        if not re.fullmatch(pattern, result[name]):
            problems.append(f"{name} is not valid: {result[name]!r}")
    try:
        datetime.date.fromisoformat(result["date"])
    except ValueError:
        problems.append("date is not a real day")
    needed = 3 if result["kind"] == "reference" else 1
    if len(set(result["seeds"])) < needed:
        problems.append(f"a {result['kind']} result needs at least {needed} seeds")
    if not result["metrics"]:
        problems.append("metrics is empty")
    for name, value in result["metrics"].items():
        if not isinstance(value, dict) or set(value) != {"low", "high", "unit"}:
            problems.append(f"metric {name} needs low, high, and unit")
        elif not value["low"] <= value["high"]:
            problems.append(f"metric {name}: low is above high")
    if result["kind"] == "ledger":
        if result["helped"] not in HELPED:
            problems.append(f"helped must be one of {', '.join(HELPED)}")
        if min(result["speed_ratio"], result["memory_ratio"]) <= 0:
            problems.append("speed_ratio and memory_ratio must be above 0")
    if result["id"].endswith("laptop") and result["peak_memory_gb"] >= LAPTOP_LIMIT_GB:
        problems.append(f"laptop runs must stay under {LAPTOP_LIMIT_GB} GB of total memory use")
    return problems


def write_result(result: dict, folder: str | Path = RESULTS) -> Path:
    """Check and save a result. A result with a problem is never written."""
    problems = check_result(result)
    if problems:
        raise ValueError(f"result {result.get('id')}: " + "; ".join(problems))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result['id']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_result(result_id: str, folder: str | Path = RESULTS) -> dict | None:
    """Read and check one result. `None` means that it has not been measured."""
    path = Path(folder) / f"{result_id}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    problems = check_result(result)
    if problems or result["id"] != result_id:
        raise ValueError(f"{path}: " + "; ".join(problems or ["id does not match the file name"]))
    return result


def read_ledger(folder: str | Path = RESULTS) -> dict[str, list[dict]]:
    """All ledger entries, sorted by device. An entry never leaves its own device.

    The first entry of each device is the baseline that all others were compared with.
    """
    entries = {}
    for path in sorted(Path(folder).glob("ledger-*.json")):
        entries[path.stem] = read_result(path.stem, folder)
    devices: dict[str, list[dict]] = {}
    for name, entry in entries.items():
        baseline = entries.get(entry["baseline_id"])
        if baseline is None:
            raise ValueError(f"{name}: the baseline {entry['baseline_id']} was not measured")
        if baseline["hardware"] != entry["hardware"]:
            raise ValueError(f"{name}: its baseline was measured on another device")
        group = devices.setdefault(entry["hardware"], [])
        group.insert(0 if entry["baseline_id"] == name else len(group), entry)
    return devices


def quote(name: str, folder: str | Path = RESULTS) -> str:
    """The text for `ch05-laptop.motion`, such as `0.91 to 0.95`, or `not yet measured`."""
    result_id, _, metric = name.partition(".")
    result = read_result(result_id, folder)
    if result is None:
        return NOT_MEASURED
    if metric in ("minutes", "peak_memory_gb", "cost_usd"):
        return f"{result[metric]:g}"
    if metric not in result["metrics"]:
        return NOT_MEASURED
    value = result["metrics"][metric]
    unit = "" if value["unit"] == "0-1" else f" {value['unit']}"
    if value["low"] == value["high"]:
        return f"{value['low']:g}{unit}"
    return f"{value['low']:g} to {value['high']:g}{unit}"
