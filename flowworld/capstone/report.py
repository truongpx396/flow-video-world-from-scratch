"""The report card: everything that others need to compare your world with theirs."""

import datetime
import json
import subprocess
from pathlib import Path

import jsonschema

from flowworld.capstone.stages import Capstone
from flowworld.capstone.tiers import STAGES
from flowworld.core.device import hardware, total_memory_gb

SCHEMA = Path(__file__).with_name("report-card.schema.json")
GOALS = {  # SC-006 and SC-007 in the specification
    "action": ("at least 0.9", lambda x: x >= 0.9),
    "sync_ms": ("under 100", lambda x: x < 100),
}
FAST_ENOUGH = {"laptop": 10, "baseline": 20}  # frames per second
LABELS = {
    "shape": "objects keep their shape",
    "steady": "objects keep their size and color",
    "motion": "objects move as they should",
    "speed_ratio": "speed of the free objects (1 is right)",
    "action": "your ball follows the buttons",
    "steps_judged": "... steps that we could judge",
    "memory": "hidden objects come back",
    "drift": "change per 10 seconds (0 is best)",
    "sync_ms": "timing error of the sound, in ms",
    "sync_ms_of_another_clip": "... with the sound of another clip",
}


def problems_of(card: dict) -> list[str]:
    """Why this card cannot be shared. An empty list means that it is fine."""
    checker = jsonschema.Draft202012Validator(
        json.loads(SCHEMA.read_text(encoding="utf-8")),
        format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    found = []
    for error in sorted(checker.iter_errors(card), key=lambda error: list(map(str, error.path))):
        place = ".".join(map(str, error.absolute_path)) or "card"
        found.append(f"{place}: {error.message}")
    return found


def current_commit(root: Path) -> str:
    """The version of the code, or zeros if this is no git folder."""
    command = ["git", "rev-parse", "HEAD"]
    done = subprocess.run(command, cwd=root, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "0" * 40


def device_facts(device) -> dict:
    """What the card says about the machine."""
    if device.type == "cuda":
        import torch

        facts = torch.cuda.get_device_properties(device)
        memory = round(facts.total_memory / 1024**3, 1)
        return {"device": facts.name, "count": 1, "memory_gb": memory}
    kind = "processor only" if device.type == "cpu" else device.type
    return {
        "device": f"{hardware()}, {kind}",
        "count": 1,
        "memory_gb": round(total_memory_gb(), 1),
    }


def make_card(run: Capstone, usd_per_hour: float = 0.0) -> dict:
    """Collect the facts of a finished run."""
    records, config = run.records, run.tier.config
    hours = sum(records[name]["hours"] for name in STAGES)
    return {
        "schema_version": "1.0",
        "tier": run.tier.name,
        "world": "practice",
        "git_commit": current_commit(Path(__file__).resolve().parents[2]),
        "settings_sha": run.tier.sha(),
        "seed": config.run.seed,
        "date": datetime.date.today().isoformat(),
        "hardware": device_facts(run.device),
        "hours": round(hours, 3),
        "peak_memory_gb": round(max(records[name]["peak_memory_gb"] for name in STAGES), 2),
        "cost_usd": round(hours * usd_per_hour, 2),
        "reused_parts": [],  # the capstone trains everything itself
        "scores": records["score"]["facts"]["scores"],
        "play": records["score"]["facts"]["play"],
        "stages": [{"id": name, "hours": round(records[name]["hours"], 3)} for name in STAGES],
    }


def as_page(card: dict, problems: list[str]) -> str:
    """The card as a page that is easy to read."""
    machine, play, scores = card["hardware"], card["play"], card["scores"]
    cost = f"US${card['cost_usd']:.2f}" if card["cost_usd"] else "none"
    lines = [
        f"# Report card: the {card['tier']} capstone",
        "",
        f"Made on {card['date']} with seed {card['seed']}, on {machine['device']}.",
        "",
        "| What | Result | Goal |",
        "|---|---|---|",
    ]
    has_goals = card["tier"] in FAST_ENOUGH  # the smoke tier only shows that everything works
    for name, label in LABELS.items():
        if name in scores:
            goal, reached = GOALS.get(name, ("", None)) if has_goals else ("", None)
            if reached:
                goal += ", reached" if reached(scores[name]) else ", **not reached**"
            lines.append(f"| {label} (`{name}`) | {scores[name]:g} | {goal} |")
    goal = FAST_ENOUGH.get(card["tier"])
    text = "" if not goal else f"at least {goal}"
    if goal:
        text += ", reached" if play["fps"] >= goal else ", **not reached**"
    lines += [
        f"| frames per second, with {play['steps']} steps | {play['fps']:g} | {text} |",
        f"| response delay without the browser, in ms | {play['response_ms']:g} | |",
        f"| hours | {card['hours']:g} | |",
        f"| peak memory, in GB | {card['peak_memory_gb']:g} | |",
        f"| cost | {cost} | |",
        "",
        "| Stage | Hours |",
        "|---|---|",
        *(f"| {stage['id']} | {stage['hours']:g} |" for stage in card["stages"]),
        "",
    ]
    if problems:
        lines += ["This card cannot be shared yet:", "", *(f"- {one}" for one in problems), ""]
    return "\n".join(lines)


def write_card(run: Capstone, usd_per_hour: float = 0.0) -> tuple[dict, list[str]]:
    """Save `report-card.json` and `report-card.md`. Returns the card and its problems."""
    card = make_card(run, usd_per_hour)
    problems = problems_of(card)
    text = json.dumps(card, indent=2, ensure_ascii=False) + "\n"
    (run.folder / "report-card.json").write_text(text, encoding="utf-8")
    (run.folder / "report-card.md").write_text(as_page(card, problems), encoding="utf-8")
    return card, problems
