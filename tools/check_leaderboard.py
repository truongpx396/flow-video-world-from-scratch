"""Check all shared report cards, and write one table per tier into `leaderboard/README.md`.

    python tools/check_leaderboard.py           # check, and write the tables
    python tools/check_leaderboard.py --check   # change nothing, and fail if something is wrong

Cards are compared only within their tier. There is no common ranking on purpose.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from flowworld.capstone.report import problems_of
from flowworld.capstone.tiers import TIERS

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- tables: made by tools/check_leaderboard.py -->", "<!-- end of tables -->"
SHARED = [tier for tier in TIERS if tier != "smoke"]  # the smoke tier says nothing about quality
EMPTY = {"pro": "This tier is coming."}
COLUMNS = {
    "Action": ("scores", "action"),
    "Shape": ("scores", "shape"),
    "Drift": ("scores", "drift"),
    "Sound, ms": ("scores", "sync_ms"),
    "With other sound, ms": ("scores", "sync_ms_of_another_clip"),
    "Frames per second": ("play", "fps"),
    "Hours": ("hours",),
    "Memory, GB": ("peak_memory_gb",),
    "Cost, US$": ("cost_usd",),
}


def read_cards(folder: Path) -> tuple[dict[str, dict[str, dict]], list[str]]:
    """{tier: {name: card}} for all good cards, and the problems of the others."""
    cards, problems = {tier: {} for tier in SHARED}, []
    for path in sorted(folder.rglob("*.json")):
        place = path.relative_to(folder).as_posix()
        tier, _, name = place.partition("/")
        if tier not in SHARED or "/" in name:
            problems.append(f"{place}: cards belong in one of the folders {', '.join(SHARED)}")
            continue
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*\.json", name):
            problems.append(f"{place}: use small letters, numbers, and hyphens for the name")
            continue
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            problems.append(f"{place}: this is not a JSON file ({error})")
            continue
        found = problems_of(card)
        if not found and card["tier"] != tier:
            found = [f"this is a card of the {card['tier']} tier"]
        if not found and set(card["git_commit"]) == {"0"}:
            found = ["the version of the code is missing. Run the capstone inside the git folder"]
        problems += [f"{place}: {one}" for one in found]
        if not found:
            cards[tier][path.stem] = card
    return cards, problems


def look_up(card: dict, way: tuple[str, ...]) -> str:
    """One number of a card as text, or `?` if the card does not have it."""
    value = card
    for part in way:
        value = value.get(part) if isinstance(value, dict) else None
    return "?" if value is None else f"{value:g}"


def make_tables(cards: dict[str, dict[str, dict]]) -> str:
    """One table per tier. The order is the date, and then the name. It is no ranking."""
    lines = []
    for tier, mine in cards.items():
        lines += ["", f"## The {tier} tier", ""]
        if not mine:
            lines.append(EMPTY.get(tier, "There are no cards yet. Yours can be the first one."))
            continue
        head = ["Name", *COLUMNS, "Computer", "Borrowed parts", "Date"]
        lines += [f"| {' | '.join(head)} |", "|" + "---|" * len(head)]
        for name, card in sorted(mine.items(), key=lambda pair: (pair[1]["date"], pair[0])):
            words = [card["hardware"]["device"], ", ".join(card["reused_parts"]) or "none"]
            words = [re.sub(r"[|<>\[\]`\n]", " ", word) for word in words]  # no marks in a table
            row = [
                f"[{name}]({tier}/{name}.json)",
                *(look_up(card, way) for way in COLUMNS.values()),
            ]
            lines.append(f"| {' | '.join([*row, *words, card['date']])} |")
    return "\n".join([*lines, ""])


def main(argv: list[str] | None = None, folder: Path = ROOT / "leaderboard") -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing")
    args = parser.parse_args(argv)
    cards, problems = read_cards(folder)
    page = folder / "README.md"
    old = page.read_text(encoding="utf-8")
    before, rest = old.split(START)
    new = before + START + "\n" + make_tables(cards) + "\n" + END + rest.split(END)[1]
    if args.check and new != old:
        problems.append("README.md: the tables are old. Run: python tools/check_leaderboard.py")
    if not args.check and new != old:
        page.write_text(new, encoding="utf-8", newline="\n")
    for problem in problems:
        print(problem)
    print(f"{sum(map(len, cards.values()))} good cards, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
