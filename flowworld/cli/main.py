"""Entry point of the `flowworld` command."""

import argparse
from importlib.metadata import version

from flowworld.cli import capstone, fetch, ledger, plan, play

COMMANDS = {
    "capstone": (capstone.main, "build a playable world with sound, from zero"),
    "fetch": (fetch.main, "download a published file, and check that it is the right one"),
    "ledger": (ledger.main, "measure each efficiency technique on this computer"),
    "plan": (plan.main, "turn a budget into a model size, data, time, and cost"),
    "play": (play.main, "steer a world in your browser"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flowworld",
        description="Tools for the Flow-Video-World-from-Scratch course. "
        "More commands arrive with the chapters that need them.",
    )
    parser.add_argument("--version", action="version", version=f"flowworld {version('flowworld')}")
    commands = "\n".join(f"  {name:9} {about}" for name, (_, about) in COMMANDS.items())
    parser.epilog = f"commands:\n{commands}\n\nMore help: flowworld COMMAND --help"
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("command", nargs="?", choices=COMMANDS, metavar="COMMAND")
    parser.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command:
        return COMMANDS[args.command][0](args.rest)
    parser.print_help()
    return 0
