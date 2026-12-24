"""Entry point of the `flowworld` command."""

import argparse
from importlib.metadata import version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flowworld",
        description="Tools for the Flow-Video-World-from-Scratch course. "
        "Subcommands arrive with the chapters that need them.",
    )
    parser.add_argument("--version", action="version", version=f"flowworld {version('flowworld')}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
