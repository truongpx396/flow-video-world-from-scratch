"""Load optional pretrained parts, always in the exact version of `flowworld/components.toml`.

The course never needs them. They are for comparison, and for real video.
"""

import importlib
import tomllib
from pathlib import Path

PARTS = Path(__file__).resolve().parents[1] / "components.toml"
INSTALL = "uv sync --group compare"


class NotInstalled(Exception):
    """The optional packages are missing. The message says how to get them."""


def reused_part(name: str, path: Path = PARTS) -> dict:
    """The record of one part: its source, version, license, and limits."""
    parts = {part["id"]: part for part in tomllib.loads(path.read_text(encoding="utf-8"))["parts"]}
    if name not in parts:
        raise ValueError(f"unknown part `{name}`. Choose from {', '.join(parts)}")
    return parts[name]


def load_reused(name: str, package: str, kind: str, **options):
    """Load a part with a class of `transformers` or `diffusers`. It downloads on first use."""
    part = reused_part(name)
    try:
        maker = getattr(importlib.import_module(package), kind)
    except ImportError:
        raise NotInstalled(
            f"This optional comparison needs the package `{package}`. Install it with:\n"
            f"  {INSTALL}\nYou can also skip it. Everything else works without it."
        ) from None
    print(f"Loading {name} | license: {part['license']} | {part['source']}")
    address = part["source"].removeprefix("https://huggingface.co/")
    return maker.from_pretrained(address, revision=part["revision"], **options)
