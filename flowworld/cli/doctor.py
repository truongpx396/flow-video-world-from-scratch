"""`flowworld doctor`: look at this computer, suggest a track, and say what will not run here."""

import argparse
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from flowworld.core.config import ConfigError
from flowworld.core.device import GB, hardware, machine_memory_gb, pick_device

NAMES = {
    "cuda": "an NVIDIA graphics card",
    "mps": "the Apple graphics chip",
    "cpu": "the processor",
}
ENOUGH_MEMORY = 15  # a computer sold with 16 GB reports a little less
LARGE_CARD, VERY_LARGE_CARD = 22, 40  # a card sold with 24 GB also reports a little less
ENOUGH_DISK = 5
CLOUD = "the free cloud notebook notebooks/cloud_start.ipynb"


@dataclass(frozen=True)
class Machine:
    """What matters for the course. All sizes are in GB."""

    system: str
    hardware: str
    device: str
    memory_gb: float
    in_use_gb: float
    disk_gb: float
    gpu: str = ""
    gpu_gb: float = 0.0
    gpus: int = 0


def look(device: torch.device) -> Machine:
    """Collect the facts about this computer."""
    in_use, total = machine_memory_gb()
    gpu, gpu_gb, gpus = "", 0.0, 0
    if device.type == "cuda":
        card = torch.cuda.get_device_properties(device)
        gpu, gpu_gb, gpus = card.name, card.total_memory / GB, torch.cuda.device_count()
    system = f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin" else platform.platform()
    disk = shutil.disk_usage(Path.cwd()).free / GB
    return Machine(system, hardware(), device.type, total, in_use, disk, gpu, gpu_gb, gpus)


def suggest(machine: Machine) -> tuple[str, str]:
    """The track that fits the hardware, and the reason."""
    if machine.gpu_gb >= VERY_LARGE_CARD:
        return "Scale-up", f"because your graphics card has {machine.gpu_gb:.0f} GB of memory."
    if machine.gpu_gb >= LARGE_CARD:
        return "Single GPU", f"because your graphics card has {machine.gpu_gb:.0f} GB of memory."
    if machine.device == "cpu":
        return "Laptop", f"with quick runs here, and longer ones in {CLOUD}."
    return "Laptop", "because it needs no large graphics card."


def limits(machine: Machine) -> list[str]:
    """What will not run here, or not well."""
    found = []
    if machine.device == "cpu":
        found.append(
            "The long runs (`laptop.toml`) take far too long without a graphics chip. "
            f"Use {CLOUD} for them."
        )
    if machine.memory_gb < ENOUGH_MEMORY:
        found.append(
            f"This computer has {machine.memory_gb:.0f} GB of memory. The long runs are planned "
            "for 16 GB. Use a smaller `train.batch`, or the cloud notebook."
        )
    if machine.gpu_gb < LARGE_CARD:
        found.append(
            "Runs for a graphics card with 24 GB, such as `flowworld capstone --tier baseline`."
        )
    if machine.gpus < 2:
        found.append("Measuring the speed of several graphics cards together, in chapter 18.")
    if machine.disk_gb < ENOUGH_DISK:
        found.append(
            f"Only {machine.disk_gb:.0f} GB of disk space is free. The course needs about "
            f"{ENOUGH_DISK} GB."
        )
    return found


def advice(machine: Machine) -> str:
    """What to do next."""
    lines = []
    if machine.in_use_gb > 0.8 * machine.memory_gb:
        lines.append("Most of your memory is in use. Close other programs before a long run.")
    lines.append("Next: uv run flowworld clip")
    return "\n".join(lines)


def calculates(device: torch.device) -> bool:
    """A small test: does this device give the same answer as the processor?"""
    x = torch.arange(64.0).view(8, 8) / 64
    return torch.allclose((x.to(device) @ x.to(device)).cpu(), x @ x, atol=1e-4)


def main(argv: list[str] | None = None, works=calculates) -> int:
    parser = argparse.ArgumentParser(prog="flowworld doctor", description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    try:
        device = pick_device(args.device)
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    machine = look(device)
    print(f"Computer:       {machine.hardware}, {machine.system}")
    print(f"Software:       Python {platform.python_version()}, PyTorch {torch.__version__}")
    card = f": {machine.gpu}, {machine.gpu_gb:.0f} GB" if machine.gpu else ""
    print(f"Calculates on:  {NAMES[device.type]}{card}")
    print(f"Memory in use:  {machine.in_use_gb:.0f} of {machine.memory_gb:.0f} GB")
    print(f"Free disk:      {machine.disk_gb:.0f} GB")
    if not works(device):
        print(
            f"\nA small test gave a wrong answer on {NAMES[device.type]}. "
            "Add `--device cpu` to the commands of the course.",
            file=sys.stderr,
        )
        return 3
    track, reason = suggest(machine)
    print(f"\nSuggested track: {track}, {reason}")
    print("If you already train models, look at the Practitioner track in README.md.")
    print("\nThis will not run here, or not well:")
    print("\n".join(f"- {limit}" for limit in limits(machine)) or "- nothing that we know of")
    print(f"\n{advice(machine)}")
    return 0
