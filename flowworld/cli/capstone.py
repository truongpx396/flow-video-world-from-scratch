"""`flowworld capstone --tier NAME`: build a playable world with sound, and its report card."""

import argparse
import sys

from flowworld.capstone.exam import take_exam
from flowworld.capstone.report import as_page, write_card
from flowworld.capstone.stages import Capstone
from flowworld.capstone.tiers import COMING, TIERS, load_tier
from flowworld.capstone.training import make_jobs, predict
from flowworld.core.device import hardware, pick_device
from flowworld.core.estimate import Estimate
from flowworld.core.run import CheckFailed, guarded


def announce(tier, device, usd_per_hour: float) -> None:
    """Say what the run will take, before it starts."""
    print(f"Tier: {tier.name} | seed: {tier.config.run.seed} | device: {device.type}, {hardware()}")
    print("Measuring the time of a few training steps ...", flush=True)
    facts = predict(tier, device, usd_per_hour)
    print(Estimate(60 * facts["hours"], facts["memory_gb"], cost_usd=facts["usd"]))
    print("This is the training. Data, autoencoders, and the exam take some more minutes.")
    for stage, seconds in facts["seconds_per_step"].items():
        print(f"  {stage}: {seconds:.3f} s per step")


def build(args) -> None:
    """Run all stages, and write the report card."""
    tier, device = load_tier(args.tier, args.changes), pick_device(args.device)
    if not args.resume or args.predict:
        announce(tier, device, args.usd_per_hour)
    if args.predict:
        return
    run = Capstone(tier, make_jobs(take_exam), device=device, resume=args.resume)
    print(f"Folder: {run.folder}. If you stop, continue with --resume.", flush=True)
    run.run(lambda text: print(text, flush=True))
    card, problems = write_card(run, args.usd_per_hour)
    print("\n" + as_page(card, problems))
    print(f"Play in your world: uv run flowworld play {run.folder.as_posix()}")
    if problems:
        raise CheckFailed("the world is ready, but its report card misses a rule (see above)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flowworld capstone", description=__doc__)
    parser.add_argument("--tier", required=True, choices=TIERS)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--resume", action="store_true", help="continue the last run of this tier")
    parser.add_argument("--predict", action="store_true", help="only say what the run will take")
    parser.add_argument("--usd-per-hour", type=float, default=0.0, help="price of a rented machine")
    parser.add_argument("changes", nargs="*", metavar="section.key=value")
    args = parser.parse_args(argv)
    if args.tier == "pro":
        print(COMING, file=sys.stdout)
        return 0
    return guarded(lambda: build(args))
