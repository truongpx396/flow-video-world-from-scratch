"""`flowworld play [CHECKPOINT]`: steer a world in your browser."""

import argparse
import asyncio
import statistics
import sys
import time
import webbrowser

from aiohttp import web

from flowworld.core.config import ConfigError, WorldSettings
from flowworld.core.device import pick_device
from flowworld.play.server import make_app
from flowworld.play.worlds import RealWorld, open_world

HERE = "127.0.0.1"  # only this computer can open the page


def frame_ms(world, frames: int = 12, warm_up: int = 4) -> float:
    """The usual time for one new frame, in milliseconds. The first frames are slower."""
    times = []
    for _ in range(warm_up + frames):
        begin = time.perf_counter()
        world.step(0)
        times.append(1000 * (time.perf_counter() - begin))
    return statistics.median(times[warm_up:])


def advice(ms: float, fps: float) -> str:
    """Say if the model is fast enough for the wanted frame rate."""
    fact = f"One frame takes about {ms:.0f} ms. The target is {fps:g} frames per second."
    if ms <= 1000 / fps:
        return fact
    return (
        f"{fact}\nWarning: this model is too slow for the target. It can draw about "
        f"{1000 / ms:.1f} frames per second, so the world will run in slow motion."
    )


def main(argv: list[str] | None = None, serve=web.run_app, show=webbrowser.open) -> int:
    parser = argparse.ArgumentParser(prog="flowworld play", description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        help="a run folder such as runs/ch12. Without it, you steer the real Practice World",
    )
    parser.add_argument("--host", default=HERE, help="who can open the page (default: only you)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--fps", type=float, help="target frame rate (default: as in the training)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-browser", action="store_true", help="only start the server")
    args = parser.parse_args(argv)
    if args.fps is not None and not 0 < args.fps <= 60:
        parser.error("--fps must be more than 0, and at most 60")
    try:
        if args.checkpoint:
            make_world = open_world(args.checkpoint, pick_device(args.device))
        else:
            settings = WorldSettings(features=["hiding", "actions", "sound"])
            make_world = lambda: RealWorld(settings)  # noqa: E731
        world = make_world()
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 2
    fps = args.fps or world.settings.fps
    print(f"World: {world.name}\n{advice(frame_ms(world), fps)}")
    address = f"http://{'localhost' if args.host in (HERE, '0.0.0.0') else args.host}:{args.port}"
    if args.host != HERE:
        print("Everyone who can reach this computer over the network can open the page.")
    print(f"Open {address} in your browser. Stop with Ctrl+C.", flush=True)
    app = make_app(make_world, fps)

    async def open_page(app):
        asyncio.get_running_loop().call_later(0.5, show, address)

    if not args.no_browser:
        app.on_startup.append(open_page)
    try:
        serve(app, host=args.host, port=args.port, print=None)
    except OSError as error:
        print(f"The server could not start: {error}\nTry another --port.", file=sys.stderr)
        return 1
    return 0
