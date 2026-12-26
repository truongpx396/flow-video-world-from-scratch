"""The live demo: one page, and one WebSocket for keys and pictures (contracts/live-demo.md)."""

import asyncio
import io
import json
import struct
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from aiohttp import WSCloseCode, WSMsgType, web
from PIL import Image

from flowworld.world.clip import ACTIONS
from flowworld.world.colors import COLORS, WALL

PAGE = Path(__file__).with_name("page.html")
HEADER = struct.Struct("<4I")  # frame_index, last_action_id, image_bytes, audio_bytes
LARGEST = 2**32  # what fits into one number of the header
SEEN = {**COLORS, "wall": WALL}  # what the text about the scene can name


def pack_frame(index: int, action_id: int, picture, sound=None) -> bytes:
    """One frame for the page: the header, a PNG picture, and 16-bit sound."""
    file = io.BytesIO()
    Image.fromarray(picture).save(file, "PNG", compress_level=1)
    image = file.getvalue()
    audio = b""
    if sound is not None:
        audio = (np.clip(sound, -1, 1) * 32767).round().astype("<i2").tobytes()
    return HEADER.pack(index % LARGEST, action_id, len(image), len(audio)) + image + audio


def unpack_frame(data: bytes) -> dict:
    """The way back, as the page does it. For tests."""
    index, action_id, image_bytes, audio_bytes = HEADER.unpack_from(data)
    image = data[HEADER.size : HEADER.size + image_bytes]
    audio = data[HEADER.size + image_bytes :]
    if len(audio) != audio_bytes:
        raise ValueError("the frame is not complete")
    return {
        "frame_index": index,
        "last_action_id": action_id,
        "picture": np.asarray(Image.open(io.BytesIO(image))),
        "audio": np.frombuffer(audio, "<i2"),
    }


def read_message(text: str) -> tuple | None:
    """("action", id, action number) or ("reset", seed, None). Anything else is None."""

    def number(value):
        return type(value) is int and 0 <= value < LARGEST

    try:
        message = json.loads(text)
        kind = message["type"]
        if kind == "action" and message["action"] in ACTIONS and number(message["id"]):
            return "action", message["id"], ACTIONS.index(message["action"])
        if kind == "reset" and number(message["seed"]):
            return "reset", message["seed"], None
    except (ValueError, TypeError, KeyError):
        pass
    return None


class Pace:
    """The frame rate and the time of the model, over the last 5 seconds."""

    def __init__(self, window: float = 5.0):
        self.window, self.frames = window, deque()

    def frame(self, now: float, seconds: float) -> None:
        self.frames.append((now, seconds))
        while now - self.frames[0][0] > self.window + 1e-6:
            self.frames.popleft()

    def fps(self) -> float:
        if len(self.frames) < 2:
            return 0.0
        return (len(self.frames) - 1) / (self.frames[-1][0] - self.frames[0][0])

    def model_ms(self) -> float:
        return 1000 * float(np.median([seconds for _, seconds in self.frames or [(0, 0)]]))


def describe_scene(picture: np.ndarray) -> str:
    """Say in words what can be seen, and where."""
    size, parts = len(picture), []
    colors = np.array(list(SEEN.values()), float)
    apart = np.linalg.norm(picture[..., None, :] - colors, axis=-1)
    clear, nearest = apart.min(-1) < 60, apart.argmin(-1)  # blurred edges have no clear color
    for number, name in enumerate(SEEN):
        rows, columns = np.nonzero(clear & (nearest == number))
        if len(rows) * (32 / size) ** 2 < 8:  # only a speck
            continue
        up = ("top", "middle", "bottom")[int(rows.mean() * 3 // size)]
        side = ("left", "center", "right")[int(columns.mean() * 3 // size)]
        parts.append(f"{name}: {up} {side}")
    parts.sort(key=lambda part: not part.startswith("white"))  # your ball comes first
    return ", ".join(parts) or "nothing can be seen"


class Player:
    """One open page: its world, its newest action, and its messages."""

    def __init__(self, world, fps: float, busy: asyncio.Lock):
        self.world, self.fps, self.busy = world, fps, busy
        self.action = self.action_id = 0
        self.seed = None  # a new world was asked for

    async def listen(self, socket) -> None:
        """Take the newest key. Older ones are forgotten."""
        async for message in socket:
            known = read_message(message.data) if message.type == WSMsgType.TEXT else None
            if known and known[0] == "action":
                _, self.action_id, self.action = known
            elif known:
                self.seed = known[1]

    async def draw(self, index: int) -> tuple[bytes, np.ndarray, float]:
        """The next frame. The work runs in a thread, so the server can still listen."""
        async with self.busy:  # one model can draw only one frame at a time
            begin, action_id = time.perf_counter(), self.action_id
            if self.seed is not None or index == 0:
                seed, self.seed = self.seed or 0, None
                picture = await asyncio.to_thread(self.world.reset, seed)
            else:
                picture = await asyncio.to_thread(self.world.step, self.action)
            seconds = time.perf_counter() - begin
        return pack_frame(index, action_id, picture, self.world.heard), picture, seconds

    async def talk(self, socket) -> None:
        """Send frame after frame, not faster than the target. Never skip one."""
        pace, index = Pace(), 0
        due = told = time.perf_counter()
        while not socket.closed:
            data, picture, seconds = await self.draw(index)
            await socket.send_bytes(data)
            now, index = time.perf_counter(), index + 1
            pace.frame(now, seconds)
            if now - told >= 1:
                told = now
                numbers = {"fps": round(pace.fps(), 1), "model_ms": round(pace.model_ms(), 1)}
                await socket.send_json(
                    {"type": "stats", **numbers, "scene": describe_scene(picture)}
                )
            due = max(due + 1 / self.fps, now)  # too slow: go on at once, but do not hurry later
            await asyncio.sleep(due - now)


def make_app(make_world, fps: float = 10) -> web.Application:
    """The server. `make_world()` returns a new world for each player."""
    app, busy = web.Application(), asyncio.Lock()

    async def page(request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def live(request):
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden(text="Only the page of this server may play.")
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=4096)
        await socket.prepare(request)
        world = await asyncio.to_thread(make_world)
        player = Player(world, fps, busy)
        hello = {"size": world.settings.size, "fps_target": fps, "actions": list(ACTIONS)}
        hello |= {"audio_rate": world.audio_rate, "world": world.name}
        await socket.send_json({"type": "hello", **hello})
        tasks = [asyncio.create_task(job(socket)) for job in (player.listen, player.talk)]
        done, waiting = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)
        problems = [task.exception() for task in done if task.exception()]
        for problem in problems:
            if not socket.closed and not isinstance(problem, ConnectionError):
                await socket.send_json({"type": "error", "message": str(problem)})
                await socket.close(code=WSCloseCode.INTERNAL_ERROR)
        return socket

    app.add_routes([web.get("/", page), web.get("/ws", live)])
    return app
