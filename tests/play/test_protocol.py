"""The messages between the server and the page (contracts/live-demo.md)."""

import asyncio
import io
import json
import re
import struct
from pathlib import Path

import numpy as np
import pytest
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import flowworld.play
from flowworld.core.config import WorldSettings
from flowworld.play.server import (
    HEADER,
    Pace,
    describe_scene,
    make_app,
    pack_frame,
    read_message,
    unpack_frame,
)
from flowworld.play.worlds import RealWorld
from flowworld.world.clip import make_clip
from flowworld.world.colors import WALL

SETTINGS = WorldSettings(features=["actions"])


def run(play, make_world=lambda: RealWorld(SETTINGS), fps=50):
    """Start a server, open its page as a player, and let `play` talk to it."""

    async def session():
        async with TestClient(TestServer(make_app(make_world, fps))) as client:
            return await asyncio.wait_for(play(client), timeout=30)

    return asyncio.run(session())


async def next_of(socket, kind):
    """Wait for the next message of one kind, and skip the others."""
    while True:
        message = await socket.receive()
        assert message.type in (WSMsgType.TEXT, WSMsgType.BINARY), message
        if kind == "frame" and message.type == WSMsgType.BINARY:
            return unpack_frame(message.data)
        if message.type == WSMsgType.TEXT and json.loads(message.data)["type"] == kind:
            return json.loads(message.data)


def test_the_header_has_16_bytes_in_the_agreed_order():
    picture = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    data = pack_frame(7, 3, picture)
    assert HEADER.size == 16
    index, action, image_bytes, audio_bytes = struct.unpack("<4I", data[:16])
    assert (index, action, audio_bytes) == (7, 3, 0)
    assert len(data) == 16 + image_bytes
    shown = np.asarray(Image.open(io.BytesIO(data[16:])))
    assert np.array_equal(shown, picture)  # PNG loses nothing


def test_sound_travels_behind_the_picture():
    picture, sound = np.zeros((4, 4, 3), np.uint8), np.array([0, -1.0, 0.5, 2.0], np.float32)
    frame = unpack_frame(pack_frame(1, 2, picture, sound))
    assert frame["audio"].tolist() == [0, -32767, 16384, 32767]  # too loud is cut off
    assert np.array_equal(frame["picture"], picture)


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"type":"action","id":17,"action":"left"}', ("action", 17, 3)),
        ('{"type":"action","id":18,"action":"none"}', ("action", 18, 0)),
        ('{"type":"reset","seed":3}', ("reset", 3, None)),
    ],
)
def test_good_messages(text, expected):
    assert read_message(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "hello",
        "[]",
        "{}",
        '{"type":"action","id":1,"action":"jump"}',
        '{"type":"action","id":-1,"action":"up"}',
        '{"type":"action","id":"1","action":"up"}',
        '{"type":"action","id":true,"action":"up"}',
        '{"type":"action","id":4294967296,"action":"up"}',
        '{"type":"reset","seed":-1}',
        '{"type":"reset"}',
        '{"type":"quit"}',
    ],
)
def test_bad_messages_are_ignored(text):
    assert read_message(text) is None


def test_hello_comes_first():
    async def play(client):
        async with client.ws_connect("/ws") as socket:
            return json.loads((await socket.receive()).data)

    hello = run(play, fps=10)
    assert hello == {
        "type": "hello",
        "size": 32,
        "fps_target": 10,
        "actions": ["none", "up", "down", "left", "right"],
        "audio_rate": None,
        "world": "the real Practice World, without a model",
    }


def test_an_action_comes_back_with_the_first_frame_that_used_it():
    async def play(client):
        async with client.ws_connect("/ws") as socket:
            before = await next_of(socket, "frame")
            await socket.send_json({"type": "action", "id": 41, "action": "up"})
            frames = [before]
            while frames[-1]["last_action_id"] != 41:
                frames.append(await next_of(socket, "frame"))
            frames.append(await next_of(socket, "frame"))
            return frames

    frames = run(play)
    assert [f["frame_index"] for f in frames] == list(range(len(frames)))  # no frame is skipped
    assert {f["last_action_id"] for f in frames[:-2]} == {0}
    assert frames[-1]["last_action_id"] == 41  # the action goes on until the next one


def test_the_action_moves_the_ball():
    def height(picture):
        white = (picture.min(-1) > 200).nonzero()
        return white[0].mean()

    async def play(client):
        async with client.ws_connect("/ws") as socket:
            heights = []
            for number, action in enumerate(("down", "up"), start=1):
                await socket.send_json({"type": "action", "id": number, "action": action})
                for _ in range(25):  # long enough to reach the edge
                    frame = await next_of(socket, "frame")
                heights.append(height(frame["picture"]))
            return heights

    low, high = run(play)
    assert low > 24 and high < 7


def test_reset_starts_the_asked_world_and_keeps_counting():
    async def play(client):
        async with client.ws_connect("/ws") as socket:
            for _ in range(3):
                last = await next_of(socket, "frame")
            await socket.send_json({"type": "reset", "seed": 5})
            real, frames = RealWorld(SETTINGS).reset(5), [last]
            while not np.array_equal(frames[-1]["picture"], real):
                frames.append(await next_of(socket, "frame"))
            return frames

    frames = run(play)
    indices = [frame["frame_index"] for frame in frames]
    assert indices == list(range(indices[0], indices[0] + len(indices)))


def test_stats_come_every_second_with_a_scene_in_words():
    async def play(client):
        async with client.ws_connect("/ws") as socket:
            return await next_of(socket, "stats")

    stats = run(play, fps=20)
    assert 10 < stats["fps"] < 30 and stats["model_ms"] >= 0
    assert "white" in stats["scene"]


def test_a_broken_message_does_not_end_the_game():
    async def play(client):
        async with client.ws_connect("/ws") as socket:
            await socket.send_str("nonsense")
            await socket.send_bytes(b"\x00")
            await next_of(socket, "frame")
            await next_of(socket, "frame")
            return True

    assert run(play)


def test_another_website_cannot_play():
    async def play(client):
        there = {"Origin": "https://evil.example"}
        here = {"Origin": f"http://{client.host}:{client.port}"}
        answer = await client.get("/ws", headers=there)
        async with client.ws_connect("/ws", headers=here) as socket:
            return answer.status, (await next_of(socket, "frame"))["frame_index"]

    assert run(play) == (403, 0)


def test_a_broken_world_is_explained_to_the_player():
    class Broken(RealWorld):
        def step(self, action):
            raise RuntimeError("the model melted")

    async def play(client):
        async with client.ws_connect("/ws") as socket:
            return await next_of(socket, "error")

    assert "the model melted" in run(play, lambda: Broken(SETTINGS))["message"]


def test_the_page_is_one_file_without_links_to_other_sites():
    async def play(client):
        answer = await client.get("/")
        return answer.status, answer.headers["Content-Type"], await answer.text()

    status, kind, page = run(play)
    assert status == 200 and kind.startswith("text/html")
    assert "http://" not in page and "https://" not in page
    for part in ('lang="en"', "aria-live", "<canvas", "role="):
        assert part in page


def test_the_page_works_without_a_mouse_and_without_color():
    """What a program can check of FR-065. A person with a screen reader must try the rest."""
    page = Path(flowworld.play.__file__).with_name("page.html").read_text("utf-8")
    canvas = re.search(r"<canvas[^>]*>", page)[0]
    assert 'role="application"' in canvas and 'tabindex="0"' in canvas  # the arrow keys arrive
    assert 'aria-label="' in canvas and 'aria-describedby="scene"' in canvas
    for action in ("up", "down", "left", "right"):
        assert f'data-action="{action}" aria-label="{action}" aria-pressed="false"' in page
    assert 'addEventListener("click", event' in page  # Enter, Space, and screen readers
    assert "outline" in re.search(r"button\.on \{[^}]*\}", page)[0]  # not only another color


def test_the_frame_rate_is_the_average_over_five_seconds():
    pace = Pace()
    for tick in range(100):  # 10 frames per second for 10 seconds
        pace.frame(tick / 10, 0.02)
    assert pace.fps() == pytest.approx(10)
    assert pace.model_ms() == pytest.approx(20)
    for tick in range(1, 21):  # then 4 frames per second for 5 seconds
        pace.frame(9.9 + tick / 4, 0.25)
    assert pace.fps() == pytest.approx(4)


def test_the_scene_in_words():
    picture = np.zeros((32, 32, 3), np.uint8)
    assert describe_scene(picture) == "nothing can be seen"
    picture[2:8, 2:8] = 240
    picture[14:20, 24:30] = (230, 60, 50)
    assert describe_scene(picture) == "white: top left, red: middle right"
    picture[:, 12:20] = WALL
    assert describe_scene(picture) == "white: top left, red: middle right, wall: middle center"


def test_the_scene_names_only_what_is_there():
    settings = WorldSettings(features=["hiding", "actions"])
    for seed in range(40):
        clip = make_clip(seed, settings.features, settings)
        there = {thing["color"] for thing in clip.objects} | {"wall"}
        for picture, visible in zip(clip.frames, clip.visible, strict=True):
            named = {part.split(":")[0] for part in describe_scene(picture).split(", ")}
            assert "wall" in named and named <= there
            assert "white" in named or visible[-1] < 0.7  # your ball can be behind the wall
