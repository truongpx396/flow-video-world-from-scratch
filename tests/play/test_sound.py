"""Sound in the live demo: the right numbers arrive, and the page marks each impact."""

import asyncio
import json

import numpy as np
import pytest
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from flowworld.core.config import WorldSettings
from flowworld.play.server import PAGE, make_app, unpack_frame
from flowworld.play.worlds import RealWorld
from flowworld.world.clip import make_clip
from flowworld.world.sound import sound_starts

LOUD = WorldSettings(features=["actions", "sound"], frames=40)


@pytest.mark.parametrize("seed", range(4))
def test_the_pieces_make_the_sound_of_a_whole_clip(seed):
    clip, world = make_clip(seed, LOUD.features, LOUD), RealWorld(LOUD)
    world.reset(seed)
    assert not world.heard.any()  # nothing has happened before the first picture
    pieces = []
    for action in clip.actions[:-1]:
        world.step(action)
        pieces.append(world.heard)
    sound = np.concatenate(pieces)
    assert len(sound) == 39 * 1600 and clip.impacts
    assert np.abs(sound - clip.audio[: len(sound)]).max() < 0.01
    assert len(sound_starts(sound)) == len(sound_starts(clip.audio[: len(sound)]))


def test_a_new_world_forgets_the_old_tones():
    world = RealWorld(LOUD)
    while not world.heard.any():
        world.step(1)
    world.reset(1)
    assert not world.heard.any() and not world.impacts


def talk(settings, count=30):
    """Hold the up key, and collect the first message and some frames."""

    async def session():
        async with (
            TestClient(TestServer(make_app(lambda: RealWorld(settings), 60))) as client,
            client.ws_connect("/ws") as socket,
        ):
            hello, frames = json.loads((await socket.receive()).data), []
            await socket.send_json({"type": "action", "id": 1, "action": "up"})
            while len(frames) < count:
                message = await socket.receive()
                if message.type == WSMsgType.BINARY:
                    frames.append(unpack_frame(message.data))
            return hello, frames

    return asyncio.run(asyncio.wait_for(session(), timeout=30))


def test_the_server_sends_sound_with_every_picture():
    hello, frames = talk(LOUD)
    assert hello["audio_rate"] == 16_000
    assert {len(frame["audio"]) for frame in frames} == {1600}  # 0.1 seconds
    assert max(np.abs(frame["audio"]).max() for frame in frames) > 3000  # the ball hit the edge


def test_a_world_without_sound_says_so():
    hello, frames = talk(WorldSettings(features=["actions"]), count=3)
    assert hello["audio_rate"] is None
    assert all(len(frame["audio"]) == 0 for frame in frames)


def test_the_page_can_show_what_others_hear():
    text = PAGE.read_text(encoding="utf-8")
    assert 'id="impact"' in text and 'id="mute"' in text
    assert "canvas.impact" in text  # a frame around the picture, not only a sound
