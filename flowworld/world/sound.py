"""The sound of the Practice World: one short tone for each impact.

The shape of an object gives the pitch, and the speed of the impact gives the loudness. A tone
starts at the exact moment of the contact, and not at the next frame.
"""

import wave
from pathlib import Path

import numpy as np

PITCH = {"ball": 880.0, "triangle": 587.0, "square": 392.0}  # vibrations per second (hertz)
SOFTEST = 0.4  # pixels per frame. A slower touch makes no sound, because nobody can see it
LOUDEST = 4.0  # at this speed or above, an impact has the full loudness
FADE = 0.06  # after so many seconds, about a third of the tone is left
LENGTH = 0.5  # seconds until the tone is over


def loudness(speed: float, size: int = 32) -> float:
    """0.2 for the softest touch that we can hear, and 0.8 for the hardest one."""
    speed = speed * 32 / size
    if speed < SOFTEST:
        return 0.0
    return 0.2 + 0.6 * min(1.0, (speed - SOFTEST) / (LOUDEST - SOFTEST))


def tone(pitch: float, seconds: np.ndarray) -> np.ndarray:
    """A tone that starts at 0 seconds and fades away. Before, there is silence."""
    after = np.maximum(seconds, 0)
    shape = np.sin(2 * np.pi * pitch * after) + 0.3 * np.sin(4 * np.pi * pitch * after)
    return np.where(seconds >= 0, shape / 1.2 * np.exp(-after / FADE), 0)


def make_sound(impacts: list[dict], objects: list[dict], samples: int, rate: int, size: int = 32):
    """The sound [samples] of all impacts. When two objects meet, we hear both of them."""
    sound = np.zeros(samples)
    for hit in impacts:
        first = int(np.ceil(hit["time_s"] * rate - 1e-6))
        part = slice(first, min(samples, first + int(LENGTH * rate)))
        seconds = np.arange(part.start, max(part.start, part.stop)) / rate - hit["time_s"]
        for number in hit["objects"]:
            pitch = PITCH[objects[number]["shape"]]
            share = loudness(hit["speed"], size) / len(hit["objects"])
            sound[part] += share * tone(pitch, seconds)
    return np.clip(sound, -1, 1).astype(np.float32)


def sound_starts(sound: np.ndarray, rate: int = 16_000) -> np.ndarray:
    """The moments, in seconds, at which a new tone begins. Finds it from the sound alone."""
    hop = rate // 500  # pieces of 2 milliseconds
    level = np.abs(sound[: len(sound) // hop * hop]).reshape(-1, hop).max(1)
    before = np.concatenate([np.zeros(8), level])
    starts, i = [], 0
    while i < len(level):
        quiet = before[i : i + 8].max()  # the 16 milliseconds before this piece
        loud = level[i : i + 3].max()
        if loud - quiet > 0.08 and level[i] > quiet + 0.3 * (loud - quiet):
            edge = quiet + 0.2 * (loud - quiet)
            starts.append((i * hop + int(np.argmax(np.abs(sound[i * hop :]) > edge))) / rate)
            i += 15  # the same tone cannot start again within 30 milliseconds
        else:
            i += 1
    return np.array(starts)


def pitch_of(sound: np.ndarray, start: float = 0.0, rate: int = 16_000) -> float:
    """The strongest pitch in the 80 milliseconds after `start` seconds, in hertz."""
    first = int(start * rate)
    piece = np.asarray(sound[first : first + rate * 80 // 1000], dtype=float)
    if len(piece) < 2 or not piece.any():
        return 0.0
    strength = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), 8 * len(piece)))
    return float(strength.argmax() * rate / (8 * len(piece)))


def fit_tones(sound: np.ndarray, shape: str, rate: int = 16_000) -> np.ndarray:
    """The clean tones of this shape that explain the sound best. Only the starts are fixed."""
    now, parts = np.arange(len(sound)) / rate, []
    for start in sound_starts(sound, rate):
        after = np.maximum(now - start, 0)
        fade = np.where(now >= start, np.exp(-after / FADE), 0)
        for pitch in (PITCH[shape], 2 * PITCH[shape]):  # the tone and its overtone
            turns = 2 * np.pi * pitch * after
            parts += [fade * np.sin(turns), fade * np.cos(turns)]
    if not parts:
        return np.zeros(len(sound))
    parts = np.stack(parts, axis=1)
    return parts @ np.linalg.lstsq(parts, np.asarray(sound, dtype=float), rcond=None)[0]


def score_tones(sounds, shapes: list[str], rate: int = 16_000) -> dict[str, float]:
    """Are these the tones that we asked for? 1 is best.

    `pitch`: how many sounds have the right pitch at their first start. `clean`: how much of each
    sound is a tone of this pitch that starts sharply and fades away, and not noise.
    """
    pitch, clean = [], []
    for sound, shape in zip(sounds, shapes, strict=True):
        sound, starts = np.asarray(sound, dtype=float), sound_starts(np.asarray(sound), rate)
        heard = pitch_of(sound, starts[0], rate) if len(starts) else 0.0
        pitch.append(abs(heard / PITCH[shape] - 1) < 0.05)
        rest = ((sound - fit_tones(sound, shape, rate)) ** 2).sum()
        clean.append(max(0.0, 1 - rest / max((sound**2).sum(), 1e-9)) if len(starts) else 0.0)
    return {"pitch": float(np.mean(pitch)), "clean": float(np.mean(clean))}


def save_wav(path: str | Path, sound: np.ndarray, rate: int = 16_000) -> None:
    """Save a sound as a file that every player can open."""
    numbers = np.rint(np.clip(np.asarray(sound), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(numbers.tobytes())
