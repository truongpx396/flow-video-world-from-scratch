"""Several objects that bounce off walls and off each other, with exact contact times.

All objects weigh the same and never turn. A contact swaps the parts of their speeds that point
from one object to the other. So the sums of all speeds and of all energies stay the same.
"""

import itertools

import numpy as np

from flowworld.world.render import SQUARE_HALF, TRIANGLE_TIP, extents

TINY = 1e-9
MOST_EVENTS = 2000  # far more than a real clip has


def corners(shape: str, radius: float) -> np.ndarray:
    """The corners of a shape around its center. A ball is a point with a thick skin."""
    if shape == "ball":
        return np.zeros((1, 2))
    if shape == "square":
        half = SQUARE_HALF * radius
        return np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    tip = TRIANGLE_TIP * radius
    side = tip * np.sqrt(3) / 2
    return np.array([[0, -tip], [side, tip / 2], [-side, tip / 2]])


def contact_shape(a: dict, b: dict) -> tuple[np.ndarray, float]:
    """The region that the center of `b`, seen from the center of `a`, can never enter.

    It is a polygon with a skin of constant thickness. The two objects touch exactly when the
    center of `b` lies on the outside of this skin.
    """
    sums = corners(a["shape"], a["radius"])[:, None] - corners(b["shape"], b["radius"])[None]
    skin = sum(thing["radius"] for thing in (a, b) if thing["shape"] == "ball")
    return hull(sums.reshape(-1, 2)), float(skin)


def hull(points: np.ndarray) -> np.ndarray:
    """The outer corners of a cloud of points, in order."""
    points = sorted(set(map(tuple, np.round(points, 9).tolist())))
    if len(points) < 3:
        return np.array(points)

    def half(path):
        chain = []
        for x, y in path:
            while len(chain) > 1:
                (ax, ay), (bx, by) = chain[-2:]
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > TINY:
                    break
                chain.pop()
            chain.append((x, y))
        return chain[:-1]

    return np.array(half(points) + half(points[::-1]))


def edges(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start, length, and outward direction of each edge."""
    along = np.roll(polygon, -1, axis=0) - polygon
    length = np.linalg.norm(along, axis=1)
    return along, length, np.stack([along[:, 1], -along[:, 0]], 1) / length[:, None]


def gap_to(outline: tuple[np.ndarray, float], offset) -> float:
    """The free space between two objects. Below 0, they overlap."""
    polygon, skin = outline
    offset = np.asarray(offset, dtype=np.float64)
    if len(polygon) == 1:
        return float(np.linalg.norm(offset - polygon[0]) - skin)
    along, length, out = edges(polygon)
    beyond = ((offset - polygon) * out).sum(1)
    if beyond.max() <= 0:
        return float(beyond.max() - skin)
    share = np.clip(((offset - polygon) * along).sum(1) / length**2, 0, 1)
    nearest = polygon + share[:, None] * along
    return float(np.linalg.norm(offset - nearest, axis=1).min() - skin)


def time_of_contact(outline, offset, speed) -> tuple[float, np.ndarray] | None:
    """When does a moving point reach the region? Returns the time and the direction outward."""
    polygon, skin = outline
    best = None
    if len(polygon) > 1:  # the flat sides
        along, length, out = edges(polygon)
        closing = out @ speed
        for k in np.flatnonzero(closing < -TINY):
            time = (skin - (offset - polygon[k]) @ out[k]) / closing[k]
            place = (offset + speed * time - polygon[k]) @ along[k] / length[k]
            if time > -1e-6 and -TINY <= place <= length[k] + TINY:
                best = min(best or (np.inf, None), (max(time, 0.0), out[k]), key=lambda x: x[0])
    if skin:  # the round corners
        a = speed @ speed
        for corner in polygon if a > TINY else ():
            b, c = (offset - corner) @ speed, (offset - corner) @ (offset - corner) - skin**2
            inside = b * b - a * c
            if b < -TINY and inside > 0:
                time = (-b - np.sqrt(inside)) / a
                if time > -1e-6 and (best is None or time < best[0]):
                    direction = offset + speed * time - corner
                    best = (max(time, 0.0), direction / np.linalg.norm(direction))
    return best


def simulate(objects: list[dict], start, velocity, size: int, frames: int):
    """Follow all objects from event to event. Returns positions, velocities, and contacts.

    Each contact is (time in frames, object numbers, closing speed).
    """
    reach = np.array([extents(thing["shape"], thing["radius"]) for thing in objects])
    low, high = reach[:, [0, 2]] - 0.5, size - 0.5 - reach[:, [1, 3]]
    pairs = {
        (i, j): contact_shape(objects[i], objects[j])
        for i, j in itertools.combinations(range(len(objects)), 2)
    }
    place, speed = np.array(start, dtype=float), np.array(velocity, dtype=float)
    positions, velocities, contacts = [place.copy()], [speed.copy()], []
    now = 0.0
    for _ in range(MOST_EVENTS):
        time, event = next_event(place, speed, low, high, pairs)
        while len(positions) < frames and len(positions) <= now + time:
            positions.append(place + speed * (len(positions) - now))
            velocities.append(speed.copy())
        if len(positions) == frames:
            return np.stack(positions), np.stack(velocities), contacts
        now, place = now + time, place + speed * time
        contacts.append((now, *bounce_apart(speed, event)))
    raise RuntimeError("too many contacts in one clip")


def play(objects: list[dict], start, velocity, size: int, frames: int, moves=None, meet=True):
    """Like `simulate`, but the last object can be yours: `moves[t]` is its speed after frame t.

    Your object stops at walls. If it meets another one, the other one flies straight away from
    it, as fast as before. Yours is pushed back until the next frame. So nobody can press an
    object flat against a wall. Without `meet`, objects pass in front of each other.
    """
    reach = np.array([extents(thing["shape"], thing["radius"]) for thing in objects])
    low, high = reach[:, [0, 2]] - 0.5, size - 0.5 - reach[:, [1, 3]]
    yours = None if moves is None else len(objects) - 1
    pairs = {
        (i, j): contact_shape(objects[i], objects[j])
        for i, j in itertools.combinations(range(len(objects)) if meet else (), 2)
    }
    place, speed = np.array(start, dtype=float), np.zeros((len(objects), 2))
    speed[: len(velocity)] = velocity
    positions, velocities, contacts = [], [], []
    for t in range(frames):
        if yours is not None:
            at_wall = np.where(
                moves[t] > 0, place[yours] >= high[yours], place[yours] <= low[yours]
            )
            speed[yours] = np.where(at_wall, 0, moves[t])
        positions.append(place.copy())
        velocities.append(speed.copy())
        if t + 1 == frames:
            return np.stack(positions), np.stack(velocities), contacts
        left = 1.0  # the rest of this frame
        for _ in range(MOST_EVENTS):
            time, event = next_event(place, speed, low, high, pairs)
            if time > left + 1e-9:  # at the very end, it still belongs to this frame
                break
            left, place = left - time, place + speed * time
            contacts.append((t + 1 - left, *meet_yours(speed, event, yours)))
        else:
            raise RuntimeError("too many contacts in one frame")
        place = np.clip(place + speed * left, low, high)


def meet_yours(speed, event, yours) -> tuple[list[int], float]:
    """Change the speeds at a contact. Your object follows its own rules."""
    who, direction = event
    if yours not in who:
        return bounce_apart(speed, event)
    if len(who) == 1:  # a wall stops your object
        closing = abs(float(speed[yours, direction]))
        speed[yours, direction] = 0
        return list(who), closing
    other = who[0]  # yours is always the last one, so `direction` points from the other to yours
    closing = float((speed[other] - speed[yours]) @ direction)
    fast = np.linalg.norm(speed[other])
    speed[other], speed[yours] = -fast * direction, fast * direction
    return list(who), closing


def next_event(place, speed, low, high, pairs):
    """The next contact: its time from now, the objects, and the direction between them."""
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = np.where(speed > 0, (high - place) / speed, (low - place) / speed)
    wall = np.where(speed == 0, np.inf, np.maximum(wall, 0))
    k, axis = np.unravel_index(wall.argmin(), wall.shape)
    time, event = float(wall[k, axis]), ((int(k),), int(axis))
    for (i, j), outline in pairs.items():
        hit = time_of_contact(outline, place[j] - place[i], speed[j] - speed[i])
        if hit and hit[0] < time:
            time, event = float(hit[0]), ((i, j), hit[1])
    return time, event


def bounce_apart(speed, event) -> tuple[list[int], float]:
    """Change the speeds at a contact. Returns the objects and their closing speed."""
    who, direction = event
    if len(who) == 1:  # a wall turns one direction around
        speed[who[0], direction] *= -1
        return list(who), abs(float(speed[who[0], direction]))
    i, j = who
    closing = float((speed[i] - speed[j]) @ direction)
    speed[i] -= closing * direction
    speed[j] += closing * direction
    return [i, j], closing
