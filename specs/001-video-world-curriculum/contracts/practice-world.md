# Contract: Practice World

A small, deterministic world that produces video with known answers. Code: `flowworld/world/`. It uses NumPy only, works offline, and has its own tests, because every score depends on it (Principle V).

## Levels

| Level | Feature name | Adds | First used |
|---|---|---|---|
| 1 | (none) | One moving object that bounces off walls | ch05 |
| 2 | `collisions` | Several objects that collide | ch07 |
| 3 | `hiding` | A wall in the middle that hides objects | ch13 |
| 4 | `actions` | One extra object the learner controls: `none, up, down, left, right` | ch12 |
| 5 | `sound` | A sound at every impact. Pitch depends on the object, loudness on impact speed | ch15 |

**Levels are the teaching order. Settings list features instead**, so any of them can be combined (FR-023):

- `features = []` is level 1.
- `features = ["actions"]` is one free object and one controlled object. The controlled one is always a white ball, and always the last object.
- `features = ["collisions", "hiding", "actions", "sound"]` is the capstone world.

**When the controlled object meets another one** (`collisions` with `actions`), the other one flies straight away from it, as fast as before. The controlled one is pushed back until the next frame. So nobody can press an object flat against a wall, and the free objects keep their energy.

**With `sound`, every impact is one short tone.** The pitch depends on the shape: 880 Hz for a ball, 587 Hz for a triangle, and 392 Hz for a square. When two objects meet, both sound. Faster impacts are louder, and very soft touches (below 0.4 pixels per frame, in a 32-pixel world) are silent. Sound never changes the picture: the same seed gives the same frames with and without it.

**With `hiding`, all objects are small enough to disappear behind the wall.** Every object starts in the open.

An unknown feature name is an error. Without `collisions`, objects pass in front of each other, and `visible` records it. Chapters 02 to 04 use 2D points and single frames.

## Defaults

| Setting | Laptop | Baseline |
|---|---|---|
| Frame size | 32×32 color | 64×64 color |
| Clip length | 16 frames | 32 frames |
| Frame rate | 10 per second | 10 per second |
| Sound | 16,000 samples per second, mono | same |

## Clip record

`make_clip(seed, features, settings, actions=None) -> Clip`. With `actions`, the same seed starts with the same picture, but the controlled object does what you say. Without it, a random player holds each button for a few frames. Every field is always present: without `actions`, all actions are `none`, and without `sound`, the audio is silent. The same arguments give identical arrays on the same platform, and pixel values within 1/255 across platforms.

| Field | Shape or type | Meaning |
|---|---|---|
| `frames` | `uint8 [T, H, W, 3]` | the video |
| `positions` | `float32 [T, K, 2]` | object centers in pixels |
| `velocities` | `float32 [T, K, 2]` | pixels per frame |
| `visible` | `float32 [T, K]` | visible fraction of each object, 0 to 1 |
| `objects` | list of `{shape, color, radius}` | what each object is. The controlled one also has `yours: true` |
| `wall` | `(first, after)` | the pixel columns of the wall, or `(0, 0)` |
| `actions` | `int64 [T]` | the action applied between frame `t` and `t+1` |
| `caption` | `str` | for example "a red ball and a blue square, fast" |
| `impacts` | list of `{time_s, objects, speed}` | exact moments of contact, finer than one frame |
| `audio` | `float32 [T × 1600]` | sound, aligned to frame 0 |

## Scores

`score(clip_or_frames, expected) -> dict`. All values run from 0 to 1 unless a unit is given.

| Score | Question it answers | Introduced |
|---|---|---|
| `shape` | Is the object the right shape and color in every frame? | ch06 |
| `steady` | Does its size stay the same over time? | ch06 |
| `motion` | Away from contacts, does it move in a straight line at constant speed? | ch06 |
| `speed_ratio` | Average speed divided by the real average (1 is ideal, near 0 means frozen) | ch06 |
| `prompt` | Do count, color, shape, and speed match the caption? `score_prompt(frames, caption)` gives it, because it needs no other facts about the clip | ch10 |
| `action` | Does the controlled object move as commanded? Steps next to a contact or behind the wall do not count | ch12 |
| `memory` | After hiding, does the object return with the right look and place? Left out if nothing returns | ch13 |
| `drift` | How do the other scores change per 10 seconds of video? The unit is points per 10 seconds, and below 0 means worse. `score_over_time` gives the curves, and `drift` their slope | ch13 |
| `variety`, `travel` | How different are many videos from the same first picture, and how far does the free object go? 1 means as much as in the real world. `variety(videos, expected)` gives both, for worlds with one free object and no wall | ch14 |
| `sync_ms` | Average gap between a visible impact and its own sound, in milliseconds. `score_sound(clips, sounds, expected)` gives it, because it needs many clips. `impacts_seen` tells how many impacts it used | ch16 |
| `pitch`, `clean` | For single tones, from `score_tones(sounds, shapes)` in `flowworld/world/sound.py`: how many have the right pitch, and how much of each sound is a clean tone and not noise | ch15 |

## Rules

- **Color is never the only clue (FR-065).** Object colors come from a small fixed set. A test simulates common kinds of color blindness and checks that every pair still looks different. Objects in the same clip also differ in shape.
- **Scorers are tested on real clips first.** On true clips, every 0-to-1 score is at least 0.99 and `sync_ms` is at most 20.
- **Scorers are tested on broken clips too.** Frozen, melting, wrong-color, teleporting, and late-sound clips must each fail the matching score.
- **What we cannot see is not judged.** Frames in which an object touches the wall or is behind it count for no score except `memory`. An object that has been gone for more than 2 seconds counts as lost, unless the true object is hidden, too.
- **A hidden contact excuses a turn, never a jump.** Next to the wall, an object may have hit something that we cannot see. But no contact makes an object faster than 4.5 pixels per frame, in a 32-pixel world, so a faster step always counts as wrong.
- **`speed_ratio` is always shown with `motion`**, because a frozen object also moves "in a straight line".
- **Scores work when features are combined.** `motion` and `speed_ratio` use only the objects the learner does not control. `sync_ms` counts only impacts that can be seen. Tests cover the world with every feature on.
- **`sync_ms` finds impacts from fitted paths, not from the nearest frame.** One frame lasts 100 ms, which is as large as the whole target, so frame-level timing is too coarse.
- **`sync_ms` gives each impact a sound of its own.** The closest pairs go first, and `sync_ms` is the average distance over all impacts and all sounds. An impact without a sound counts as 500 ms, and so does a sound without an impact. With "the nearest sound" alone, noise scored 71 ms in a busy world, because it has a sound near everything. Two impacts within 50 ms may share a sound, because we hear only one. Without any impact, or without any sound, `sync_ms` is 500.
- **`sync_ms` does not ask for what cannot be seen.** A sound needs no impact when it lies within 150 ms of the start or end of the clip, near a moment when an object is hidden, or where the path shows that something happened, but not exactly when. On 60 real clips of each world, the right sounds score at most 9 ms. Noise, the sounds of another clip, and sounds that are 150 ms late all score more than 120 ms.
