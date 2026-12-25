# Contract: Practice World

A small, deterministic world that produces video with known answers. Code: `flowworld/world/`. It uses NumPy only, works offline, and has its own tests, because every score depends on it (Principle V).

## Levels

| Level | Feature name | Adds | First used |
|---|---|---|---|
| 1 | (none) | One moving object that bounces off walls | ch05 |
| 2 | `collisions` | Several objects that collide | ch07 |
| 3 | `hiding` | A wall that hides objects | ch13 |
| 4 | `actions` | One extra object the learner controls: `none, up, down, left, right` | ch12 |
| 5 | `sound` | A sound at every impact. Pitch depends on the object, loudness on impact speed | ch15 |

**Levels are the teaching order. Settings list features instead**, so any of them can be combined (FR-023):

- `features = []` is level 1.
- `features = ["actions"]` is one free object and one controlled object.
- `features = ["collisions", "hiding", "actions", "sound"]` is the capstone world.

An unknown feature name is an error. Without `collisions`, objects pass in front of each other, and `visible` records it. Chapters 02 to 04 use 2D points and single frames.

## Defaults

| Setting | Laptop | Baseline |
|---|---|---|
| Frame size | 32×32 color | 64×64 color |
| Clip length | 16 frames | 32 frames |
| Frame rate | 10 per second | 10 per second |
| Sound | 16,000 samples per second, mono | same |

## Clip record

`make_clip(seed, features, settings) -> Clip`. Every field is always present: without `actions`, all actions are `none`, and without `sound`, the audio is silent. The same arguments give identical arrays on the same platform, and pixel values within 1/255 across platforms.

| Field | Shape or type | Meaning |
|---|---|---|
| `frames` | `uint8 [T, H, W, 3]` | the video |
| `positions` | `float32 [T, K, 2]` | object centers in pixels |
| `velocities` | `float32 [T, K, 2]` | pixels per frame |
| `visible` | `float32 [T, K]` | visible fraction of each object, 0 to 1 |
| `objects` | list of `{shape, color, radius}` | what each object is |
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
| `action` | Does the controlled object move as commanded? | ch12 |
| `memory` | After hiding, does the object return with the right look and place? | ch13 |
| `drift` | How do the other scores change per 10 seconds of video? | ch13 |
| `sync_ms` | Average gap between a visible impact and its sound, in milliseconds | ch16 |

## Rules

- **Color is never the only clue (FR-065).** Object colors come from a small fixed set. A test simulates common kinds of color blindness and checks that every pair still looks different. Objects in the same clip also differ in shape.
- **Scorers are tested on real clips first.** On true clips, every 0-to-1 score is at least 0.99 and `sync_ms` is at most 20.
- **Scorers are tested on broken clips too.** Frozen, melting, wrong-color, teleporting, and late-sound clips must each fail the matching score.
- **`speed_ratio` is always shown with `motion`**, because a frozen object also moves "in a straight line".
- **Scores work when features are combined.** `motion` and `speed_ratio` use only the objects the learner does not control. `sync_ms` counts only impacts that can be seen. Tests cover the world with every feature on.
- **`sync_ms` finds impacts from fitted paths, not from the nearest frame.** One frame lasts 100 ms, which is as large as the whole target, so frame-level timing is too coarse.
- **`sync_ms` is measured both ways:** from each visible impact to the nearest sound, and from each sound to the nearest visible impact. Otherwise, noise gets a good score, because it has a sound near every impact. A missing partner counts as 500 ms, and a clip without a clear object has no visible impacts. Sounds within 150 ms of the start or end are left out of the second way, because an impact there cannot be fitted.
