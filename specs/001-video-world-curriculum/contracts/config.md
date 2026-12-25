# Contract: Settings Files

Settings are TOML files read into plain Python dataclasses (`flowworld/core/config.py`). Comments explain every value, because learners read these files.

```toml
# chapters/ch12_actions/configs/laptop.toml
[run]
seed = 0
max_hours = 3.0            # training stops cleanly at this limit and saves

[world]                    # Practice World (contracts/practice-world.md)
features = ["actions"]     # any of: collisions, hiding, actions, sound
size = 32
frames = 16

[model]
width = 192
depth = 6
heads = 6
patch = 4
attention = "split"        # full | split (space, then time)
causal = true
space = "pixels"           # pixels | latent
conditions = ["action"]    # label | text | image | action
sound = "none"             # none | two-stream | one-stream

[flow]
time_sampling = "logit-normal"
frame_noise = "per-frame"  # shared | per-frame (Diffusion Forcing)
steps = 20                 # sampling steps
guidance = 1.5

[train]
steps = 8000
batch = 32
optimizer = "adamw"        # adamw | muon+adamw
lr = 1e-3
precision = "auto"         # auto uses the fastest setting measured for this device
start_from = "ch11/causal" # optional checkpoint id

[log]
sample_every_minutes = 5
save_every_minutes = 5
```

## Rules

- A chapter shows only the sections it uses. Unknown keys are errors.
- A file may use `extends = "laptop.toml"`, one level only.
- `run.seed` is required. The fully resolved settings are saved with every checkpoint.
- **Flow time is fixed for the whole course:** `t = 0` is noise, `t = 1` is data, `x_t = (1 - t) * noise + t * data`, and the model predicts `data - noise`. It is not a setting. `docs/conventions.md` translates it to other codebases (FR-019).
- `causal = true` with `attention = "split"` masks only the time layers. With `sound` on, the sound stream is masked over time as well.
- Pretrained parts are named `reused:<id>` and must be listed in `flowworld/components.toml` with a license. If the optional `compare` packages are missing, the run stops and says how to install them.
