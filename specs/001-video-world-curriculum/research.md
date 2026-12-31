# Phase 0 Research: Flow-Video-World-from-Scratch

**Date**: 2026-12-24 | **Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

Every decision below says what was chosen, why, and what else was considered. Evidence is labeled:

- **Measured**: we ran it. See [Trial measurements](#trial-measurements).
- **Cited**: from an outside source, with a link.
- **Open**: not known yet. A trial in [plan.md](./plan.md#trials) answers it.

## Trial measurements

Throwaway code on an Apple M4 Pro with 24 GB, torch 2.16.0, Apple graphics (MPS). These are **feasibility checks, not course results**, and must not be quoted in chapters. This is also the course's reference laptop. Course runs must stay under 16 GB of total memory use, and these tests did not check that.

**Full against split attention.** Steps of the two versions alternated in one 40-second run, so other programs affected both equally. Width 192, 6 layers, 3.0M parameters, 16 frames of 32×32, patch 4 (1,024 tokens), batch 8, 189 pairs.

| Version | Median training step |
|---|---|
| Full space-time attention | 140 ms |
| Split attention (space, then time) | 64 ms |
| **Full ÷ split** | **2.18** (middle half of pairs: 2.14 to 2.21) |

An earlier run of the same test gave 2.1 (161 pairs, middle half 2.04 to 2.14), so the result repeats.

**Other timings.** One run each, and other programs may have been using the machine. Treat these as rough.

| Setup | Result |
|---|---|
| Split, width 192, 6 layers, patch 4, batch 32 | 263 ms per step, 122 clips/s |
| Split, width 256, 8 layers, patch 4, batch 32 | 535 ms per step, 60 clips/s |
| Split, width 256, 8 layers, 64×64, patch 8, batch 16 | 263 ms per step, 61 clips/s |
| Full, width 256, 8 layers, normal precision | 1127 ms per step |
| The same with 16-bit (bf16) autocast | 1133 ms per step: no gain |
| Making Practice World clips (level 1) | about 9,800 clips/s |
| Playing, width 256, 8 layers, 32×32, 4 steps per frame | 36 frames/s |
| Playing, width 384, 12 layers, 64×64, 4 steps per frame | 14 frames/s |

The playing rows used an **untrained** network that recomputed a 16-frame window at every step. They exclude display, sound, and decoding.

**Training trial: inconclusive.** A 3.0M-parameter split model was meant to train for 10 minutes. The computer was overloaded by other programs (load average 104, almost all swap in use), so it had done only 356 steps after 2.5 minutes and was stopped early.

| At step 356 | Generated clips | Real clips |
|---|---|---|
| Right color | 0.98 | 1.0 |
| Round shape | 0.0 | 1.0 |
| Straight motion | 0.015 | 1.0 |

Three lessons came out of it:

- The clips show scattered fragments in the right color, not balls. The low scores are therefore correct. Removing the faint background before scoring did not change that.
- Loss had already fallen to 0.056 while the clips were still wrong. This supports the rule to look at samples, not only loss.
- One scorer first failed 25% of the frames in *real* clips because its tolerance was too tight. This is why the [Practice World contract](./contracts/practice-world.md) tests scorers on real clips first.

**Whether a laptop can train a good chapter 05 model within 10 hours is still open** (trial T1).

## Decisions

### D1. Language, framework, and packages

- **Decision**: Python 3.12 and plain PyTorch, managed by `uv` with a committed lockfile. Core packages: `torch`, `numpy`, `pillow`, `safetensors`, `matplotlib`. The project installs one package and one command, both called `flowworld`.
- **Rationale**: the constitution sets plain PyTorch. A lockfile gives every learner the same versions.
- **Alternatives**: JAX (a second framework to learn, and less common in the open video models we link to); Lightning, Accelerate, or Diffusers in the core path (they hide the part being taught).

### D2. Chapter source and website

- **Decision**: one `main.py` per chapter in Jupytext percent format. Small tools generate the notebook, GitHub page, script, and library modules. Adapt the Apache-2.0 build and check tools from Omni-from-Scratch, with attribution. The website uses Zensical, as Omni does. GitHub pages work first, and the website comes second.
- **Rationale**: the format is already proven in the reference project, and adapting is cheaper than rewriting.
- **Alternatives**: notebooks as the source (hard to review and test); separate text and code (they drift apart); Jupyter Book (does not produce the script and library files).

### D3. Main model: split attention

- **Decision**: a DiT with adaLN-Zero, three-axis rotary positions, and **split** attention (space, then time). Full attention is built first in chapter 05 as the simple version, then compared.
- **Rationale**: *measured* 2.18 times faster per training step. It also makes causality easy to teach, because only the time layers need a mask, and only they need a cache.
- **Limits**: speed was measured, quality was not. T1 compares both.
- **Addition from chapter 05**: the model also adds fixed patterns for the place and the frame. On one clip, *measured* after 300 steps with one seed: loss 0.03 with both kinds of position, and 0.07 with rotary positions alone.
- **Addition from chapter 05**: the numbers of the labels start small (`std=0.02`), as in the original DiT code. *Measured* on one clip after 300 steps with one seed: loss 0.02 instead of 1.0.
- **Risk for SC-008**: this gain already arrives in chapter 05. Trial T2 must show what chapters 07 and 08 add beyond it toward the 3 times target. Its baseline is the split-attention model on 64×64 pixels without speed-ups.
- **Alternatives**: full attention everywhere (slower here; it is what Wan uses, so it goes in the "In real models" box); window or linear attention (chapter 17).

### D4. Pixels or compressed video

- **Decision**: pixels at 32×32 for the first chapters and the laptop world. A small self-built autoencoder that compresses **each frame separately** at 64×64. The Wan2.2 video autoencoder for real video.
- **Rationale**: 32×32 needs no compression, so a beginner sees results sooner. Compressing several frames together would make the player wait for a group of frames.
- **Alternatives**: a pretrained autoencoder everywhere (breaks the "no pretrained parts" laptop tier); compressing time in the playable world (adds delay). Chapter 07 still teaches time compression.

### D5. Understanding prompts

- **Decision**: Practice World captions use a small closed word list, so a word-embedding table and a tiny transformer are trained together with the video model. T5-small (Apache-2.0) is the reused comparison and is used for real video.
- **Rationale**: FR-053 needs a laptop tier with no pretrained parts.
- **Scope note**: the spec rules out building a *text encoder from scratch*. We read that as a general one. This part knows only the Practice World's words, and the chapter says so.
- **Alternatives**: only T5 (breaks FR-053); only class labels (does not teach prompts).

### D6. From clip model to world model

- **Decision**: teach in this order: whole-clip model, causal mask on time layers, separate noise per frame (Diffusion Forcing), cache of past frames, then training on the model's own outputs (Self Forcing).
- **Rationale**: each step adds one idea and fixes a problem the learner has just seen.
- **Alternatives**: teacher forcing only (kept as the simple version that drifts); frames as discrete tokens (explained, not built, to keep one method).

### D7. Few-step generation

- **Decision**: teach one method per group in FR-041: DMD (learns from a teacher), self-rollout (learns on its own outputs), and shortcut models (no teacher). MeanFlow is a bonus. The capstone default is **open** until T5.
- **Rationale**: FR-041 requires all three groups. MeanFlow needs a type of gradient that we have not checked on Apple graphics.
- **Alternatives**: consistency models (a fourth family adds length but no new decision).
- **Risk**: we have no evidence yet that DMD is stable at this size, and it trains three networks. An early T5 runs in slice 1, before the shared model is fixed.

### D8. Sound

- **Decision**: 16 kHz mono with a small self-built autoencoder that gives about 4 sound tokens per video frame. The Descript Audio Codec (MIT code and weights) is the comparison. The default joint model has two linked streams, one for each kind of data. A single shared stream is the comparison.
- **Rationale**: sound and video need different widths, and the video half can start from the whole-clip model of chapter 10. Part IV therefore does not need Part III. The token count is a starting guess for T6. D19 covers sound in the playable world.
- **Alternatives**: EnCodec (its weights carry no license tag on Hugging Face); Mimi (CC BY 4.0, usable, but designed for speech).

### D9. Timing sound against picture

- **Decision**: find the visible impact by fitting the object's path before and after contact, then compare it with the start of the sound.
- **Rationale**: at 10 frames per second, one frame lasts 100 ms. That equals the whole target in SC-007, so checking the nearest frame is too coarse.
- **Alternatives**: a higher frame rate (more tokens for every chapter); a learned sync score (needs a pretrained model and has no known answer).

### D10. Efficiency is reported per device

- **Decision**: the ledger has one table per device type. `precision = "auto"` uses what was measured as fastest on that device.
- **Rationale**: *measured*: 16-bit autocast gave no speed-up on the test laptop, although it is common advice for NVIDIA cards.
- **Alternatives**: one table for all (would mislead laptop learners).
- **Optimizer**: AdamW is the simple default. Muon is taught and measured in chapter 08.

### D11. Recorded-game world for the pro tier

- **Decision**: [`p-doom/coinrun-dataset`](https://huggingface.co/datasets/p-doom/coinrun-dataset). *Cited*: CC0, 50 million 64×64 frames with actions, 63.6 GB. Learners download only a part of it.
- **Rationale**: it has actions, a clear license, and small frames that suit the budget.
- **Limits**: the recordings come from random play, so skilled behavior is missing. The dataset page mentions no sound, which FR-052 allows. The game's art has its own terms (CC0 and CC BY in the part we read), so the dataset card must give credit.
- **Scoring**: this world has no known answers. A small network trained on real clips guesses the walking direction (left, still, right) from three frames: only a third frame shows if the figure gets faster. Jumps are left out, because that button does nothing in the air. Its accuracy on real clips is shown beside the `action` score. Picture quality uses `fvd`, a standard video score. Its pretrained scoring network is I3D (see the table of reused parts).
- **Alternatives**:
  - [OpenAI VPT](https://github.com/openai/Video-Pre-Training) Minecraft recordings: the code is MIT, but we found no stated license for the recordings. **Not used.**
  - [`p-doom/doom-dataset`](https://huggingface.co/datasets/p-doom/doom-dataset): CC0, but which game assets were used is unconfirmed. Possible second world.
  - [`Yunncheng/gamewam-minecraft`](https://huggingface.co/datasets/Yunncheng/gamewam-minecraft): tagged Apache-2.0, with larger frames. The basis for that license was not checked.

- **Status**: there is no budget for this tier's runs, so it stays "coming" until someone provides a complete measured run (FR-051).

### D12. Live demo

- **Decision**: a local web page with one WebSocket, served by `aiohttp` ([contract](./contracts/live-demo.md)).
- **Rationale**: it works the same on a laptop and a remote GPU, plays sound, and can measure the full delay a player feels.
- **Alternatives**: a desktop window such as pygame (does not work on a remote machine); Gradio (hides timing, large dependency); WebRTC (much more to explain).

### D13. Results, checkpoints, and hosting

- **Decision**: numbers live only in `results/*.json` and are inserted into pages by the build ([contract](./contracts/results-and-checkpoints.md)). Weights use `safetensors`. The chapter 00 model ships in the repository. Others are hosted on Hugging Face.
- **Rationale**: this enforces "no unmeasured numbers" by construction, and the first clip works offline.
- **Alternatives**: typing numbers into text (they go stale); pickle checkpoints (can run code when loaded); Git LFS for everything (slow clones).

### D14. Automatic checks

- **Decision**: GitHub Actions runs checks, tests, and smoke runs for changed chapters on Linux, macOS, and Windows. All chapters run weekly. GPU results are run by hand and recorded in `results/`.
- **Rationale**: FR-055. Hosted machines have no suitable GPU for long training.
- **Alternatives**: a self-hosted GPU runner (cost and security work, revisit after slice 3).

### D15. License for the written text

- **Decision (approved by the owner on 2026-12-24)**: CC BY 4.0 for text and images. Code stays under Apache-2.0.
- **Rationale**: others may translate and reuse it with credit, which suits a course.
- **Alternatives**: Apache-2.0 for everything (simplest, but written for code); CC BY-NC (blocks use in paid classes).

### D16. Accessibility

- **Decision**: four basic rules in every chapter and the demo (FR-065). The chapter checker finds missing text descriptions and sounds with no visual. A reviewer judges their quality.
- **Rationale**: the course relies on color, motion, and sound. Adding the rules later would mean redoing finished chapters.
- **Alternatives**: no rules (shuts some learners out); the full WCAG 2.2 AA standard (needs an audit, and the owner did not ask for it).

### D17. Packages for loading comparison models

- **Decision**: one optional dependency group, `compare`, with `transformers` and `diffusers` (both Apache-2.0). It loads T5-small, DINOv2, Descript Audio Codec, and the Wan2.2 autoencoder. No core module imports it. Without it, a comparison section shows its saved result and says how to install the group.
- **Rationale**: *checked on 2026-12-25*: `transformers` has the first three, and the `AutoencoderKLWan` class in `diffusers` supports the Wan2.2 version. Principle IX asks for few, justified packages.
- **Alternatives**: each project's own package (four packages instead of two); hand-written loaders (long code that teaches nothing here).
- **Note**: the `descript/dac_16khz` weights page shows no license tag. The main Descript project states MIT for code and weights. Record both links in `components.toml`.

### D18. The standard video score in chapter 06

- **Decision**: teach the formula behind FVD with a **small feature network trained in the chapter** on Practice World clips. No pretrained network is needed.
- **Rationale**: it works offline, needs no license check, and shows the same strengths and weaknesses. Chapter 08 can reuse this network for its smoke run.
- **Limits**: these scores cannot be compared with FVD in papers, which uses a different network. The chapter must say so, and must not call its score `fvd`.
- **Alternatives**: the usual pretrained network (a download and a license question in slice 1).

### D19. One model that is steerable, fast, and has sound

- **Decision**: chapter 21 builds it in three steps. Start from the causal world model of chapters 12 and 13. Add the sound stream from chapter 16, with its own mask over time. Then apply the default few-step method to picture and sound together.
- **Rationale**: the world is trained first because it is the harder part. Speeding up last means that only one model needs the few-step training. This matches the capstone stages: base, world, sound, fast.
- **State**: **open**. We have found no small public example. The early T6 tries it at tiny size, and the early T7 tries every stage before chapter 15 is written.
- **If it fails**: a separate small sound model reads the finished frames and adds sound. The spec must then be corrected, because FR-053 asks for joint sound.
- **Alternatives**: teach it in chapter 16 (Part IV would then need Part III); add sound after the few-step training (the sound part would need its own speed-up).

### D20. Practice World features instead of one level number

- **Decision**: settings list the features that are on, such as `features = ["actions", "sound"]`. Levels 1 to 5 stay as the teaching order.
- **Rationale**: the capstone needs collisions, hiding, actions, and sound in one world. A single number cannot say that.
- **Alternatives**: a level 6 with everything on (hides which features matter, and cannot express chapter 16).

## Reused parts and their licenses

Checked on 2026-12-24 from each project's page. All are optional on the laptop tier.

| Part | Purpose | License |
|---|---|---|
| Wan2.2 video autoencoder | Compress real video | Apache-2.0 |
| TAEHV, TAESD | Fast previews | MIT |
| Descript Audio Codec | Compress sound | MIT |
| T5-small | Read prompts | Apache-2.0 |
| DINOv2-small | Pretrained features for faster training (chapter 08 only, not in the capstone) | Apache-2.0 |
| [I3D](https://github.com/piergiaj/pytorch-i3d), the feature network for `fvd` | Score the pro tier only | Apache-2.0, for the original by DeepMind and for this PyTorch copy. Chosen on 2026-12-31: the [paper that introduced this score](https://arxiv.org/abs/1812.01717) uses I3D. V-JEPA 2 (marked MIT) was the other choice. A [later paper](https://arxiv.org/abs/2404.12391) finds that I3D looks more at single frames than at motion. So `fvd` never stands alone: `action` is next to it |
| Wan 2.1 T2V 1.3B, in the Diffusers format | Fine-tuning in appendix G only | Apache-2.0. Chosen on 2026-12-27: it is small enough for a 24 GB card, and Self Forcing and minWM have already turned it into world models. Wan 2.2 TI2V 5B was the other choice. Its autoencoder is stronger, but its weights alone fill most of the card with 32 bits |

## What is still open

No question blocks the design. These need trials, because only a run can answer them:

1. Can the reference laptop train a good base video model within 10 hours? (T1)
2. Does the causal, steerable model stay stable at this size? (T4)
3. Which few-step method works on a small model? (T5)
4. Can joint sound reach under 100 ms? (T6)
5. Can one model be steerable, fast, and have sound, and do all the stages fit in 12 hours together? (T7)
6. Do Part II's techniques make training 3 times faster? (T2)
7. Does the baseline tier stay within 24 hours or US$50? (T9)
8. Do the pro techniques show a clear effect at laptop size? (T10)
