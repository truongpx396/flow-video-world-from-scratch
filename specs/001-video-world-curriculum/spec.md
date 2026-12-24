# Feature Specification: Flow-Video-World-from-Scratch Learning Curriculum

**Feature Branch**: `main` (no branch hook configured; spec directory `001-video-world-curriculum`)

**Created**: 2026-12-24

**Status**: Draft

**Input**: User description: "A comprehensive, highly practical, very easy to understand zero-to-pro guideline project that teaches learners to build efficient flow-matching video diffusion transformers, autoregressive world models and joint audio-video models from scratch, using docs/resources.md as source material and the structure of https://github.com/truongpx396/Omni-from-scratch as a reference to match or improve on, covering good patterns and efficient practices"

---

## Overview *(context)*

**What we are building:** a hands-on course and its companion code. A learner starts with basic Python. They finish able to design, train, measure, and run a small but real **video world model**: a model that generates video, reacts to the player's actions in real time, and produces matching sound.

**Why it matters:** good material exists, but in pieces. One course teaches flow matching. One small repository teaches a video transformer. Research code covers world models and sound, mostly written for researchers. We found no resource that takes one beginner through all of it in one codebase (see [resources, section 16](../../docs/resources.md#16-gaps-this-guide-can-fill)).

**The central idea: one small world that grows.** Most chapters use the same built-in **Practice World**: simple objects that move, bounce, hide behind each other, respond to actions, and make a sound on impact. The course generates it, so there is nothing to download and no license question. Because the true answer is always known, a learner can *measure* whether motion, memory, control, and sound are right, instead of guessing by eye.

### What we take from Omni-from-Scratch, and what we improve

[Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch) is the reference for structure and tone. It teaches a model that understands many inputs and speaks. Its spec leaves video generation out of scope, so the two projects complement each other.

| Topic | Omni-from-Scratch | This project |
|---|---|---|
| Chapter format | One source per chapter, rendered into a notebook, a page, and a script | **Keep** |
| Teaching order | Intuition, tiny example, simple code, reference test, fast version, measurement | **Keep** |
| Readability | Automatic limits on sentence length, code size, and undefined terms | **Keep**, and add limits on chapter length and new ideas per chapter |
| Early reward | First text model in chapter 05, about 21 study hours in | **Improve**: a generated clip in the first session, and the learner's own video model by chapter 05, within 15 study hours |
| Laptop learners | Laptop track covers quick "smoke" runs only | **Improve**: laptop runs in the core chapters train models with visible results |
| Data | Different datasets per modality | **Improve**: one Practice World across the core path, with known answers |
| Learning from failure | A pitfalls table in each chapter | **Improve**: learners also break the model on purpose and see what each bug looks like |
| Efficiency | One main chapter, plus benchmarks | **Improve**: a running ledger shows what each technique gained, chapter by chapter |
| Link to real models | Further reading links | **Improve**: each core chapter shows where the same idea lives in an open production model |
| Delivery | Shared tools built first; one finished chapter so far, and the contents page links to unwritten ones | **Improve**: release in finished slices, build tools only when a chapter needs them, and never link to unwritten chapters |

---

## Clarifications

### Session 2026-12-24

- Q: What should the final project be? → A: A playable Practice World with sound, plus a world learned from recorded-game video at the pro tier. It is not a general text-to-video model.
- Q: What time and cost limits should the capstone be designed around? → A: Laptop: 12 hours. Baseline: one 24 GB GPU for 24 hours or US$50. Pro: one data-center GPU for 50 hours or US$300.
- Q: Which chapter should be the pilot? → A: Chapter 02, flow matching on 2D points.
- Q: What should happen if 10 test learners, including 5 beginners, cannot be found for the pilot chapter? → A: The project owner reviews the pilot. Public feedback is collected after release.
- Q: How much can be spent in total on rented GPUs to test the two larger capstone tiers? → A: Up to about US$150. The baseline tier is measured. The pro tier stays "coming" until measured runs exist.
- Q: Which computer should be the official reference laptop? → A: An Apple M4 Pro with 24 GB, with every laptop run kept under 16 GB of total memory use.
- Q: Which license should the written text and images use? → A: CC BY 4.0. Code stays under Apache-2.0.
- Q: How far must the course go to support learners who cannot see colors clearly, cannot hear, or use a screen reader? → A: Basic rules in every chapter (FR-065). No formal standard or audit is required.

---

## User Scenarios & Testing *(mandatory)*

### Primary personas

- **Beginner:** knows basic Python and little or no deep learning. Wants every step explained.
- **Practitioner:** knows how to train models. Wants the video, world-model, and efficiency parts quickly.
- **Researcher or builder:** wants a small, clean baseline to change and measure.
- **Contributor:** wants to add or fix a chapter without breaking consistency.

### User Story 1: From zero to my own generated video (Priority: P1)

A beginner sets up their computer and, in the first session, generates a short clip with a small model provided by the course. Then they learn how it works: how models learn, how flow matching turns noise into data, how a transformer reads patches, and how images become video. They end by training their own small video model, checking it against the known answers, and fixing a broken one.

**Why this priority**: this is the smallest complete course (the MVP). It delivers the core skill, and every later story builds on it.

**Independent Test**: a person who knows only Python completes chapters 00 to 06 on a laptop. They produce their own clips and a score sheet for motion quality, without needing any later chapter.

**Acceptance Scenarios**:

1. **Given** a fresh supported laptop, **When** the learner follows the setup page, **Then** they see a generated clip within 30 minutes, without training anything.
2. **Given** the flow matching chapter, **When** the learner moves points from noise to a target shape, **Then** they can watch each step of the path and match one hand-worked step exactly.
3. **Given** chapter 05, **When** the learner trains the video model on the reference laptop, **Then** training finishes within the laptop limit, and the clips show objects that keep their shape and move, with scores inside the reference range.
4. **Given** the learner's trained model, **When** they run the evaluation from chapter 06, **Then** they get scores for object shape, motion, and consistency next to the reference range.
5. **Given** a deliberately broken model in chapter 06, **When** the learner compares its output with the failure gallery, **Then** they can name the likely cause and confirm the fix.

---

### User Story 2: Make it efficient and controllable (Priority: P1)

The learner turns the simple model into an efficient one. They compress video before modelling it, prepare data properly, speed up training on one machine, and guide the result with text and a starting image. They measure what every technique gains and record it in a running ledger.

**Why this priority**: efficiency is a stated goal of the project. Without it, later chapters are too slow or costly for most learners.

**Independent Test**: starting from a provided checkpoint, the learner completes chapters 07 to 10. They produce a before-and-after table and a model that follows short prompts.

**Acceptance Scenarios**:

1. **Given** the pixel-based model from Story 1, **When** the learner switches to compressed video, **Then** the number of tokens per clip drops by the documented factor and the visual loss is reported.
2. **Given** the efficiency chapter, **When** the learner turns on each technique one at a time, **Then** the ledger shows its effect on speed, memory, and quality on their own machine.
3. **Given** a folder of raw videos, **When** the learner runs the data steps, **Then** they get clean, captioned clips and a report of what was removed and why.
4. **Given** a prompt describing a Practice World scene, **When** the model generates a clip, **Then** an automatic check confirms how often the clip matches the prompt.

---

### User Story 3: Turn video into a playable world (Priority: P2)

The learner changes a model that creates a whole clip at once into one that creates video step by step, using only the past. They add actions, so pressing a key changes what happens next. They then see why errors build up over time, and learn how to keep the world stable and consistent.

**Why this priority**: this is the step from "video generator" to "world model". It is also poorly served by beginner material today.

**Independent Test**: starting from a provided checkpoint, the learner completes chapters 11 to 13 and steers a generated world. Scores show how well it follows actions and remembers hidden objects.

**Acceptance Scenarios**:

1. **Given** the causal model, **When** a future frame is changed, **Then** a test proves that earlier frames do not change.
2. **Given** the playable world, **When** the learner sends a sequence of actions, **Then** the score for action following falls in the documented range.
3. **Given** an object that passes behind another, **When** it should reappear, **Then** the memory score reports whether it returns with the right look and position.
4. **Given** the simple and improved training methods, **When** both generate long videos from the same start, **Then** a chart shows how quality changes over time for each.

---

### User Story 4: Make it run in real time (Priority: P2)

The learner reduces many slow generation steps to a few fast ones. They learn the main ways to do this, compare them fairly, and play their world live.

**Why this priority**: a world that responds instantly is the clearest proof of success. It depends on Story 3.

**Independent Test**: starting from a provided slow world model, the learner completes chapter 14 and plays the result at the documented frame rate.

**Acceptance Scenarios**:

1. **Given** a slow model, **When** the learner trains its fast version, **Then** it uses four steps or fewer and quality stays within the documented tolerance.
2. **Given** the live demo, **When** the learner presses a key, **Then** the picture responds and the demo displays frame rate and response delay.
3. **Given** two or more speed-up methods, **When** the learner reads the comparison, **Then** they can choose one using measured speed, quality, variety, and training cost.

---

### User Story 5: Add sound that matches the picture (Priority: P2)

The learner represents sound in a compact form, trains a small sound model, and joins it with the video model so both are generated together. In the Practice World, every impact makes a sound at a known moment, so timing can be measured exactly.

**Why this priority**: joint sound and video is one of the three core topics. No small, beginner-level example was found in our research. It needs only Stories 1 and 2, so it can be learned before or after the world-model part.

**Independent Test**: starting from provided checkpoints, the learner completes chapters 15 and 16. They generate clips with sound and get a timing error in milliseconds.

**Acceptance Scenarios**:

1. **Given** the sound chapter, **When** the learner compresses and restores a sound, **Then** they can hear both versions and see a quality score.
2. **Given** the joint model, **When** it generates a clip with impacts, **Then** the average gap between picture and sound is reported and falls in the documented range.
3. **Given** the two main designs (two linked streams, or one shared stream), **When** the learner runs both, **Then** a table compares size, speed, and timing.

---

### User Story 6: Capstone, one command builds the whole world (Priority: P2)

The learner runs one command that repeats the whole path: data, compression, base video model, step-by-step world, speed-up, sound, evaluation, and live demo. It produces a report card they can share and compare.

**Why this priority**: it joins every chapter into one reproducible result and proves the learner's skill.

**Independent Test**: on the reference hardware of each released tier, the capstone finishes within its limit and produces a report card and a working demo.

**Acceptance Scenarios**:

1. **Given** any supported laptop, **When** the learner runs the smoke version, **Then** every stage finishes in under 30 minutes in total. Quality is not expected.
2. **Given** the hardware for a tier, **When** the learner runs that released tier, **Then** it finishes within the limit in SC-005 and produces the demo and report card.
3. **Given** an interrupted run, **When** the learner starts it again, **Then** it continues from the last saved point without repeating finished stages.
4. **Given** a finished report card, **When** the learner submits it, **Then** it can be compared by quality, time, cost, and hardware.

---

### User Story 7: Think and work like a pro (Priority: P3)

An advanced learner studies what changes at larger scale: planning a budget, running small experiments that predict large ones, using specialist sub-models, cheaper attention, many GPUs, preference tuning, and faster delivery.

**Why this priority**: it completes the "to pro" promise, but most learners can finish the core without it.

**Independent Test**: given a budget and a goal, the learner writes a training plan with the course's planning guide and defends each choice with measurements from chapters 17 to 20.

**Acceptance Scenarios**:

1. **Given** a compute budget, **When** the learner uses the planning guide, **Then** they get a suggested model size, data size, time, and cost, with the assumptions shown.
2. **Given** the two meanings of "Mixture-of-Experts", **When** the learner finishes chapter 17, **Then** they can explain how each one works and when it helps.
3. **Given** two or more GPUs, **When** the learner runs the multi-GPU example, **Then** it reports the scaling efficiency. Learners without them can follow a recorded walkthrough.
4. **Given** a finished model, **When** the learner compresses it for delivery, **Then** the change in memory, speed, and quality is reported.

---

### User Story 8: Move from the course to real open models (Priority: P3)

A practitioner wants to use existing open models. The course shows where each idea appears in a production codebase, how to fine-tune an open video model, and how to turn one into a world model. It also explains licenses.

**Why this priority**: it makes the knowledge useful at work. It builds on, and does not replace, the from-scratch path.

**Independent Test**: a practitioner who skims the core completes appendix G on one GPU and gets a fine-tuned open model for a small custom task.

**Acceptance Scenarios**:

1. **Given** a finished core chapter, **When** the learner opens its "In real models" box, **Then** it points to the matching part of at least one open model and explains the differences.
2. **Given** an open video model with a permissive license, **When** the learner follows the fine-tuning recipe, **Then** they finish within the documented time on one 24 GB GPU. This applies once appendix G is released.
3. **Given** a model or dataset the learner wants to use, **When** they check the license guide, **Then** they can tell whether use is allowed in their region and for their purpose.

---

### User Story 9: Contribute a chapter consistently (Priority: P3)

A contributor adds or improves a chapter. A template, a finished pilot chapter, and automatic checks show what is missing.

**Why this priority**: the field changes monthly, so the course must be easy to update.

**Independent Test**: a contributor copies the template, fills it in, and gets a clear pass or a list of missing parts.

**Acceptance Scenarios**:

1. **Given** a new chapter without exercises, **When** the checks run, **Then** they fail and name the missing part.
2. **Given** a complete chapter, **When** the checks run, **Then** its quick run and tests pass on all supported systems.

---

### Edge Cases

- **Learner cannot see colors clearly, cannot hear, or uses a screen reader:** the text descriptions, shape labels, and sound visuals in FR-065 carry the same information.
- **Laptop without graphics acceleration:** the learner completes every quick run, and uses provided checkpoints or a free cloud notebook for training runs. The setup check says this up front.
- **Different hardware brands:** each chapter lists known differences and a tested alternative where a feature is unavailable.
- **Out of memory:** every training run states its memory need and gives an ordered list of settings to reduce it.
- **Training looks fine but clips look bad:** loss often says little about video quality. Every training run saves sample clips at regular intervals, and the failure gallery links looks to causes.
- **Training breaks (values explode or clips turn to noise):** the learner compares with a known-good record and follows a short diagnosis list.
- **Model barely moves:** still or slow clips can score well on picture quality. Evaluation always includes a motion score.
- **World drifts or melts in long runs:** this is shown on purpose in chapter 13, with the length at which each method fails.
- **Results vary between runs:** expected results are ranges with fixed starting seeds, not single values.
- **Learner skips ahead:** each chapter can start from provided checkpoints.
- **Dataset or model disappears, or its license changes:** the core path needs no external dataset. Each external item lists an alternative.
- **Unlicensed research code:** some key repositories have no license. The course links to them and explains the idea, but does not copy the code.
- **Slow or limited internet:** core quick runs work offline after setup. Download sizes are shown before any download.
- **Misuse of realistic video or voices:** the course uses abstract or game-like worlds, not realistic people, and includes responsible-use notes.

---

## Requirements *(mandatory)*

### Functional Requirements

**A. Course structure**

- **FR-001**: The course MUST be organized in numbered parts and chapters, in the order of the Chapter Map. Each chapter MUST list the chapters it depends on.
- **FR-002**: The course MUST offer four tracks: **Laptop**, **Single-GPU** (one 24 GB GPU), **Scale-up** (one data-center GPU or more), and **Practitioner fast path**. Each chapter MUST be marked required, optional, or skip for each track.
- **FR-003**: The course MUST include a one-page visual roadmap showing every released chapter, what the learner gains, study time, and hardware needed.
- **FR-004**: Every chapter MUST state goals, prerequisites, reading time, and expected time, memory, and cost for each run at the top.
- **FR-005**: A chapter MUST take no more than 60 minutes to read and MUST introduce no more than 5 new core ideas. Longer topics MUST be split or moved to optional bonus sections.
- **FR-006**: The course MUST define 5 **milestones**, as marked in the Chapter Map. Each one MUST end with something the learner can watch, play, or hear, and share.
- **FR-007**: Any chapter that needs an earlier model MUST offer a provided checkpoint, so it can be started on its own.

**B. Every chapter**

- **FR-008**: Every chapter MUST contain these parts:
  - a one-sentence summary (at most 30 words) and an everyday analogy;
  - a preview of the final result (clip, picture, sound, or chart) and at least one diagram in the shared color code;
  - concept sections that follow FR-009;
  - expected output after every runnable step;
  - a **"Break it on purpose"** activity (FR-012);
  - a table of at least 3 common problems with symptom, cause, and fix;
  - an **"In real models"** box (FR-013);
  - a "Scale-up path" box explaining what changes at 10 and 100 times the size;
  - a recap of exactly 5 one-sentence points;
  - at least 3 exercises (easy, core, stretch) with worked solutions;
  - a short self-check quiz with explained answers;
  - at least 3 links into `docs/resources.md`.
- **FR-009**: Every concept MUST be taught in this order: plain-language intuition with a picture, a tiny example the learner can check by hand, simple code, a correctness test, the efficient version where one exists, and a measured comparison.
- **FR-010**: Each chapter MUST have one runnable source. Its notebook, web page, and stand-alone script MUST be generated from that source and MUST always match it.
- **FR-011**: Finished code MUST move into one small shared library that later chapters reuse. Each chapter MUST show clearly which lines are new or changed compared with the previous version.
- **FR-012**: Each "Break it on purpose" activity MUST introduce one realistic bug, show its visible effect, and explain how to detect it. The results MUST be collected in a course-wide **failure gallery**.
- **FR-013**: Each "In real models" box MUST link to the matching part of at least one open model and explain, in plain words, what is the same and what differs. Setup chapters are exempt.
- **FR-014**: Optional bonus sections MAY be added and MUST be clearly marked optional.

**C. Easy to understand**

- **FR-015**: Learner-facing text MUST average at most 20 words per sentence, with no sentence longer than 35 words.
- **FR-016**: Every technical term and abbreviation MUST be explained on first use in a chapter and listed in the glossary.
- **FR-017**: Every formula MUST be accompanied by its meaning in plain words, a small worked example with numbers, and the matching line of code.
- **FR-018**: Every code block MUST follow a plain-language explanation, stay within 40 lines, and use the same names for the same things across the course.
- **FR-019**: The course MUST use one fixed convention for the direction of time in flow matching (which end is noise and which is data). It MUST include a table that translates it to the conventions used in major papers and codebases.
- **FR-020**: Moving or audible concepts MUST be shown by animation, video, or sound, not by text alone.
- **FR-021**: The rules in FR-005, FR-008, FR-015, FR-016, FR-018, and FR-065 MUST be checked automatically where measurable, and by a reviewer otherwise.
- **FR-065**: Every chapter and the live demo MUST follow these accessibility rules:
  - every picture and animation has a text description;
  - colors can be told apart by color-blind learners, and color is never the only clue;
  - every sound has a matching visual, such as a waveform with its impacts marked.

**D. Practice World**

- **FR-022**: The course MUST provide a generated Practice World that works offline and gives, for every clip, the true object positions, actions, caption, and sound events.
- **FR-023**: The Practice World MUST offer increasing difficulty levels: one moving object; several objects with collisions; hidden objects; actions from the learner; and impact sounds. Each chapter MUST use the simplest level that shows its idea. The levels MUST also work together in one world, because the capstone uses all of them at once.
- **FR-024**: The same seed and settings MUST always produce the same clip.
- **FR-025**: The course MUST provide automatic scores based on the true answers for: object shape, motion, prompt match, action following, memory of hidden objects, change in quality over time, and sound timing.
- **FR-026**: Chapters MUST also show at least one step beyond the Practice World with real or recorded-game video, so learners see where the simple world stops being realistic. This MUST happen at least in chapters 09 and 10, and in the capstone's pro tier once that is released.

**E. Runs that work and can be repeated**

- **FR-027**: Every chapter MUST have a quick "smoke" run that finishes in under 10 minutes on a laptop without graphics acceleration.
- **FR-028**: Every training chapter from 02 to 16 MUST also have a **laptop training run** that produces a visible, scored result: at most 3 hours, or at most 10 hours (overnight) for milestone chapters. It MAY start from a provided checkpoint.
- **FR-029**: Every training run MUST save sample clips at regular intervals, save progress, and be able to resume.
- **FR-030**: Every run MUST print an estimate of time, memory, download size, and cost before it starts.
- **FR-031**: Every reference result MUST record its settings, starting seed, environment, hardware, and date, and MUST be shown as an expected range.
- **FR-032**: Any number not yet measured MUST be shown as "not yet measured". Numbers from outside sources MUST be cited and kept separate from the course's own results.
- **FR-033**: Settings MUST live in small, readable files. Unknown or misspelled settings MUST cause a clear error.

**F. What the course teaches** (see the Chapter Map for order)

- **FR-034**: Foundations MUST cover tensors, gradients, the training loop, attention, and only the math needed, in plain language.
- **FR-035**: Flow matching MUST cover paths from noise to data, velocity prediction, choosing training times, sampling methods, guidance, and its relationship to diffusion.
- **FR-036**: The video transformer MUST cover image and space-time patches, positions in time, height, and width, time conditioning, and full versus split attention.
- **FR-037**: Compression MUST cover how a video autoencoder works, a small one built from scratch, reuse of an open pretrained one, the trade-off between compression and quality, and saving compressed clips in advance.
- **FR-038**: Data MUST cover sourcing, licenses, splitting at cuts, filtering, removing duplicates, captioning, and grouping by size and length.
- **FR-039**: Control MUST cover text prompts, a starting image, camera or player actions, and the main ways to feed them into the model.
- **FR-040**: World models MUST cover step-by-step generation, separate noise levels per frame, reuse of past computation, the gap between training and use, error build-up, and memory over long videos.
- **FR-041**: Few-step generation MUST cover at least one method that learns from a slower teacher, one that trains on its own outputs, and one that needs no teacher.
- **FR-042**: Sound MUST cover compact sound representation, a small sound model, both main joint designs, time alignment, and timing measurement.
- **FR-043**: Efficiency MUST cover lower-precision arithmetic, fast attention, compilation, memory saving, modern optimizers, use of pretrained features to speed up learning, averaging of weights, and profiling.
- **FR-044**: Scaling MUST cover budget planning, small experiments that predict large ones, both kinds of Mixture-of-Experts, cheaper attention for long video, and splitting work across GPUs.
- **FR-045**: Evaluation MUST be introduced by chapter 06 and used in every later training chapter. It MUST cover known-answer scores, standard video scores and their weaknesses, side-by-side human comparison, and honest reporting.
- **FR-046**: Delivery MUST cover reuse of repeated work between steps, smaller number formats, streaming output, and a live demo that shows its frame rate and response delay.

**G. Good patterns and efficient practice**

- **FR-047**: The course MUST include a **Patterns Handbook**. Each pattern MUST state the problem, the pattern, where the course uses it, its measured benefit if it has one, and when not to use it.
- **FR-048**: The handbook MUST cover at least these patterns:
  - memorize one small batch before a long run;
  - test each part against a trusted version;
  - change one thing at a time;
  - look at samples, not only loss;
  - save compressed clips once and reuse them;
  - estimate cost before training;
  - make it correct, then measure, then make it fast;
  - try ideas at small scale first;
  - prove that no information leaks from the future;
  - keep settings, data, and checkpoints versioned together.
- **FR-049**: The course MUST keep an **efficiency ledger**: one cumulative table showing the effect of each technique on speed, memory, and quality against the same baseline. The learner MUST be able to reproduce it on their own machine.
- **FR-050**: The course MUST include decision guides for at least: compressed or direct video, how to feed in control signals, whole-clip or step-by-step generation, few-step method, sound design, and building from scratch or fine-tuning.

**H. Capstone**

- **FR-051**: One command MUST run the complete capstone, with smoke, laptop, baseline, and pro tiers that share the same code and differ only in settings. The pro tier MUST be listed as "coming" until a complete measured run of it exists. That run may be contributed by someone else.
- **FR-052**: The laptop and baseline tiers MUST produce a Practice World that responds to actions, plays live, and generates matching sound. The pro tier MUST produce an action-controlled world learned from openly released recorded-game video. Sound is optional there. Chapter 21 MUST teach how the playable world and the sound model are joined into one fast model.
- **FR-053**: The default capstone MUST train the video, world, and joint sound parts from scratch. Pretrained parts MAY be used only for video compression, sound compression, and text understanding. Each MUST be clearly labelled, licensed, and explained in a chapter. A pretrained network MAY also be used to score results, but never to train or generate. A version of the laptop tier with no pretrained parts MUST also exist.
- **FR-054**: The capstone MUST produce a report card with all scores, frame rate, response delay, time, peak memory, cost, hardware, settings, and seed. A public format MUST allow report cards to be compared within each tier.

**I. Quality, licensing, and maintenance**

- **FR-055**: Tests and quick runs for affected chapters MUST run automatically on every change, on the three major desktop systems. The full set MUST run on a regular schedule.
- **FR-056**: A template and contribution guide MUST exist, and automatic checks MUST list any missing chapter part.
- **FR-057**: Chapter 02 MUST be finished first as the **pilot chapter** and MUST set the tone, depth, and template for the others. The project owner MUST review and approve the pilot before other chapters are written. Every released chapter MUST link to a public feedback form, and the owner MUST review the answers before the next release slice starts.
- **FR-058**: The course MUST be released in finished slices, as listed under Release slices. Learner-facing pages MUST link only to released chapters. Planned chapters MAY be listed as "coming" without a link.
- **FR-059**: A supporting tool MUST be built only when a chapter in the current release slice needs it.
- **FR-060**: Before the chapters of a release slice are written, trial runs MUST confirm that its time, memory, and quality targets are realistic. If a target is missed, the spec MUST be updated openly.
- **FR-061**: The course's own text and images MUST be published under CC BY 4.0, and its code under Apache-2.0. Both MUST be stated in the repository and on the website. Every dataset, checkpoint, and reused part MUST state its license and any regional or commercial limits. Code from sources without a license, or with non-commercial terms, MUST NOT be copied into the course.
- **FR-062**: Claims about closed commercial models MUST cite a public source or be marked as unknown.
- **FR-063**: The course MUST provide a glossary, a troubleshooting guide, a hardware and cost guide, a license guide, and a changelog. Each chapter MUST show when it was last checked.
- **FR-064**: The course MUST include responsible-use guidance on generated video and sound. It MUST NOT include demos that imitate real people.

### Curriculum Scope: Chapter Map

🏁 marks a milestone.

| Part | # | Chapter | The learner can… |
|---|---|---|---|
| **0. Start** | 00 | Setup and your first generated clip | Choose a track, check the machine, and generate a clip with a provided model |
| | 01 | Just enough deep learning | Explain tensors and gradients, and train a tiny network |
| **I. Flow to video** | 02 | Flow matching on 2D points ⭐ pilot | Turn noise into shapes by following learned arrows |
| | 03 | From points to pictures | Generate small images, compare samplers, and use guidance |
| | 04 | Attention and the diffusion transformer | Build the transformer that replaces the simple network |
| | 05 | From pictures to video 🏁 1 | Train a video model whose objects move and bounce |
| | 06 | Is it any good? Measuring and debugging | Score motion and shape, and diagnose broken models from their clips |
| **II. Efficient and controllable** | 07 | Compress first: video autoencoders | Build a small one, reuse an open one, and measure the trade-off |
| | 08 | Train faster on one machine | Apply each speed-up and record its gain |
| | 09 | Data for video | Turn raw videos into clean, captioned clips |
| | 10 | Text and image control 🏁 2 | Generate a clip from a prompt or a starting picture |
| **III. World models** | 11 | One step at a time: causal video | Generate from the past only, reuse past work, and prove nothing leaks |
| | 12 | Actions: a world you can steer 🏁 3 | Control the generated world with key presses |
| | 13 | Long worlds: drift and memory | Show why quality falls over time and slow it down |
| | 14 | Fewer steps: real-time play 🏁 4 | Turn a slow model into one that plays live |
| **IV. Sound** | 15 | Sound as numbers | Compress sound and generate short effects |
| | 16 | Sound and picture together 🏁 5 | Generate both at once and measure their timing |
| **V. Pro** | 17 | Plan and scale: budgets, experts, cheaper attention | Predict a larger run and choose the right design |
| | 18 | Many GPUs | Split training and measure how well it scales |
| | 19 | Fine-tuning and preferences | Adapt a model with little data and improve it with feedback |
| | 20 | Smaller, faster, shipped | Compress the model and stream a live demo |
| | 21 | Capstone: build the world in one command | Join the playable world with sound, reproduce the full system, and publish a report card |

**Appendices:** A. framework primer · B. math refresher · C. map of open production models · D. troubleshooting and failure gallery · E. hardware and cost · F. glossary · G. practitioner path: fine-tune an open video model and turn it into a world model · H. license guide

**Dependencies between parts:** Parts 0 to II are read in order. Part III and Part IV both need Part II, but not each other. Chapter 16 therefore joins sound to whole clips, and chapter 21 joins sound to the playable world. Chapters 17 to 20 need Part III. The capstone (chapter 21) needs Parts III and IV, but not chapters 17 to 20, so its laptop and baseline tiers can be released earlier.

### Release slices

| Slice | Contents | What a learner has at the end |
|---|---|---|
| 1 (MVP) | Chapters 00–06, appendices A, B, D, F | Their own video model, measured and debugged |
| 2 | Chapters 07–10, appendices E, H | An efficient model that follows prompts |
| 3 | Chapters 11–14 | A world they can play in real time |
| 4 | Chapters 15–16, and the laptop and baseline capstone tiers | A playable world with sound |
| 5 | Chapters 17–20, appendices C, G | The skills to scale up and use open models |

The pro capstone tier is not part of a slice. It is released when a complete measured run exists (FR-051).

Two results in slice 5 need rented GPUs that have no budget, so they do not block its release. Chapter 18 is released with a measured two-process run on the reference laptop, and its GPU scaling shows "not yet measured" until someone measures it. Appendix G stays "coming" until a complete measured run of its recipe exists.

The Patterns Handbook, efficiency ledger, and failure gallery grow with every slice.

### Key Entities

- **Chapter**: one learning unit with a single source and generated views. Has goals, dependencies, time and compute estimates, runs, exercises, quiz, tests, expected results, and a last-checked date.
- **Track**: a path through the chapters for one type of learner or hardware.
- **Milestone**: a chapter that ends with a result the learner can watch, play, or hear.
- **Practice World clip**: a generated clip with its frames, true object positions, actions, caption, sound events, difficulty level, and seed.
- **Run**: one execution of a chapter or capstone with its settings, tier, hardware, seed, logs, sample clips, and results.
- **Checkpoint**: a saved model that starts a later chapter, with its license and the run that produced it.
- **Target**: an expected range for a result, linked to the run that measured it, or marked "not yet measured".
- **Pattern**: a reusable practice with its problem, use, measured benefit, and limits.
- **Ledger entry**: the measured effect of one efficiency technique on speed, memory, and quality.
- **Failure example**: one bug, its visible result, how to detect it, and its fix.
- **Report card**: the shareable result of a capstone run.
- **Reference resource**: an external paper, project, or dataset, with its license and last-checked date.

---

## Success Criteria *(mandatory)*

### Measurable Outcomes

**Learning**

- **SC-001**: At least 90% of learners who answer the feedback form see a generated clip on their own machine within **30 minutes** of starting setup.
- **SC-002**: Learners who know only basic Python train and score their own video model within **15 study hours** (chapters 00 to 06, median, excluding unattended training time).
- **SC-003**: At least 90% of learners who answer the feedback form rate each chapter "clear" or "very clear", and at least 80% finish the core exercises without opening the solution more than once.
- **SC-004**: After chapter 16, at least 85% of learners who answer the feedback form can correctly explain, in their own words, how flow matching works, why step-by-step video drifts, and how sound stays in time with the picture.

**Results**

- **SC-005**: The capstone finishes within these limits, using the same code for every tier:

  | Tier | Hardware | Limit | Result |
  |---|---|---|---|
  | Smoke | Any supported laptop | Under 30 minutes | Every stage runs |
  | Laptop | Reference laptop, under 16 GB of memory use | At most 12 hours | Playable Practice World with sound |
  | Baseline | One 24 GB GPU | At most 24 hours or US$50 | Larger, richer Practice World with sound |
  | Pro | One data-center GPU | At most 50 hours or US$300 | Playable recorded-game world. A planning target until the tier is released (FR-051) |

- **SC-006**: The live demo runs at **10 or more frames per second** on the reference laptop and **20 or more** on one 24 GB GPU, for that hardware's own capstone tier.
- **SC-007**: The final Practice World follows at least **90%** of actions correctly, and the average gap between an impact and its sound is under **100 milliseconds**.
- **SC-008**: The techniques in Part II together make training at least **3 times faster** than the simple version on the same machine, with equal or better quality scores.
- **SC-009**: The few-step model is at least **5 times faster** than its slow teacher, with no more than a **10%** drop in the main quality scores.

**Quality**

- **SC-010**: 100% of released chapters include every required part and pass the readability checks.
- **SC-011**: 100% of quick runs finish in under 10 minutes on a laptop without graphics acceleration, and all pass on the three major desktop systems.
- **SC-012**: 100% of released training chapters have measured reference results. None shows "not yet measured" for a required target at release.
- **SC-013**: Learner-facing pages contain zero links to unreleased chapters. Broken external links are fixed or replaced within 30 days.
- **SC-014**: 100% of reused parts and datasets have a recorded license, and every released chapter has been re-checked within the last 6 months.

---

## Assumptions

- **Audience:** learners can read and write basic Python. No deep-learning knowledge is assumed.
- **Relationship to Omni-from-Scratch:** this course stands on its own. It teaches only the attention and training basics that video needs, and points to Omni-from-Scratch for language models, tokenizers, and speech. No code dependency exists between the two projects.
- **Tools:** Python with plain, readable deep-learning code, as in the reference project. High-level training libraries appear only in comparison and practitioner sections. Final choices belong to the planning phase.
- **Reference laptop:** an Apple M4 Pro laptop with 24 GB of memory. Every laptop run stays under 16 GB of total memory use, including the system, so it should also fit on a 16 GB laptop. Pages with laptop results name this machine and warn that other laptops may be slower. Laptops without graphics acceleration use quick runs, provided checkpoints, or a free cloud notebook.
- **Meaning of "from scratch":** learners write and train every core idea at small scale. Large pretrained parts are reused only as FR-053 allows.
- **Scope of results (confirmed 2026-12-24):** the course trains *narrow* models: small worlds and short prompts. It does not promise a general text-to-video model, because published examples report from about 18,000 to 665,000 GPU hours, or budgets near US$200,000 (see [resources, section 14](../../docs/resources.md#14-what-training-costs)).
- **Basis for targets:** two outside results suggest the limits are realistic. A small public video transformer reports about 8.5 hours of training on an Apple M4. The WDDQ paper reports a Minecraft world model trained in under 50 hours on one GPU. These are not our own measurements, so FR-060 requires trial runs before each slice.
- **Largest open risks:** few-step training and joint sound at laptop scale have no small public example that we found. They need the earliest trial runs. The largest risk is the capstone model, which must be steerable, fast, and have sound at the same time. Planning confirmed that the recorded-game data for the pro tier is CC0. Some of the game's art needs credit.
- **Closed commercial models:** no architecture report was found for Veo 3.1, Kling 4.0, or Seedance 2.5, and no open weights for Wan 3.0. The course teaches from open models with permissive licenses.
- **Language and format:** plain English text in a public repository with notebooks and a website. Recorded video lectures and translations are out of scope for the first version.
- **Licensing of the course:** code under the repository's existing open license. Written text and images use CC BY 4.0 (FR-061).
- **Testing budget:** the project spends at most about US$150 in total on rented GPUs for testing the capstone. This covers the baseline tier only: three runs at its US$50 limit, with nothing left for failed runs. Chapter 18 and appendix G have no rental budget (see Release slices). Trials therefore start small, and results are still shown as a range (FR-031).
- **Learner feedback:** SC-001 to SC-004 are measured after release, from the public feedback form, so they do not block a release. Each one shows "not yet measured" until at least 10 learners, including at least 5 beginners, have answered. People who choose to answer may not represent all learners, and the results say so.
- **Out of scope:** realistic humans, voice cloning, production-scale training, robotics deployment, and building a language model or text encoder from scratch.
- **Dependencies:** the curated list in `docs/resources.md`, open pretrained compression and text parts, and openly released recorded-game video.
