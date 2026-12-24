<!--
Sync Impact Report (template → 1.0.0, 2026-12-24)
Temporary review notes. Remove this comment before committing.

- Version change: (unversioned template) → 1.0.0 (first adoption)
- Principles defined (all new; adapted from Omni-from-Scratch 1.1.0 unless marked NEW):
  - [PRINCIPLE_1_NAME] → I. Learner-First Clarity
  - [PRINCIPLE_2_NAME] → II. See It Early (NEW)
  - [PRINCIPLE_3_NAME] → III. Honest From-Scratch
  - [PRINCIPLE_4_NAME] → IV. Runs Small, Scales Clearly
  - [PRINCIPLE_5_NAME] → V. Prove It Correct (NON-NEGOTIABLE)
  - Added → VI. Measure, Then Optimize
  - Added → VII. No Unmeasured Numbers (NEW, NON-NEGOTIABLE)
  - Added → VIII. Reproducible by Default
  - Added → IX. Simple, Hackable, Single-Source
  - Added → X. Ship Finished Slices (NEW)
- Added sections: Technical and Content Constraints; Development Workflow and Quality Gates
- Removed sections: none
- Templates: none modified (they read this file at runtime)
- Deferred placeholders: none
- Open decision recorded as a rule: the license for course text must be chosen before release 1
-->

# Flow-Video-World-from-Scratch Constitution

## Core Principles

### I. Learner-First Clarity

Every piece of content exists to help a learner understand, not to impress.

- Each concept MUST follow this order: intuition with a picture → tiny example checked by hand →
  simple code → correctness test → efficient version, where one exists → measured comparison.
- Every formula MUST come with its meaning in plain words, a worked example with numbers, and the
  matching line of code.
- Every technical term and abbreviation MUST be explained on first use in a chapter and listed in
  the glossary.
- Every chapter MUST stay within the reading-time, new-idea, sentence-length, and code-size limits
  set in the spec. These limits MUST be checked automatically where they can be measured.
- The course MUST use one convention for the direction of time in flow matching, and one name for
  each thing, everywhere.
- Chapter 02 is the pilot chapter. When in doubt about tone or depth, match it.

Rationale: the promise is "zero to pro". If a beginner cannot follow it, nothing else counts.

### II. See It Early

Learners stay motivated, and find bugs, when they can see and hear results.

- The first session MUST end with a generated clip on the learner's own machine.
- Every chapter MUST open with a preview of its result. Every milestone MUST end with something the
  learner can watch, play, or hear.
- Motion and sound MUST be shown with animation, video, or audio, not only described.
- Every training run MUST save sample clips at regular intervals. Loss alone MUST NOT be used as
  evidence that a video model works.
- Every chapter MUST let the learner break something on purpose and see what that bug looks like.

Rationale: a falling loss can hide a frozen or melting video. Looking at samples is both the best
reward and the best debugging habit.

### III. Honest From-Scratch

"From scratch" means the learner writes and understands the core.

- The core path MUST be hand-written in plain framework code. High-level training or modeling
  libraries MAY appear only in clearly labeled comparison, bonus, or practitioner sections.
- The default capstone MUST train the video, world, and joint sound parts from scratch. Pretrained
  parts MAY be used only for video compression, sound compression, and text understanding.
- Every pretrained part MUST be labeled where it is used, with its license, and explained in a
  chapter. A laptop-tier capstone with no pretrained parts MUST exist.
- The course MUST state plainly what its models cannot do. It MUST NOT suggest that a learner can
  train a general text-to-video model on a small budget.

Rationale: shortcuts are fine when they are visible and reversible. Hidden ones break trust.

### IV. Runs Small, Scales Clearly

Every lesson MUST be useful to someone with modest hardware.

- Every chapter MUST have a quick run that finishes in under 10 minutes on a laptop without
  graphics acceleration.
- Core training chapters MUST also have a laptop run with a visible, scored result, within the time
  limits in the spec.
- All capstone tiers MUST share the same code and differ only in settings. Their time and cost
  limits are set in the spec.
- A chapter that needs an earlier model MUST offer a provided checkpoint.
- The core path MUST NOT require one hardware brand. Known differences MUST be documented.
- Every run MUST show its expected time, memory, download size, and cost before it starts.

Rationale: access to compute should not decide who gets to learn.

### V. Prove It Correct (NON-NEGOTIABLE)

Every component MUST be shown to be correct before it is used or optimized.

- Each model component MUST have automated tests against a trusted implementation or known values.
- Each training stage MUST have a "memorize one tiny batch" test and a quick-run test.
- Each efficient version MUST be tested for agreement with its simple version, within a stated
  tolerance.
- Every causal model MUST have a test that changes the future and proves the past does not move.
- The Practice World MUST provide true answers, and its own correctness MUST be tested first,
  because every score depends on it.
- A change MUST NOT merge while any required test fails on a supported desktop system.

Rationale: bugs in these models rarely crash. They only make results a little worse.

### VI. Measure, Then Optimize

Efficiency is a core goal, so it needs evidence.

- Every efficiency technique MUST come with a benchmark of speed, memory, and quality against the
  same simple baseline, which learners can run on their own machine.
- Every gain or loss MUST be recorded in the efficiency ledger, including techniques that did not
  help.
- A bottleneck MUST be measured before it is optimized.
- Each pattern in the handbook MUST say when not to use it.

Rationale: unmeasured speed-ups teach superstition, not engineering.

### VII. No Unmeasured Numbers (NON-NEGOTIABLE)

The course MUST NOT present a guess as a result.

- Every reported course result MUST link to the run that produced it, with settings, seed,
  hardware, and date. Results that vary MUST be shown as a range.
- Anything not yet measured MUST say "not yet measured". Planning targets MUST be labeled as
  targets.
- Numbers from outside sources MUST be cited and kept separate from the course's own results.
- Claims about closed commercial models MUST cite a public source or be marked as unknown.
- When a target is missed, the target MUST be corrected in the open. The result MUST NOT be hidden.

Rationale: learners use these numbers to judge their own work and to spend their own money.

### VIII. Reproducible by Default

Anyone MUST be able to get the documented result from a clean copy of the project.

- Every run MUST use a recorded seed, a pinned environment, and a small settings file. Unknown
  settings MUST cause a clear error.
- The same Practice World seed and settings MUST always produce the same clip.
- Long runs MUST be able to resume. Checkpoints MUST record the settings and data that made them.
- The capstone MUST be one command, with a quick version, and MUST produce a report card.
- The core path MUST NOT depend on an external dataset. Any external dataset MUST have a card with
  its source, size, license, and an alternative.

Rationale: a result that cannot be repeated cannot be learned from, compared, or trusted.

### IX. Simple, Hackable, Single-Source

Code and content MUST stay small, readable, and consistent.

- Each chapter MUST have exactly one runnable source. Its notebook, web page, and script MUST be
  generated from it, and automation MUST fail if they differ.
- Finished code MUST move into the shared library instead of being copied. Chapters MUST show what
  is new or changed.
- Flat, explicit code MUST be preferred over abstraction. A new abstraction MUST have at least two
  real uses.
- New dependencies MUST be justified in the plan and pinned.

Rationale: learners read every line, so every unneeded line costs them time.

### X. Ship Finished Slices

Learners benefit from finished chapters, not from plans or tools.

- Work MUST follow the release slices in the spec. Each slice MUST be useful on its own.
- Before a slice's chapters are written, trial runs MUST show that its time, memory, and quality
  targets are realistic.
- A supporting tool MUST be built only when a chapter in the current slice needs it.
- The pilot chapter MUST be finished, and learner feedback reviewed, before other chapters are
  written.
- Learner-facing pages MUST NOT link to chapters that are not released.

Rationale: early feedback is cheap. Rewriting twenty chapters is not.

## Technical and Content Constraints

- **Stack:** Python with plain PyTorch for the core path. Any other framework or major tool MUST be
  justified in the plan's Constitution Check.
- **Hardware:** a recent 16 GB laptop, one 24 GB GPU, and one data-center GPU are the reference
  machines. The spec defines what runs on each.
- **Licenses:** every dataset, checkpoint, and reused part MUST state its license and any regional
  or commercial limits. Code with no license, or with non-commercial terms, MUST NOT be copied into
  the course. It MAY be linked and explained.
- **Course license:** code uses the repository's license. A license for the course text MUST be
  chosen before the first release.
- **Responsible use:** the course MUST include guidance on generated video and sound. It MUST NOT
  include demos that imitate real people.
- **Language:** plain English that translates well.
- **Scope guard:** general text-to-video at production scale, realistic humans, voice cloning, and
  robotics deployment are out of scope unless this constitution and the spec are amended.

## Development Workflow and Quality Gates

- **Spec-driven flow:** changes of chapter size or larger MUST follow specify → clarify → plan →
  tasks → implement. Every plan MUST include a Constitution Check against Principles I to X.
- **Definition of Done for a chapter.** All of these MUST hold before release:
  1. Every required chapter part is present, and the readability checks pass.
  2. Correctness tests, the tiny-batch test where training is involved, and the quick run pass on
     Linux, macOS, and Windows.
  3. The generated notebook, web page, and script match the chapter source.
  4. Required results are measured and linked to their runs. None says "not yet measured".
  5. The failure gallery, efficiency ledger, handbook, and glossary are updated where relevant.
  6. All licenses are recorded, and all links work and point to released content.
  7. The changelog is updated and the last-checked date is set.
- **Drafts:** an unfinished chapter MAY merge if it is clearly marked as a draft and is not linked
  from learner-facing pages. Its tests MUST still pass.
- **Review:** every change MUST be checked against this constitution. A justified exception MUST be
  recorded in the plan's Complexity Tracking table, with the simpler option that was rejected.
  Principles V and VII allow no exceptions.
- **Freshness:** every released chapter MUST be re-checked at least every 6 months.

## Governance

- This constitution takes priority over other project practices. If the spec, plan, or tasks
  conflict with it, they MUST be changed, or this document MUST be amended first.
- **Amendments:** each one is proposed in a pull request that states the change, the reason, and the
  effect on existing chapters. It takes effect when the project owner approves and merges it.
- **Versioning:** MAJOR when a principle is removed or changed in an incompatible way. MINOR when a
  principle or section is added or clearly expanded. PATCH for wording and clarification.
- **Compliance:** the plan's Constitution Check, code review, and automated chapter checks enforce
  these rules. The project owner MUST review compliance before each release slice.

**Version**: 1.0.0 | **Ratified**: 2026-12-24 | **Last Amended**: 2026-12-24
