# Contract: Chapter Anatomy

Every chapter folder matches this layout. `tools/check_chapters.py` enforces it (FR-008, FR-021, FR-056).

```text
chapters/chNN_slug/
├── chapter.toml        # metadata (data-model §1)
├── main.py             # THE SOURCE: cells marked "# %%" and "# %% [markdown]"
├── main.ipynb          # generated notebook, no stored outputs
├── README.md           # generated page, with previews and expected output
├── summary.py          # generated stand-alone script
├── configs/
│   ├── smoke.toml      # under 10 minutes on a CPU-only laptop
│   ├── laptop.toml     # training chapters 02–16: visible, scored result
│   └── full.toml       # optional: one 24 GB GPU
├── exercises.py        # at least 3: easy, core, stretch
├── exercises.ipynb     # generated from exercises.py, no stored outputs
├── solutions.py
├── quiz.toml           # 3–5 questions with explained answers
├── failures.toml       # the "Break it on purpose" bug(s), feeds the failure gallery
├── tests/              # see "Tests"
├── media/              # small previews (GIF, PNG, WAV), at most 3 MB per chapter
└── bonus/              # optional, clearly marked
```

## Sections of `main.py`, in order

1. Title, then **In one sentence** (at most 30 words) and **Everyday analogy** (at most 3 sentences)
2. **What you will make**: preview media, plus one diagram in the shared color code
3. **At a glance**: goals, needed chapters, reading time, last-checked date, and time, memory, and cost per run. Then **How to use this page** and a short plan of the sections
4. **Concept sections** (at most 5 new ideas). Each one: picture and plain words → tiny example by hand → simple code → test → efficient version if any → measured comparison
5. **Break it on purpose**: predict, run the bug, look at the result, detect it, fix it
6. **Common problems**: at least 3 rows of symptom, cause, fix
7. **In real models**: link to the same idea in an open model, what is the same, what differs (chapters 00 and 01 are exempt)
8. **Scale-up path**: what changes at 10 and 100 times the size
9. **Recap**: exactly 5 one-sentence points
10. **Check yourself** (quiz), **Exercises**, **Further reading** (at least 3 links into `docs/resources.md`), **Feedback**

Every runnable cell is followed by an **Expected output** block.

## Cell tags

| Tag | Effect |
|---|---|
| `summary` | The cell is included in `summary.py`. The last one defines `main(argv=None)` |
| `export=flowworld/<path>.py` | The cell is written into that library module |
| `compare=chNN:<Name>` | The page shows a "What changed" box: a line diff against that earlier class or function (FR-011) |
| `skip-smoke` | The cell is skipped in automatic runs |

## Marks that the build fills in

| Mark | Becomes |
|---|---|
| `{{result:ID.METRIC}}` | the measured range with a link, or "not yet measured" |
| `{{reading_minutes}}` | the reading time, rounded up to 5 minutes |
| `{{last_checked}}` | the date in `chapter.toml` |
| `{{quiz}}` | the questions of `quiz.toml`, with folded answers |

## What the build adds to the notebooks

Colab and Kaggle open one notebook without the rest of the project. So `tools/notebook_parts.py` adds these parts to `main.ipynb` and `exercises.ipynb`. The page `README.md` does not get them.

- **A menu** below the title: the chapter before, the next one, the exercises, and a folded list of the whole course. The first line is repeated at the end. Titles, parts, and order come from each `chapter.toml`.
- **A setup cell** that downloads the course on Colab and Kaggle. Elsewhere, it does nothing.
- **Full addresses** for pictures and links. They point to the branch `main`.

A released chapter shows an unfinished one as "coming", without a link (FR-058). Notebooks of drafts do link to other drafts, because no learner page leads to them yet. So after a change of `status`, build all notebooks again.

There is no notebook with solutions. The exercises link to `solutions.py`, so nobody sees an answer by accident.

## Rules checked automatically

| Rule | Limit |
|---|---|
| Reading time (words ÷ 180, plus 30 seconds per code cell) | at most 60 minutes |
| New core ideas (`ideas` in `chapter.toml`, each one a glossary term) | at most 5 |
| Sentence length | average at most 20 words, longest 35 |
| Code cell | at most 40 lines, and directly preceded by prose |
| Terms and abbreviations | explained on first use and present in `docs/glossary.md` |
| Generated files | identical to what `main.py` and `exercises.py` produce |
| Links | none to a chapter whose status is not `released` |
| Pictures and animations | each one has a text description (FR-065) |
| Sounds | each one has a matching visual, such as a waveform with impacts marked |
| Diagram and chart colors | only from the shared color list in `docs/conventions.md`, which color-blind learners can tell apart |

**Other learner pages.** Appendices, `docs/`, `README.md`, and `CONTRIBUTING.md` follow the rules for sentence length, terms, links, pictures, sounds, and colors. Tables and lists of links, such as `docs/resources.md`, are checked for links only. An appendix also has a short `chapter.toml` (data-model §1).

Checked by a reviewer: hand-checkable examples, tone, formula explanations (FR-017), honest claims, useful text descriptions, and color never being the only clue (FR-065).

## Tests

| File | Needed when |
|---|---|
| `test_correct.py` | always, except chapter 00: compare with PyTorch or hand-worked values |
| `test_same_answer.py` | the chapter has an efficient version |
| `test_tiny_batch.py` | the chapter trains a model: memorize one small batch |
| `test_no_future_leak.py` | the chapter defines or changes a causal model |
| `test_smoke.py` | always: run `summary.py` with `smoke.toml` |
