# Leaderboard

Here you can share the report card of your own world from chapter 21, and see what others have built.

**Compare only cards of the same tier.** A world from a large GPU is not better work than one from a laptop. It only had more time. That is why each tier has its own table.

A weak card is welcome. It shows honestly what the recipe can do on your computer, and that helps the next learner.

<!-- tables: made by tools/check_leaderboard.py -->

## The laptop tier

There are no cards yet. Yours can be the first one.

## The baseline tier

There are no cards yet. Yours can be the first one.

## The pro tier

This tier is coming.

<!-- end of tables -->

## Share your card

1. Build a world: `uv run flowworld capstone --tier laptop`. At the end, the command says if the card can be shared.
2. Copy `runs/capstone-laptop/report-card.json` to `leaderboard/laptop/<your-name>.json`. Use small letters, numbers, and hyphens for the name. It will be public, so a nickname is fine.
3. Run `uv run python tools/check_leaderboard.py`. It checks all cards, and adds yours to the table.
4. Open a pull request with the card and this page.

## Rules

- **The card comes from the command.** Do not change numbers by hand. The card names the version of the code, the settings, and the seed. So everybody can repeat your run.
- **One card shows one run.** Do not pick the best of many runs without saying so in the pull request.
- **Name every borrowed part.** If you used a model that others have trained, it must be in `reused_parts`.
- **Stay within the tier.** The laptop tier has 12 hours, and less than 16 GB of memory in use. The baseline tier has 24 hours, or 50 US dollars.

## How to read a table

Read each row as a whole. `action` and the frames per second say if you can play. A small `sync_ms` means something only if the same number with the sound of another clip is much larger. And a `drift` below 0 says that the world gets worse while you play. Chapter 06, about measuring, explains the scores.
