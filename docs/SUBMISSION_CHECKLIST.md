# Submission checklist (Tue 29 Dec 2026)

> Written by Claude Code on 27 Dec 2026. "Checked" items were tested that morning. The rest need Ajay or Sarthak.

## Must be done before submitting

- [ ] `prereg.md` final and committed, then `make confirmatory` and the holdout figures.
- [ ] Notebook written answers in cells 11, 18, 23, 28, 35 and 45 (all blank on 27 Dec).
- [ ] The 24 blind labels in cell 42 (Sarthak), before anyone looks at cell 44.
- [ ] Notebook run from top to bottom and **saved with its outputs** (no cell has outputs on 27 Dec).
- [ ] Every `[HOLDOUT]` slot in `docs/REPORT_DRAFT.md` filled, the text rewritten in your own words, and the DRAFT note removed.
- [ ] "Reviewed by" filled in `docs/AI_USE.md`. That file and the README say you have read and understood all of the code, so
      this has to be true when you submit.
- [ ] The professor's reply about the extension recorded in `docs/COURSE_CONTEXT.md` (still "pending").
- [ ] **Instructor access.** The repo is private and only Ajay and Sarthak can open it. Either add the instructors as collaborators
      (GitHub, Settings, Collaborators) or submit a zip.

## Checked on 27 Dec

- [x] Only notebook cells 13, 20, 30, 32 and 37 differ from the assigned notebook (the three exercises and the frozen settings).
- [x] No file from `reference/`, no checkpoints, no answer key and no annotator files are tracked.
- [x] No passwords, tokens or keys found in tracked files.
- [x] Links between the Markdown files work.
- [x] Largest tracked file 588 KB; the whole Git history is about 5 MB.

## Final commands

```bash
git switch main && git pull
uv sync
uv run pytest -q
uv run python status/build.py --check
make preflight                       # says "Ready" once the prereg is final
grep -n "HOLDOUT" docs/REPORT_DRAFT.md    # should print nothing
```

For a zip without private files: `git archive --format=zip -o submission.zip main`. It holds tracked files only.

## CI

GitHub's free Actions minutes for December are used up, so the red cross on GitHub means the job never started, not that a test
failed. Show the local test output if asked.

## Before making the repo public (after the presentation)

- [ ] Commit history contains Sarthak's personal email address. Ask Sarthak first.
- [ ] The tracked `study/` images and `results/study/per_item.csv` hold no names, but tell the annotators.
- [ ] The notebook is course material. Ask whether it may be published.
