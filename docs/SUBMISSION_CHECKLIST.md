# Submission checklist (Tue 29 Dec 2026)

> Written by Claude Code on 27 Dec 2026. "Checked" items were tested that morning. The rest need Ajay or Sarthak.

## Must be done before submitting

- [x] `prereg.md` final and committed (27 Dec).
- [ ] `prereg.md` pushed, then `make confirmatory` and the holdout figures.
- [ ] Notebook written answers in cells 11, 18, 23, 28, 35 and 45 (all blank on 27 Dec).
- [ ] The 24 blind labels in cell 42 (Sarthak), before anyone looks at cell 44.
- [ ] Notebook run from top to bottom and **saved with its outputs** (no cell has outputs on 27 Dec).
- [ ] Every `[HOLDOUT]` slot in `docs/REPORT_DRAFT.md` filled, the text rewritten in your own words, and the DRAFT note removed.
- [ ] "Reviewed by" filled in `docs/AI_USE.md`. That file and the README say you have read and understood all of the code, so
      this has to be true when you submit.
- [ ] Any reply to the 21 Dec email proposing the superposition part of the project, recorded in `docs/COURSE_CONTEXT.md`. If none
      came, write that. This is about the project's content, not about more time.
- [ ] **Instructor access.** Decided: make the repo public. Do it on 29 Dec, after the last push, and open the link in a private
      browser window to check it. See the last section first.

## Checked on 27 Dec

- [x] Only notebook cells 13, 20, 30, 32 and 37 differ from the assigned notebook (the three exercises and the frozen settings).
- [x] No file from `reference/` and no annotator files are tracked. Tracked on purpose: the two SAE files the prereg fixes, and
      `study/key.csv` (labelling is closed; it holds no personal data).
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

## Before making the repo public

- [ ] Commit history contains Sarthak's personal email address. Ask Sarthak first.
- [ ] The tracked `study/` images and `results/study/per_item.csv` hold no names, but tell the annotators.
- [ ] The notebook is course material. Ask whether it may be published.
