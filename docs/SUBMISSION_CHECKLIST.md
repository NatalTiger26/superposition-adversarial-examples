# Submission checklist (Tue 29 Dec 2026)

> Written by Claude Code on 27 Dec 2026. "Checked" items were tested that morning. The rest need Ajay or Sarthak.

## Must be done before submitting

- [x] `prereg.md` final and committed (27 Dec).
- [x] `prereg.md` pushed, then `make confirmatory` and the holdout figures (27 Dec, run once).
- [x] Holdout results, documents, H5 check and MNIST dev study merged to `main` (PR #6, 27 Dec).
- [x] Branch `feature/h1-reversal-2026-12-27` (why H1 reverses on MNIST, report abstract) pushed and merged (PR #8, 27 Dec).
- [x] Notebook written answers in cells 11, 18, 23, 28, 35 and 45 (pasted 29 Dec; how they were written is in `docs/AI_USE.md`).
- [x] The 24 blind labels in cell 42 (made by Sarthak, entered 28 Dec).
- [x] Notebook run from top to bottom and **saved with its outputs** (28 Dec). Run it again if any code cell changes; pasting
      written answers does not need a new run.
- [x] Every holdout slot in `docs/REPORT_DRAFT.md` filled (27 Dec).
- [x] Sarthak's report sections 3.1, 3.5, 3.6 and 3.7 replaced (PR #10, merged 29 Dec).
- [x] DRAFT note replaced (29 Dec). It says that Ajay's sections are still Claude Code's draft, with corrected facts. Change it if they are rewritten.
- [ ] "Reviewed by" filled in `docs/AI_USE.md` for the files you have really read. Since 29 Dec that file says openly that not everything
      has been read yet. Update that sentence if it changes.
- [x] Superposition project approved by Prof. Hassani on 25 Dec (`docs/COURSE_CONTEXT.md`).
- [ ] **Instructor access.** Decided: make the repo public. Do it on 29 Dec, after the last push, and open the link in a private
      browser window to check it. See the last section first.

## Checked on 27 Dec

- [x] Only notebook cells 13, 20, 30, 32 and 37 differ from the assigned notebook (the three exercises and the frozen settings).
      Since 28 Dec also cell 42 (the blind labels).
- [x] No file from `reference/` and no annotator files are tracked. Tracked on purpose: the two SAE files the prereg fixes, and
      `study/key.csv` (labelling is closed; it holds no personal data).
- [x] No passwords, tokens or keys found in tracked files.
- [x] Links between the Markdown files work.
- [x] Largest tracked file 2.3 MB (the MNIST denoiser); the whole Git history is about 5 MB.

## Final commands

```bash
git switch main && git pull
uv sync
uv run pytest -q
uv run python status/build.py --check
make preflight                       # says "Ready" once the prereg is final
grep -n "\[HOLDOUT" docs/REPORT_DRAFT.md    # should print nothing
```

For a zip without private files: `git archive --format=zip -o submission.zip main`. It holds tracked files only.

## CI

GitHub's free Actions minutes for December are used up, so the red cross on GitHub means the job never started, not that a test
failed. Show the local test output if asked.

## Before making the repo public

- [ ] Commit history contains Sarthak's personal email address. Ask Sarthak first.
- [ ] The tracked `study/` images and `results/study/per_item.csv` hold no names, but tell the annotators.
- [ ] The notebook is course material, and `src/mnist.py` contains the course's U-Net. Ask whether both may be published.
