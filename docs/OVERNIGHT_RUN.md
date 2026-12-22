# Running Claude Code overnight

How to start an unattended run before sleeping, and what to check in the morning.

## Before you start (5 minutes)

1. **Power and sleep.** Plug the Mac in and leave the lid open. Closing the lid sleeps the Mac and stops the run. The `caffeinate` command below keeps it awake while Claude Code runs. The display can turn off, that's fine.
2. **Update Claude Code.** Run `claude --version`, then `claude update` if it's not current. Auto mode and `/goal` need a recent version.
3. **Open the repo and run the one-time setup.**
   ```bash
   cd ~/Documents/Personal\ Projects/superposition-adversarial-examples
   bash scripts/setup.sh
   ```
   This connects the folder to GitHub (it was copied in without its `.git` folder), sets your commit identity for this repo, and creates `.claude/settings.json` and the `Makefile`. It ends by listing the new files, which is expected.

## Start the run (interactive, recommended)

Interactive mode is better overnight than `-p`. If you hit a usage limit, the goal pauses and can pick up again when the limit resets, and it gets automatic retries and check-ins.

```bash
caffeinate -ims claude --model opus --effort xhigh --permission-mode auto
```

- `--model opus` is the strongest general model (`best` is the same alias). If your plan includes Fable, `--model fable` is meant for the hardest, longest tasks, but it uses your limits faster, so the run may pause earlier.
- `--effort xhigh` thinks harder per step than the default `medium`.
- `--permission-mode auto` lets a safety classifier approve routine actions instead of asking you. It still blocks destructive ones such as force pushes and `git reset --hard`.

If Claude Code asks whether to trust the folder, say yes. Then run `/status` and check that "Project settings" is listed. That file turns off the Claude co-author line in commits.

Copy the goal text to the clipboard **in a second terminal tab**:

```bash
pbcopy < ~/Documents/Personal\ Projects/superposition-adversarial-examples/docs/overnight_goal.txt
```

Back in Claude Code, type `/goal ` (with a space), paste, and press Enter. The goal starts working right away.

**Watch the first 5 minutes before you sleep.** It should create the branch `overnight/2026-12-23` and make the first commit. Check that commit from the second tab:

```bash
git log -1 --format='%an <%ae>%n%n%B'
```

The author must be `Ajay Sharma <60848188+NatalTiger26@users.noreply.github.com>`, with no `Co-Authored-By` line. If anything looks wrong, press Esc and fix it before leaving it.

## Alternative: non-interactive

```bash
bash scripts/overnight.sh
```

This runs the same goal with `claude -p`, logs every message to `logs/`, and keeps the Mac awake. It won't wait out a usage limit the way an interactive session can.

## In the morning

1. In the Claude Code window, run `/goal` with no argument to see whether the goal finished, paused or is still running.
2. Read `docs/MORNING_REPORT.md`.
3. Check the work:
   ```bash
   git switch overnight/2026-12-23
   git log --format='%h %an %s' main..HEAD
   git log main..HEAD --format=%B | grep -iE 'co-authored|claude' || echo "no AI trailers"
   uv run pytest -q
   ```
4. Read `docs/CODE_WALKTHROUGH.md` alongside the code. Question anything you can't explain.
5. When you're satisfied, merge it, for example by opening a pull request on GitHub and merging it there.
6. **Then write the three graded notebook functions yourself** and paste them into `src/attacks.py` (see `docs/PLAN.md`).

## If the run stopped early

- **Usage limit:** an interactive session waits and resumes when the limit resets. If it didn't, run `claude --continue` in the repo and set the goal again.
- **A goal-clearing error** (login expired, model unavailable): fix it, then `claude --continue` and `/goal <same text>`.
- **It finished early:** that's fine. Give it the next tasks from `docs/PLAN.md`, or start a second overnight run tomorrow with a new task list.
