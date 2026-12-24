# CLAUDE.md

Instructions for Claude Code working in this repository. Read this file fully before doing anything.

## What this project is

Course project for AI5109 Hands-on Deep Learning (Plaksha University, lead instructor Prof. Hamed Hassani). Team: Ajay Sharma and Sarthak Monga. **Submission: Tue 29 Dec 2026**, followed by a 10-minute presentation where the instructors ask questions about the code.

The course assigned a notebook: "Natural-looking adversarial examples using diffusion models". We complete it, then add an extension:

> **Do natural adversarial examples exploit superposition?** We train sparse autoencoders (SAEs) on the victim classifier and compare how FGSM (off-manifold) and diffusion-guided (on-manifold) attacks change its internal features. We test this causally, check it in a toy model of superposition, and retrain victims with controlled superposition.

The full design, hypotheses, metrics, plan and diagrams are in `docs/project-guide.html`. Read it. `prereg.md` holds the draft hypotheses. `docs/PLAN.md` is the current schedule.

## Hard rules

1. **Never implement the three graded TODO functions.** The assignment says students must write that code themselves. These are `targeted_fgsm`, `attack_predictor` (the guided-diffusion noise correction) and `defense_predictor` (the classifier-guidance defense). Do not fill them in the notebook. Do not write equivalent working code anywhere in `src/` or elsewhere, including PGD on the victim, which is iterated FGSM. (The perturbation attack on the Layer 1 toy model is a different, ungraded attack and is fine to write.) In `src/attacks.py`, keep these as stubs that raise `NotImplementedError("Ajay implements this from the notebook")`, with a docstring giving the signature and shapes. Ajay pastes his own versions in. Until then, experiments run end to end with the clearly labelled placeholder `random_sign_perturbation` so the pipeline can be tested.
2. **`reference/` is read-only.** It holds course materials (the original assigned notebook, lecture notebooks, homework). It is gitignored. Never edit, move or commit anything in it.
3. **Git.**
   - Commits must be authored as Ajay. The repo-local git config already sets `user.name "Ajay Sharma"` and `user.email "60848188+NatalTiger26@users.noreply.github.com"`. Do not change it.
   - Never add `Co-Authored-By`, `Claude-Session` or "Generated with Claude Code" lines to commits or PRs. `.claude/settings.json` turns off the automatic trailer. Write plain commit messages.
   - Small, focused commits with clear messages.
   - Never force-push, never rewrite history, never delete branches. Never push to `main` unless Ajay asks. Work on a feature branch.
4. **Every line must be explainable.** Ajay and Sarthak will be questioned on the code. Write simple, readable PyTorch. No clever abstractions, frameworks or metaprogramming. Every function gets a docstring with argument and return tensor shapes. Comments explain *why*, not *what*. Prefer 3 clear lines over 1 dense line.
5. **Dev vs holdout.** Use the notebook's exact data split, `eligible`, `dev_idx` and `holdout_idx` (seeded). All exploration and tuning uses the dev batch only. **Never run confirmatory analyses on the holdout.** Ajay runs those on Sat 26 Dec after `prereg.md` is final. `prereg.md` is a DRAFT until Ajay commits a final version.
6. **Honest results.** If something fails or a number looks wrong, say so in the morning report. Never tune silently until a hypothesis "works". Report negative results with intervals.
7. **Compute.** Apple Silicon Mac (M4, 16 GB). CPU is enough: every model here is a tiny MLP or CNN on 8×8 images. Keep every run to minutes. Do not assume a GPU.
8. **Environment.** Python 3.12 via `uv`. Use `uv sync`, `uv add`, `uv run`. Never use bare `pip install`.
9. **AI disclosure.** The course requires disclosing AI-written code. Keep `docs/AI_USE.md` up to date: list each file or function you wrote or substantially changed.
10. **No network data downloads** beyond `uv` packages. The data is `sklearn.datasets.load_digits`, which ships with scikit-learn.
11. **Keep the status page current.** When a task in `status/status.yaml` starts, finishes or gets stuck, update its `state` (and `updated` at the top) in the same commit as the work, then run `make status` and commit `status/index.html` too (`make hooks` does the rebuild automatically on every commit). Add new tasks there rather than only in chat. The tests and CI fail if the page is out of date.

## Where things are

| Path | What |
|---|---|
| `notebook/project_notebook.ipynb` | Working copy of the assigned notebook. Ajay completes the TODOs and written answers here. This is the main submission |
| `reference/` (gitignored, read-only) | Original assigned notebook, lecture notebooks (`Diffusions_PU_Fall_2026.ipynb` has an optional MNIST UNet block, `AdversarialExamples_PU_Fall_2026.ipynb`, `Autoencoders_PU_Fall_2026.ipynb`), homework (`HW3.ipynb` has adversarial training, `HW5_Diffusion_Models.ipynb`) |
| `docs/project-guide.html` | Full project design with diagrams |
| `docs/PLAN.md` | Day-by-day plan and owners |
| `docs/OVERNIGHT_TASKS.md` | Task list for unattended runs |
| `docs/MORNING_REPORT.md` | Written by Claude Code during unattended runs: what was done, what failed, open questions |
| `docs/CODE_WALKTHROUGH.md` | Plain-language explanation of every file and function, for presentation prep |
| `docs/COURSE_CONTEXT.md` | Assignment rules, grading, deadlines |
| `prereg.md` | Hypotheses H1 to H5 (draft until Ajay finalises) |
| `status/status.yaml` → `status/index.html` | Live project status: timeline, who is waiting on whom, repo checks. Edit the YAML, then `make status` |
| `.github/workflows/checks.yml` | CI on every push and PR: tests, status page check, status summary on the run page |
| `src/` | Library code |
| `experiments/` | One script per figure or table. Reads a config, writes CSV to `results/`, figures to `results/figures/` |
| `tests/` | `uv run pytest` |

## How the notebook provides the models

The assigned notebook embeds all pretrained weights in a base64 string `WEIGHTS` (a zip of `.npy` arrays) in a code cell. It defines the data split, the noise schedule (`T=100`, cosine, `a_t`, `b_t`), `time_features`, `forward_noise`, the victim MLP (64→96→64→10), the denoiser (75→192→192→64), the noisy classifier (75→128→96→10), an sklearn SVC judge (`ref`), and the dev/holdout split. `src/models.py` must reproduce all of this **exactly**, by reading `reference/Project_Diffusion_Adversarial_Examples_PU_Fall_2026.ipynb` (or `notebook/project_notebook.ipynb`) and extracting the given cells. Do not modify them. The notebook has no saved outputs, so a test must execute the notebook's given cells (with plotting stubbed out) and check that `src/models.py` reproduces the same accuracies, indices and targets.

## Commands

```bash
uv sync                 # install
uv run pytest -q        # tests
make toy                # Layer 1 toy model experiment
make sae                # train and evaluate SAEs on the victim
make all                # everything that runs without the graded TODO functions
make status             # rebuild the status page after editing status/status.yaml
make hooks              # once per clone: rebuild the status page on every commit
```
