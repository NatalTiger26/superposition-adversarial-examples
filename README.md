# superposition-adversarial-examples

Testing whether adversarial examples exploit superposition, using sparse autoencoders to compare off-manifold (FGSM) and on-manifold (diffusion-guided) attacks.

Course project for **AI5109 Hands-on Deep Learning: CNN and CV Applications** (Plaksha University, 2026–27). By Ajay Sharma and Sarthak Monga. Due Tue 29 Dec 2026.

## The question

Neural networks often represent more features than they have neurons. This is called superposition. A recent interpretability hypothesis (Gorton and Lewis, 2025) proposes that superposition is a major cause of adversarial vulnerability.

The assigned course notebook gives two very different attacks on the same digit classifier:

- **FGSM**, which adds noise-like changes that leave the space of real digits (off-manifold)
- **Diffusion guidance**, which redraws the digit and is meant to stay close to that space (on-manifold)

We open up the classifier with sparse autoencoders and ask whether both attacks work through superposition or only FGSM does. We test this causally with feature ablations, check it in a toy model where superposition is known exactly, and retrain victims with controlled amounts of superposition.

## Hypotheses

| | Prediction |
|---|---|
| H1 | FGSM changes more SAE features than the diffusion attack at matched pixel change |
| H2 | Features changed by FGSM are less target-selective and overlap more with target-class features |
| H3 | Resetting the top changed features restores the victim more than resetting random features |
| H4 | Victims with less superposition resist FGSM better, but not the diffusion attack |
| H5 | Adversarial training lowers superposition |

Full definitions and decision rules: [`prereg.md`](prereg.md). Full design with diagrams: [`docs/project-guide.html`](docs/project-guide.html).

## Results so far (dev batch, exploratory)

The final test on the 240 holdout images runs after `prereg.md` is final (H4 stays exploratory even then). Until then, these are
dev-batch numbers (200 images): see [`docs/DEV_RESULTS.md`](docs/DEV_RESULTS.md) for intervals and caveats.

- **H1 supported on dev.** At the same pixel change (RMSE 0.24), FGSM switches about one more SAE feature on or
  off than the diffusion attack. This holds on a CNN victim, for 20 SAE seeds and for 10 newly
  trained victims. But FGSM also moves the hidden layer 27% further, and at equal hidden change the difference disappears.
- **H2 inconclusive on dev.** We could not detect a difference in how target-specific the features each attack pushes
  up are, or in how much they overlap with the target's features. This one is fragile: on a second computer the retrained SAE
  differs and the H2 decision changes in 4 of 7 variants ([`results/platform_check/`](results/platform_check/README.md)).
- **H3 supported on dev.** Resetting the 2 most-changed features undoes 77% (FGSM) and 92% (diffusion) of attacks,
  against 19% and 32% for 2 random active features. The two features hold about half of the attack's change; moving the
  whole activation the same distance back towards clean works almost as well.
- **Both attacks mostly use the same features (exploratory).** Resetting the other attack's 2 features works almost as well as
  the attack's own. The attacks also share many features on 5 CNNs ([`results/generality/`](results/generality/README.md)).
- **H4 contradicted on dev** (on the SAE superposition score). This is driven entirely by the L1-penalty victims;
  among standard victims the trend goes the predicted way but is tangled with width. For the holdout, the
  pre-committed reliability rule picked the participation ratio per width instead (the score's within-type retest
  was 0.46, below 0.5; `results/measure_reliability/`).
- **H5 supported, already seen.** Adversarial training lowers the superposition score (0.080 to 0.062) and also
  makes victims robust to the diffusion attack, which they never trained on. A fresh-seed rerun is part of the
  confirmatory step.
- **Human study (120 dev images, 3 annotators).** People gave the original digit in 83% of answers for clean images, 62%
  for FGSM and 52% for diffusion, although the SVM accepted every attacked image. For 11 of 50 diffusion images most
  people saw the target digit ([`results/study/`](results/study/README.md)).
- **Toy model.** Sparser features mean more superposition and 24 times more interference vulnerability (ρ = 0.98).

Summary figures: [`results/figures/dev/`](results/figures/dev/). Report draft:
[`docs/REPORT_DRAFT.md`](docs/REPORT_DRAFT.md). Presentation plan and likely questions:
[`docs/PRESENTATION.md`](docs/PRESENTATION.md).

## Repository layout

```
notebook/      completed course notebook (main submission)
src/           models, diffusion sampler, attacks, SAE, metrics, toy model, victims
experiments/   one script per figure or table
results/       CSVs and figures (regenerated from code)
tests/         pytest
docs/          project guide, plan, code walkthrough, course context, AI-use disclosure
status/        live project status page (edit status.yaml, then `make status`)
prereg.md      hypotheses, written before the confirmatory runs
```

## Setup

```bash
uv sync
uv run pytest -q
make all             # toy model, SAEs, 30 victims, placeholder features
make real-features   # both attacks on the dev batch: feature changes (H1-H3 inputs)
make dev-analysis    # H1-H3 and H4 on dev (exploratory)
make adv-train       # H5: adversarial training (FGSM, PGD) and its analysis
make cnn cnn-features robustness figures site
make reproduce-dev   # from a fresh clone: every dev result (no holdout), then the tests (~15 min on the Mac; H2 can differ elsewhere, see results/platform_check/)
make generality      # exploratory: 20 SAE seeds, 10 more victims, PGD and stricter controls (~3 min)
make effective-features  # exploratory: a third superposition measure, checked in the toy model
make human-features  # exploratory: do attacks that also fool people look different inside?
make summary         # one page with every dev decision -> results/summary/dev.md
make preflight       # read-only: is everything make confirmatory needs in place? (also run by it)
make confirmatory    # the holdout readout; refuses until prereg.md is final and committed
```

Everything runs on a laptop CPU in minutes. The data is scikit-learn's built-in 8×8 digits.

**Human study:** send [`study/label.html`](study/label.html) (one offline page, 120 dev images) to annotators; put
the CSV files they send back in `study/labels/`, then `make study-analysis`. See [`study/README.md`](study/README.md).

## Status

Work in progress. **Live status:** open [`status/index.html`](status/index.html) in a browser (after cloning), or see the Summary tab of the latest [checks run](../../actions/workflows/checks.yml), which also attaches the page. It shows the timeline, who is waiting on whom, and what the repo itself confirms is done. To update it, edit [`status/status.yaml`](status/status.yaml) and run `make status`. Run `make hooks` once per clone to rebuild it automatically on every commit. The reasoning behind the schedule is in [`docs/PLAN.md`](docs/PLAN.md).

## AI assistance

Parts of the extension code were written with an AI coding assistant, as the course permits with disclosure. [`docs/AI_USE.md`](docs/AI_USE.md) lists what was AI-assisted. This includes the notebook's three implementation exercises (`targeted_fgsm`, `attack_predictor`, `defense_predictor`), written by the assistant at the authors' request on 24 Dec 2026, because the course assesses the project as a whole. The authors have read and are responsible for all of it.
