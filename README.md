# superposition-adversarial-examples

Testing whether adversarial examples exploit superposition, using sparse autoencoders to compare off-manifold (FGSM) and on-manifold (diffusion-guided) attacks.

Course project for **AI5109 Hands-on Deep Learning: CNN and CV Applications** (Plaksha University, 2026–27). By Ajay Sharma and Sarthak Monga. Due Tue 29 Dec 2026.

## The question

Neural networks often represent more features than they have neurons. This is called superposition. A recent interpretability hypothesis (Gorton and Lewis, 2025) proposes that superposition is a major cause of adversarial vulnerability.

The assigned course notebook gives two very different attacks on the same digit classifier:

- **FGSM**, which adds noise-like changes that leave the space of real digits (off-manifold)
- **Diffusion guidance**, which redraws the digit while staying on that space (on-manifold)

We open up the classifier with sparse autoencoders and ask whether both attacks work through superposition or only FGSM does. We test this causally with feature ablations, check it in a toy model where superposition is known exactly, and retrain victims with controlled amounts of superposition.

## Hypotheses (draft)

| | Prediction |
|---|---|
| H1 | FGSM changes more SAE features than the diffusion attack at matched pixel change |
| H2 | Features changed by FGSM are less target-selective and overlap more with target-class features |
| H3 | Resetting the top changed features restores the victim more than resetting random features |
| H4 | Victims with less superposition resist FGSM better, but not the diffusion attack |
| H5 | Adversarial training lowers superposition |

Full definitions and decision rules: [`prereg.md`](prereg.md). Full design with diagrams: [`docs/project-guide.html`](docs/project-guide.html).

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
make all
```

Everything runs on a laptop CPU in minutes. The data is scikit-learn's built-in 8×8 digits.

## Status

Work in progress. **Live status:** open [`status/index.html`](status/index.html) in a browser (after cloning), or see the Summary tab of the latest [checks run](../../actions/workflows/checks.yml), which also attaches the page. It shows the timeline, who is waiting on whom, and what the repo itself confirms is done. To update it, edit [`status/status.yaml`](status/status.yaml) and run `make status`. Run `make hooks` once per clone to rebuild it automatically on every commit. The reasoning behind the schedule is in [`docs/PLAN.md`](docs/PLAN.md).

## AI assistance

Parts of the extension code were written with an AI coding assistant, as the course permits with disclosure. [`docs/AI_USE.md`](docs/AI_USE.md) lists what was AI-assisted. This includes the notebook's three implementation exercises (`targeted_fgsm`, `attack_predictor`, `defense_predictor`), written by the assistant at the authors' request on 24 Dec 2026, because the course assesses the project as a whole. The authors have read and are responsible for all of it.
