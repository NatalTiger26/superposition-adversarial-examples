# superposition-adversarial-examples

Testing whether adversarial examples exploit superposition, using sparse autoencoders to compare off-manifold (FGSM) and on-manifold (diffusion-guided) attacks.

Course project for **AI5109 Hands-on Deep Learning: CNN and CV Applications** (Plaksha University, 2026–27). By Ajay Sharma and Sarthak Monga. Due Tue 29 Dec 2026.

**Main submission:** [`notebook/project_notebook.ipynb`](notebook/project_notebook.ipynb)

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

## Results

The final test ran once on 27 Dec, on 240 holdout images, after the final `prereg.md` was on GitHub
([`results/summary/holdout.md`](results/summary/holdout.md)). H4 was declared exploratory before that run. Dev numbers (200 images) are in
[`docs/DEV_RESULTS.md`](docs/DEV_RESULTS.md).

| | Holdout result [95% CI] | Decision |
|---|---|---|
| H1 | FGSM switches 1.19 more features [0.84, 1.53] | supported |
| H2 | selectivity +0.020 [−0.045, 0.085], interference +0.000 [−0.009, 0.010] | inconclusive |
| H3 | top-2 minus random reset: FGSM +0.47 [0.39, 0.54], diffusion +0.53 [0.46, 0.61] | supported |
| H4 (exploratory) | slope −1.24 [−1.97, −0.66] on the participation ratio, +4.44 [1.39, 6.04] on the SAE score | the two measures disagree, so no conclusion |
| H5 (fresh seeds) | superposition score −0.019 [−0.021, −0.017] after FGSM training | supported, for the score |

How to read these (the checks below are on dev images and exploratory, [`results/generality/`](results/generality/README.md)):

- **On the 8×8 digits, H1 is about size, not kind.** FGSM moves the hidden layer 27% further at the same pixel change (RMSE 0.24). At equal hidden change the
  difference mostly disappears. H1 and H3 were supported for all 20 SAE seeds and all 10 newly trained victims.
- **H1 does not carry over to MNIST (dev, exploratory).** On 5 new CNNs, FGSM switches about one feature *fewer*. H3 and the shared features do carry over, on 5 of 5
  victims ([`results/mnist/dev/`](results/mnist/dev/README.md)). Stronger diffusion guidance is part of the reason, but not all of it
  ([`results/guidance_strength/`](results/guidance_strength/README.md)). The final MNIST test was not run, because one quality gate in [`prereg_mnist.md`](prereg_mnist.md) failed.
- **H2 depends on the SAE.** On a second computer the retrained SAE differs and the dev decision changes in 4 of 7 variants
  ([`results/platform_check/`](results/platform_check/README.md)), so we claim nothing from it.
- **H3 shows concentration, not special features.** On the holdout, resetting the 2 most-changed features undoes 71% (FGSM) and 91%
  (diffusion) of attacks, against 24% and 38% for 2 random active features. On dev, moving the whole activation back by the same progress
  towards clean works almost as well.
- **Both attacks mostly use the same features.** Resetting the other attack's 2 features works almost as well as the attack's own. The
  attacks also share many features on 5 CNNs.
- **H4 cannot be settled with our measures.** Neither one tracks known superposition in the toy model. The 5 L1-penalty victims score low on
  one and high on the other, which flips the sign.
- **H5 depends on the measure too.** The score also falls when both groups' SAEs pass the quality gates ([`results/h5_sae_quality/`](results/h5_sae_quality/README.md)), but the participation ratio per width rises. Training on FGSM also makes victims robust to the
  diffusion attack, which they never trained on (0.10 to 0.73).
- **Human study (120 dev images, 3 annotators).** People gave the original digit in 83% of answers for clean images, 62%
  for FGSM and 52% for diffusion, although the SVM accepted every attacked image. For 11 of 50 diffusion images most
  people saw the target digit ([`results/study/`](results/study/README.md)).
- **Toy model.** Sparser features mean more superposition and 24 times more interference vulnerability (ρ = 0.98).

Summary figures: [`results/figures/holdout/`](results/figures/holdout/) and [`results/figures/dev/`](results/figures/dev/). Report draft:
[`docs/REPORT_DRAFT.md`](docs/REPORT_DRAFT.md). Slides: [`docs/SLIDES.pdf`](docs/SLIDES.pdf). Presentation plan and likely questions:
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
prereg_mnist.md  predictions for the MNIST study (its final test was not run)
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
make reproduce-dev   # from a fresh clone: the main dev results (no holdout), then the tests (~20 min on the Mac; H2 can differ elsewhere, see results/platform_check/)
make generality      # exploratory: 20 SAE seeds, 10 more victims, PGD and stricter controls (~3 min)
make effective-features  # exploratory: a third superposition measure, checked in the toy model
make human-features  # exploratory: do attacks that also fool people look different inside?
make summary         # one page with every dev decision -> results/summary/dev.md
make h5-quality      # exploratory: H5 with SAEs of equal quality (~4 min; needs the victims of make adv-train and make confirmatory)
make mnist-train mnist   # exploratory: the MNIST study on dev images (needs the MNIST files, see below)
make guidance        # exploratory: does guidance strength explain why H1 reverses on MNIST? (~10 min, after make mnist-train)
make preflight       # read-only: is everything make confirmatory needs in place? (also run by it)
make confirmatory    # the holdout readout; refuses until prereg.md is final and committed
```

Everything except the MNIST training runs on a laptop CPU in minutes. The data is scikit-learn's built-in 8×8 digits.

**MNIST files.** They are not in the repo. Put the four unzipped files `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte` into
`data/mnist/`. `torchvision.datasets.MNIST("data", download=True)` fetches them into `data/MNIST/raw/`. Training takes about 20 minutes on a Mac GPU, and networks trained on another
computer will differ slightly. The denoiser's weights are included (`checkpoints/mnist/unet.pt`).

**Human study:** send [`study/label.html`](study/label.html) (one offline page, 120 dev images) to annotators; put
the CSV files they send back in `study/labels/`, then `make study-analysis`. See [`study/README.md`](study/README.md).

## Status

The project is complete. **Status page:** open [`status/index.html`](status/index.html) in a browser (after cloning), or see the Summary tab of the latest [checks run](../../actions/workflows/checks.yml), which also attaches the page. It shows the timeline, who is waiting on whom, and what the repo itself confirms is done. To update it, edit [`status/status.yaml`](status/status.yaml) and run `make status`. Run `make hooks` once per clone to rebuild it automatically on every commit. The reasoning behind the schedule is in [`docs/PLAN.md`](docs/PLAN.md).

## AI assistance

Parts of the extension code were written with an AI coding assistant, as the course permits with disclosure. [`docs/AI_USE.md`](docs/AI_USE.md) lists what was AI-assisted. This includes the notebook's three implementation exercises (`targeted_fgsm`, `attack_predictor`, `defense_predictor`), written by the assistant at the authors' request on 24 Dec 2026, because the course assesses the project as a whole. The authors have read and are responsible for all of it.
