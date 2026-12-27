# Every target runs on a laptop CPU in minutes. Results go to results/, model files to checkpoints/ (gitignored).
.PHONY: sync test toy sae victims features all reproduce real-features adv-train cnn site study status hooks dev-analysis confirmatory study-analysis cnn-features figures robustness manifold preflight reproduce-dev study-items summary toy-measure human-features generality effective-features h5-quality mnist-train mnist mnist-test guidance

sync:
	uv sync

test:
	uv run pytest -q

# Layer 1: toy model of superposition -> results/toy/ (about 30 s)
toy:
	uv run python experiments/toy_superposition.py

# Layer 2: SAE sweep and quality on the victim, then feature pictures -> results/sae/, checkpoints/ (about 2.5 min)
sae:
	uv run python experiments/train_sae.py
	uv run python experiments/sae_features.py

# H4 victims: width sweep and L1 variant, 5 seeds, plus their superposition -> results/victims/ (a few minutes)
victims:
	uv run python experiments/train_victims.py
	uv run python experiments/victim_superposition.py

# Layer 2 feature analysis on the dev batch with the PLACEHOLDER (not an attack). Needs `make sae` first.
features:
	uv run python experiments/attack_features.py --attack placeholder

# Stretch S1: CNN victim (5 seeds) and a conv SAE on its last conv layer -> results/cnn/ (about 30 s)
cnn:
	uv run python experiments/cnn_victim.py

# Stretch S1 follow-up: H1-H3 on the CNN, dev batch only (exploratory replication)
cnn-features:
	uv run python experiments/cnn_attack_features.py

# Stretch S2: static SAE feature browser -> site/index.html (gitignored). Needs `make sae` first.
site:
	uv run python site/build.py

# Stretch S3: blind labelling app on http://127.0.0.1:7860 (installs the optional `study` group with gradio)
study:
	uv run --group study python study/app.py

# Project status page: rebuild status/index.html from status/status.yaml (commit both)
status:
	uv run python status/build.py

# Once per clone: rebuild the status page automatically on every commit (.githooks/pre-commit)
hooks:
	git config core.hooksPath .githooks

# Everything that runs without the three graded functions (the stretch targets are separate).
all: toy sae victims features

# From a fresh clone: install, run everything that can run now, then the tests.
reproduce: sync all test

# From a fresh clone: every DEV-batch result (no holdout), then the tests. About 20 minutes on a laptop CPU.
# Afterwards `git status` should show no changed result files.
reproduce-dev: sync all real-features adv-train dev-analysis cnn cnn-features robustness manifold figures generality effective-features study-items summary test

# Rebuild the human-study items; stops if the published images would change (keeps study/key.csv valid)
study-items:
	uv run python experiments/make_study_items.py

# These need Ajay's graded functions in src/attacks.py. Until then they stop with a clear message.
real-features:
	uv run python experiments/attack_features.py --attack diffusion
	uv run python experiments/attack_features.py --attack fgsm --match-diffusion

adv-train:
	uv run python experiments/adv_train.py --method fgsm
	uv run python experiments/adv_train.py --method pgd
	uv run python experiments/h5_analysis.py

# After `make real-features`: H1-H3 decisions and H4 on the dev batch (exploratory previews)
dev-analysis:
	uv run python experiments/hypotheses.py
	uv run python experiments/h4_robustness.py

# CONFIRMATORY, Sat 26 only: every script refuses unless prereg.md is final and committed (src/prereg.py)
# Read-only check that make confirmatory has every input and the prereg is final (touches no images)
preflight:
	uv run python experiments/preflight.py

confirmatory: preflight
	uv run python experiments/attack_features.py --attack diffusion --split holdout
	uv run python experiments/attack_features.py --attack fgsm --split holdout
	uv run python experiments/hypotheses.py --split holdout
	uv run python experiments/h4_robustness.py --split holdout
	uv run python experiments/h5_fresh.py
	uv run python experiments/results_summary.py --split holdout

# One page with every decision and quality gate -> results/summary/dev.md (holdout: last step of make confirmatory)
summary:
	uv run python experiments/results_summary.py --split dev

# Human study: agreement and accuracy per condition (needs study/labels/ and study/key.csv)
study-analysis:
	uv run python experiments/human_study.py

# Do attacks that keep the digit for people change different features? Joins existing dev tables; needs
# study/key.csv -> results/human_vs_features/
human-features:
	uv run python experiments/human_vs_features.py

# Summary figures for the report and slides -> results/figures/dev/ (add --split holdout after make confirmatory)
figures:
	uv run python experiments/report_figures.py

# Dev H1-H3 rerun with SAE seeds 0-2 and diffusion noise seeds 101-104 -> results/robustness/ (about 1 min)
robustness:
	uv run python experiments/robustness_checks.py

# Are diffusion images closer to real digits than FGSM's? Two proxies on dev -> results/manifold/
manifold:
	uv run python experiments/manifold_check.py

# H1 to H3 with 20 SAE seeds and 10 new victims, plus stricter controls (dev) -> results/generality/, fig5
generality:
	uv run python experiments/generality.py
	uv run python experiments/generality_figure.py
	uv run python experiments/cnn_generality.py

# An entropy-based superposition measure, checked in the toy model first -> results/effective_features/
effective-features:
	uv run python experiments/effective_features.py

# Does pr_per_width track known superposition? Toy-model check (no robustness numbers) -> results/toy_measure_check/
toy-measure:
	uv run python experiments/toy_measure_check.py

# H5 with SAEs of equal quality (exploratory; needs the victims of `make adv-train` and `make confirmatory`), about 4 min
h5-quality:
	uv run python experiments/h5_sae_quality.py

# MNIST study. Needs the four IDX files in data/mnist/ (see README). Training takes about 20 min on a Mac GPU.
mnist-train:
	uv run python experiments/train_mnist.py

# Dev part: quality gates and M1 to M5 on dev images, with the frozen settings
mnist:
	uv run python experiments/mnist_study.py --split dev
	uv run python experiments/mnist_figure.py --split dev

# Why does H1 reverse on MNIST? Same comparison at several guidance strengths, on dev images, about 10 min
guidance:
	uv run python experiments/guidance_strength.py

# The final test. Refuses to run twice or before prereg_mnist.md is committed.
mnist-test:
	uv run python experiments/mnist_study.py --split test
	uv run python experiments/mnist_figure.py --split test
