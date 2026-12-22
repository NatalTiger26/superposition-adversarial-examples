# Targets are filled in as experiments are added. See docs/OVERNIGHT_TASKS.md (T6.1).
.PHONY: sync test toy sae

sync:
	uv sync

test:
	uv run pytest -q

# Layer 1: toy model of superposition -> results/toy/
toy:
	uv run python experiments/toy_superposition.py

# Layer 2: SAE sweep and quality on the victim, then feature pictures -> results/sae/, checkpoints/
sae:
	uv run python experiments/train_sae.py
	uv run python experiments/sae_features.py
