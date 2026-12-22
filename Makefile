# Targets are filled in as experiments are added. See docs/OVERNIGHT_TASKS.md (T6.1).
.PHONY: sync test toy

sync:
	uv sync

test:
	uv run pytest -q

# Layer 1: toy model of superposition -> results/toy/
toy:
	uv run python experiments/toy_superposition.py
