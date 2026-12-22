# Targets are filled in as experiments are added. See docs/OVERNIGHT_TASKS.md (T6.1).
.PHONY: sync test

sync:
	uv sync

test:
	uv run pytest -q
