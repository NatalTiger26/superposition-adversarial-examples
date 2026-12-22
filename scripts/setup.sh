#!/usr/bin/env bash
# One-time setup on Ajay's Mac. Run from anywhere:  bash scripts/setup.sh
# 1. Connects this folder to the GitHub repo (keeps every file on disk).
# 2. Sets the commit identity to Ajay for this repo only.
# 3. Creates .claude/settings.json (turns off Claude commit trailers) and the Makefile,
#    which the remote file tools were not allowed to write.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .git ]; then
  git init -b main
  git remote add origin https://github.com/NatalTiger26/superposition-adversarial-examples.git
fi
git fetch origin
# Mixed reset: points main at GitHub's history without touching files on disk.
git reset -q origin/main
git branch --set-upstream-to=origin/main main

git config user.name "Ajay Sharma"
git config user.email "60848188+NatalTiger26@users.noreply.github.com"

mkdir -p .claude
if [ ! -f .claude/settings.json ]; then
cat > .claude/settings.json <<'JSON'
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "attribution": {
    "commit": "",
    "pr": ""
  },
  "permissions": {
    "allow": [
      "Bash(uv sync)",
      "Bash(uv sync *)",
      "Bash(uv add *)",
      "Bash(uv run *)",
      "Bash(make *)",
      "Bash(git add *)",
      "Bash(git commit *)",
      "Bash(git switch *)",
      "Bash(git checkout -b *)",
      "Bash(git push -u origin overnight/*)",
      "Bash(git push origin overnight/*)"
    ],
    "deny": [
      "Edit(./reference/**)",
      "Write(./reference/**)",
      "Bash(git push --force*)",
      "Bash(git push -f*)"
    ]
  }
}
JSON
fi

if [ ! -f Makefile ]; then
cat > Makefile <<'MAKEFILE'
# Targets are filled in as experiments are added. See docs/OVERNIGHT_TASKS.md (T6.1).
.PHONY: sync test

sync:
	uv sync

test:
	uv run pytest -q
MAKEFILE
fi

echo
echo "Setup done. Commit identity: $(git config user.name) <$(git config user.email)>"
echo "Files that differ from GitHub (expected: new docs and settings):"
git status --short
