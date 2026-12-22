#!/usr/bin/env bash
# Unattended overnight run in non-interactive mode (alternative to the interactive launch
# described in docs/OVERNIGHT_RUN.md). Keeps the Mac awake while it runs and logs every
# message so the run can be inspected in the morning.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
GOAL="$(cat docs/overnight_goal.txt)"
LOG="logs/overnight-$(date +%Y%m%d-%H%M).jsonl"
echo "Logging to $LOG"
caffeinate -ims claude -p "/goal $GOAL" \
  --model opus --effort xhigh \
  --permission-mode auto \
  --output-format stream-json --verbose \
  > "$LOG" 2>&1
