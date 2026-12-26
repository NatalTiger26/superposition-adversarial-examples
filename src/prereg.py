"""Guard for confirmatory runs: the holdout may only be used after prereg.md is final and committed.

The commit timestamp of the final prereg.md is the evidence that the predictions
came before the results (CLAUDE.md rule 5). Every script that can touch the
holdout calls `require_final_prereg()` first, so a holdout run cannot happen by
accident while the file is still a draft or has uncommitted edits.
"""

import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CHOICES_PATH = Path("configs") / "prereg_choices.yaml"


def load_choices(repo_root=REPO_ROOT):
    """The analysis choices from configs/prereg_choices.yaml (dict: h1_primary, h4_measure, h4_secondary_measure,
    h4_standard_only_secondary)."""
    return yaml.safe_load((Path(repo_root) / CHOICES_PATH).read_text())


def section(text, start, end):
    """The part of `text` from the heading `start` up to the heading `end` (str; empty if `start` is missing)."""
    if start not in text:
        return ""
    after = text[text.index(start):]
    return after[:after.index(end)] if end in after else after


def choice_problems(text, choices):
    """Ways the choices file disagrees with the prereg text (an empty list means they agree).

    Args:
        text: the contents of prereg.md (str). choices: dict from `load_choices`.

    Returns:
        list of str.
    """
    problems = []
    # H1: the primary metric is named on the "Metric (primary" line, before "Secondary".
    h1 = section(text, "### H1", "### H2")
    lines = [line for line in h1.splitlines() if "**Metric (primary" in line]
    primary_part = lines[0].split("**Secondary")[0] if lines else ""
    named = {"switched": "`switched`" in primary_part, "l0": '["l0"]' in primary_part}
    if not named.get(choices["h1_primary"]) or sum(named.values()) != 1:
        problems.append(f"H1 primary metric in prereg.md does not match h1_primary = {choices['h1_primary']}")
    # H4: the measure named before "(primary)" on the "Superposition (per victim)" line.
    h4 = section(text, "### H4", "### H5")
    lines = [line for line in h4.splitlines() if "**Superposition (per victim)" in line]
    primary_part, marker, secondary_part = lines[0].partition("(primary)") if lines else ("", "", "")
    if not marker:
        problems.append('H4 "Superposition (per victim)" line in prereg.md has no "(primary)" marker')
    for key, part, role in [("h4_measure", primary_part, "primary"),
                            ("h4_secondary_measure", secondary_part, "secondary")]:
        # The prereg names `participation_ratio` in prose ("divided by the width"), so match on that base name.
        base = "participation_ratio" if choices[key].startswith("participation_ratio") else choices[key]
        if base not in part:
            problems.append(f"H4 {role} measure in prereg.md does not match {key} = {choices[key]}")
    if ("standard victims only" in h4) != bool(choices["h4_standard_only_secondary"]):
        problems.append("H4 standard-only secondary analysis: prereg.md and h4_standard_only_secondary disagree")
    return problems


def prereg_problems(repo_root=REPO_ROOT):
    """Reasons the holdout may not be used yet (an empty list means it may).

    Args:
        repo_root: the repository folder (Path).

    Returns:
        list of str.
    """
    problems = []
    path = Path(repo_root) / "prereg.md"
    if any("DRAFT" in line for line in path.read_text().splitlines()[:5]):
        problems.append("prereg.md is still marked DRAFT")
    problems += choice_problems(path.read_text(), load_choices(repo_root))
    # git status --porcelain prints a line if the file has uncommitted changes (or was never committed).
    status = subprocess.run(["git", "status", "--porcelain", "--", "prereg.md"], cwd=repo_root,
                            capture_output=True, text=True)
    if status.returncode != 0:
        problems.append("could not run git to check that prereg.md is committed")
    elif status.stdout.strip():
        problems.append("prereg.md has uncommitted changes")
    return problems


def require_final_prereg(repo_root=REPO_ROOT):
    """Exit with a clear message unless prereg.md is final and committed."""
    problems = prereg_problems(repo_root)
    if problems:
        sys.exit("Refusing to use the holdout: " + "; ".join(problems) + ". Ajay finalises and commits "
                 "prereg.md first (CLAUDE.md rule 5).")
