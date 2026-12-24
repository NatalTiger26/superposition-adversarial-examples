"""Guard for confirmatory runs: the holdout may only be used after prereg.md is final and committed.

The commit timestamp of the final prereg.md is the evidence that the predictions
came before the results (CLAUDE.md rule 5). Every script that can touch the
holdout calls `require_final_prereg()` first, so a holdout run cannot happen by
accident while the file is still a draft or has uncommitted edits.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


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
