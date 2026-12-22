"""Shared test fixtures.

`notebook_ns` executes the assigned notebook's own given cells in a separate
namespace and returns that namespace. The notebook file has no saved outputs,
so running its cells is our reference for what `src/` must reproduce.
"""

from pathlib import Path

import matplotlib
import pytest

# Plotting is turned off: the Agg backend draws nothing on screen.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.models import find_code_cell, load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_NOTEBOOK = REPO_ROOT / "reference" / "Project_Diffusion_Adversarial_Examples_PU_Fall_2026.ipynb"
WORKING_NOTEBOOK = REPO_ROOT / "notebook" / "project_notebook.ipynb"

# One marker per given cell we execute, in notebook order:
# cell 2 (data, split), 4 (schedule, models), 6 (weights, SVM),
# 8 (accuracies, eligible, dev/holdout, get_batch), 10 (ddim and a reconstruction).
GIVEN_CELL_MARKERS = [
    "from sklearn.datasets import load_digits",
    "abar_curve = np.cos(",
    "WEIGHTS = '",
    "def get_batch(indices):",
    "def ddim(predict_eps, initial, start, nsteps=20):",
]


def reference_notebook_path():
    """The original course notebook if present (it is gitignored), else the working copy."""
    if REFERENCE_NOTEBOOK.exists():
        return REFERENCE_NOTEBOOK
    return WORKING_NOTEBOOK


@pytest.fixture(scope="session")
def notebook_ns():
    """Execute the notebook's given cells 2, 4, 6, 8 and 10 and return their namespace (dict)."""
    path = reference_notebook_path()
    namespace = {}
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None  # stub out figure display
    try:
        for marker in GIVEN_CELL_MARKERS:
            source = find_code_cell(path, marker)
            exec(compile(source, f"{path.name}:{marker}", "exec"), namespace)
            # Cell 2 imports IPython's display. Replace it with a no-op.
            namespace["display"] = lambda *args, **kwargs: None
    finally:
        plt.show = original_show
        plt.close("all")
    return namespace


@pytest.fixture(scope="session")
def models():
    """The project's own reproduction of the notebook setup, from `src/models.py`."""
    return load_all()
