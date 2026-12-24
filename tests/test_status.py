"""Tests for the status page builder (status/build.py)."""

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

BUILD = Path(__file__).resolve().parent.parent / "status" / "build.py"
spec = importlib.util.spec_from_file_location("status_build", BUILD)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def task(task_id, owner, state="todo", needs=(), check=None):
    """A minimal task dict as status.yaml would give it."""
    entry = {"id": task_id, "title": task_id, "owner": owner, "day": dt.date(2026, 12, 24), "state": state,
             "needs": list(needs)}
    if check:
        entry["check"] = check
    return entry


def test_function_is_stub():
    stub = 'def f(x):\n    """Doc."""\n    raise NotImplementedError("later")\n'
    real = "def f(x):\n    return x + 1\n"
    assert build.function_is_stub(stub, "f")
    assert not build.function_is_stub(real, "f")
    with pytest.raises(ValueError):
        build.function_is_stub(real, "g")


def test_check_passing_marks_task_done_and_unblocks():
    tasks = [task("graded", "A", check="c"), task("audit", "S", needs=["graded"])]
    assert build.effective_states(tasks, {"c": (False, "")}) == {"graded": "todo", "audit": "waiting"}
    assert build.effective_states(tasks, {"c": (True, "")}) == {"graded": "done", "audit": "todo"}


def test_waiting_traces_back_to_the_task_someone_can_do_now():
    tasks = [task("graded", "A"), task("prereg", "A", needs=["graded"]),
             task("audit", "S", needs=["prereg"]), task("own", "S", needs=["graded"])]
    states = build.effective_states(tasks, {})
    pairs = build.waiting_on(tasks, states)
    # Ajay waiting on his own earlier task is not listed; Sarthak waits on "graded" for both his tasks.
    assert list(pairs) == [("S", "A")]
    (root, held), = pairs[("S", "A")]
    assert root["id"] == "graded" and [t["id"] for t in held] == ["audit", "own"]


def test_shared_task_does_not_wait_on_its_own_owner():
    tasks = [task("study", "S"), task("report", ["A", "S"], needs=["study"])]
    pairs = build.waiting_on(tasks, build.effective_states(tasks, {}))
    assert ("S", "S") not in pairs and ("A", "S") in pairs
    assert ("S", "A") not in pairs  # Sarthak is not waiting on Ajay for a task Sarthak owns


def test_problems_catches_false_done_and_unknown_ids():
    status = {"people": {"A": "Ajay"},
              "tasks": [task("x", "A", state="done", check="prereg_final"), task("y", "B", needs=["z"])]}
    found = build.problems(status, {"prereg_final": (False, "still marked DRAFT")})
    assert any("x: marked done" in message for message in found)
    assert any("unknown owner B" in message for message in found)
    assert any("unknown task z" in message for message in found)


def test_committed_page_is_current():
    """Fails when status.yaml or the repo changed but `make status` was not run."""
    status = build.load_status()
    checks = build.run_checks()
    assert build.problems(status, checks) == []
    assert build.PAGE_PATH.read_text() == build.render_page(status, checks), \
        "status/index.html is out of date: run `make status` and commit it"
