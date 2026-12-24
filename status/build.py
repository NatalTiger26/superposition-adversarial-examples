"""Build the project status page, status/index.html, from status/status.yaml.

The YAML file is the only thing people edit. This script adds what can be checked
in the repo itself (are the graded functions written? is prereg.md final? do the
real attack results exist?), works out who is waiting on whom from each task's
`needs`, and writes one self-contained HTML page (no server, opens from disk).

The page is deterministic: the same YAML and repo give the same file. The parts
that depend on today's date (the "today" column, late tasks, countdowns) are done
by a few lines of JavaScript in the browser, so the file does not change daily.

Run:   uv run python status/build.py            (or: make status)
CI:    uv run python status/build.py --check    exits 1 if index.html is out of date
       or a task is marked done but its repo check fails. In GitHub Actions it also
       writes a short Markdown summary to the run page.
"""

import argparse
import ast
import csv
import datetime as dt
import html
import json
import os
import sys
from pathlib import Path

import yaml

STATUS_DIR = Path(__file__).resolve().parent
REPO_ROOT = STATUS_DIR.parent
YAML_PATH = STATUS_DIR / "status.yaml"
PAGE_PATH = STATUS_DIR / "index.html"
GRADED = ["targeted_fgsm", "attack_predictor", "defense_predictor"]
STATES = ["todo", "doing", "done", "blocked"]
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------- repo checks

def function_is_stub(source, name):
    """True if function `name` in Python `source` only raises NotImplementedError.

    A docstring before the raise is allowed. Raises ValueError if the function is missing.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = [statement for statement in node.body
                    if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))]
            return (len(body) == 1 and isinstance(body[0], ast.Raise)
                    and "NotImplementedError" in ast.unparse(body[0]))
    raise ValueError(f"function {name} not found")


def check_src_functions(repo):
    """(passed, detail): are the three graded functions in src/attacks.py no longer stubs?"""
    source = (repo / "src" / "attacks.py").read_text()
    written = [name for name in GRADED if not function_is_stub(source, name)]
    return len(written) == len(GRADED), f"{len(written)} of {len(GRADED)} written in src/attacks.py"


def check_notebook_functions(repo):
    """(passed, detail): does each graded function's notebook cell no longer raise NotImplementedError?"""
    notebook = json.loads((repo / "notebook" / "project_notebook.ipynb").read_text())
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    written = 0
    for name in GRADED:
        own_cell = [cell for cell in cells if f"def {name}(" in cell]
        if own_cell and "NotImplementedError" not in own_cell[0]:
            written += 1
    return written == len(GRADED), f"{written} of {len(GRADED)} written in the notebook"


def check_real_features(repo):
    """(passed, detail): do the real FGSM and diffusion attack-feature results exist?"""
    folders = ["diffusion", "fgsm"]
    found = [name for name in folders if (repo / "results" / "attack_features" / name / "summary.csv").exists()]
    return len(found) == len(folders), f"results for {', '.join(found) or 'neither attack'}"


def check_sae_fidelity(repo, bar=0.85):
    """(passed, detail): on both real attacks' dev runs, does the h2 SAE explain at least `bar` of the variance?"""
    values = {}
    for name in ["fgsm", "diffusion"]:
        path = repo / "results" / "attack_features" / name / "settings.json"
        if path.exists():
            values[name] = json.loads(path.read_text()).get("h2_fidelity_attacked")
    if len(values) < 2 or None in values.values():
        return False, "needs both real attack runs"
    detail = ", ".join(f"{name} {value:.3f}" for name, value in values.items())
    return min(values.values()) >= bar, f"h2 on attacked images: {detail} (bar {bar})"


def check_prereg_final(repo):
    """(passed, detail): has prereg.md dropped the DRAFT label from its first lines?"""
    first_lines = (repo / "prereg.md").read_text().splitlines()[:5]
    is_draft = any("DRAFT" in line for line in first_lines)
    return not is_draft, "still marked DRAFT" if is_draft else "final"


def check_study_items(repo):
    """(passed, detail): does study/items.csv list any images?"""
    with open(repo / "study" / "items.csv", newline="") as file:
        n_items = len(list(csv.DictReader(file)))
    return n_items > 0, f"{n_items} items"


def check_ai_use_reviewed(repo):
    """(passed, detail): does every row of the AI-use table in docs/AI_USE.md name a reviewer?"""
    rows = [line for line in (repo / "docs" / "AI_USE.md").read_text().splitlines()
            if line.startswith("|") and not line.startswith("|---") and "Reviewed by" not in line]
    missing = sum(1 for row in rows if row.strip().strip("|").split("|")[-1].strip() == "")
    return missing == 0, f"{missing} of {len(rows)} rows without a reviewer"


# name -> (what it checks, function). A task or milestone refers to a check by name.
CHECKS = {
    "notebook_functions": ("Graded functions written in the notebook", check_notebook_functions),
    "src_functions": ("Graded functions pasted into src/attacks.py", check_src_functions),
    "real_features": ("Real attack-feature results exist", check_real_features),
    "sae_fidelity": ("SAE still good on attacked images", check_sae_fidelity),
    "prereg_final": ("prereg.md is final", check_prereg_final),
    "study_items": ("Labelling item set exists", check_study_items),
    "ai_use_reviewed": ("Every AI-written file has a reviewer", check_ai_use_reviewed),
}


def run_checks(repo=REPO_ROOT):
    """Run every check. Returns {name: (passed bool, detail str)}."""
    return {name: function(repo) for name, (_, function) in CHECKS.items()}


# ---------------------------------------------------------------- task logic

def owners_of(task):
    """A task's owners as a list of keys, e.g. ["A"] or ["A", "S"]."""
    owner = task["owner"]
    return owner if isinstance(owner, list) else [owner]


def effective_states(tasks, checks):
    """The state each task is shown with.

    A passing repo check makes a task done. A todo task with an unfinished `needs`
    becomes "waiting".

    Returns:
        {task id: one of todo, doing, done, blocked, waiting}
    """
    states = {}
    for task in tasks:
        check = task.get("check")
        states[task["id"]] = "done" if check and checks[check][0] else task["state"]
    for task in tasks:
        unmet = [need for need in task.get("needs", []) if states[need] != "done"]
        if states[task["id"]] == "todo" and unmet:
            states[task["id"]] = "waiting"
    return states


def root_blockers(task_id, by_id, states):
    """The unfinished tasks at the start of `task_id`'s chain of needs: the ones someone can work on now.

    Example: holdout needs prereg_final, which needs saecheck, ... which needs graded.
    If only graded can be worked on now, the answer is [graded].

    Returns:
        list of task ids (no repeats).
    """
    roots = []
    for need in by_id[task_id].get("needs", []):
        if states[need] == "done":
            continue
        found = root_blockers(need, by_id, states) if states[need] == "waiting" else [need]
        roots += [root for root in found if root not in roots]
    return roots


def waiting_on(tasks, states):
    """Who is waiting on whom, traced back to the task the other person can do now.

    Waiting on a task you own (alone or shared) is left out: that is just your own order of work.

    Returns:
        {(waiter key, blocker key): [(blocking task, [tasks it holds up for the waiter]), ...]}, in task order.
    """
    by_id = {task["id"]: task for task in tasks}
    pairs = {}
    for task in tasks:
        if states[task["id"]] != "waiting":
            continue
        for root in root_blockers(task["id"], by_id, states):
            for waiter in owners_of(task):
                if waiter in owners_of(by_id[root]):
                    continue  # nobody waits on a task they own themselves
                for blocker in owners_of(by_id[root]):
                    held = pairs.setdefault((waiter, blocker), {}).setdefault(root, [])
                    held.append(task)
    return {pair: [(by_id[root], held) for root, held in roots.items()] for pair, roots in pairs.items()}


def ready_now(tasks, states):
    """Tasks that can start now (todo or doing, nothing to wait for), per owner key."""
    ready = {}
    for task in tasks:
        if states[task["id"]] in ("todo", "doing"):
            for owner in owners_of(task):
                ready.setdefault(owner, []).append(task)
    return ready


def problems(status, checks):
    """Mistakes in status.yaml that CI should catch. Returns a list of messages (empty = fine)."""
    tasks, people = status["tasks"], status["people"]
    ids = [task["id"] for task in tasks]
    found = []
    if len(ids) != len(set(ids)):
        found.append("two tasks share an id")
    for task in tasks:
        name = task["id"]
        if task["state"] not in STATES:
            found.append(f"{name}: state must be one of {STATES}")
        for owner in owners_of(task):
            if owner not in people:
                found.append(f"{name}: unknown owner {owner}")
        for need in task.get("needs", []):
            if need not in ids:
                found.append(f"{name}: needs unknown task {need}")
        check = task.get("check")
        if check and check not in CHECKS:
            found.append(f"{name}: unknown check {check}")
        elif check and task["state"] == "done" and not checks[check][0]:
            found.append(f"{name}: marked done, but the check failed ({checks[check][1]})")
    return found


# ---------------------------------------------------------------- page

def esc(text):
    """HTML-escape any value."""
    return html.escape(str(text))


def day_list(status):
    """Every day from first_day to last_day, as datetime.date objects."""
    day, days = status["first_day"], []
    while day <= status["last_day"]:
        days.append(day)
        day += dt.timedelta(days=1)
    return days


def owner_label(keys, people):
    """Display name for one or more owner keys, e.g. "Ajay + Sarthak"."""
    return " + ".join(people[key] for key in keys)


ICONS = {"done": "✓", "doing": "●", "todo": "○", "waiting": "⏳", "blocked": "■"}
STATE_WORDS = {"done": "done", "doing": "in progress", "todo": "to do", "waiting": "waiting", "blocked": "blocked"}


def chip(task, state, by_id, people):
    """One task on the timeline: icon, short title; the tooltip holds the details."""
    tip = [f"{task['title']} ({STATE_WORDS[state]})", f"Owner: {owner_label(owners_of(task), people)}"]
    if task.get("needs"):
        tip.append("Needs: " + "; ".join(by_id[need]["title"] for need in task["needs"]))
    if task.get("note"):
        tip.append(task["note"])
    if task.get("link"):
        tip.append(f"See {task['link']}")
    return (f'<div class="chip st-{state}" data-day="{task["day"]}" data-state="{state}" title="{esc(chr(10).join(tip))}">'
            f'<span class="ico" aria-label="{STATE_WORDS[state]}">{ICONS[state]}</span>{esc(task["title"])}</div>')


def timeline(status, states):
    """The timeline grid: one column per day, a milestone row, then one row per owner (or pair)."""
    people, tasks = status["people"], status["tasks"]
    by_id = {task["id"]: task for task in tasks}
    days = day_list(status)
    # Equal day columns that wrap their text; below this width the timeline scrolls sideways.
    columns = f"grid-template-columns: 116px repeat({len(days)}, minmax(0, 1fr)); min-width: {116 + 150 * len(days)}px;"

    cells = ['<div class="corner"></div>']
    cells += [f'<div class="dayhead" data-day="{day}">{day:%a} <b>{day.day}</b></div>' for day in days]

    cells.append('<div class="rowhead">Milestones</div>')
    for day in days:
        marks = [m for m in status["milestones"] if m["when"].startswith(str(day))]
        inner = "".join(f'<div class="mile" title="{esc(m["label"])}, {esc(m["when"][11:])} IST">'
                        f'◆ {esc(m["label"])} <span>{esc(m["when"][11:])}</span></div>' for m in marks)
        cells.append(f'<div class="cell" data-day="{day}">{inner}</div>')

    row_keys = []
    for task in tasks:
        key = tuple(owners_of(task))
        if key not in row_keys:
            row_keys.append(key)
    row_keys.sort(key=lambda key: (len(key), list(people).index(key[0])))
    for key in row_keys:
        cells.append(f'<div class="rowhead">{esc(owner_label(key, people))}</div>')
        for day in days:
            chips = "".join(chip(t, states[t["id"]], by_id, people) for t in tasks
                            if tuple(owners_of(t)) == key and t["day"] == day)
            cells.append(f'<div class="cell" data-day="{day}">{chips}</div>')
    return f'<div class="timeline-scroll"><div class="timeline" style="{columns}">{"".join(cells)}</div></div>'


def waiting_section(status, states):
    """Cards for who is waiting on whom, then what each person can start now."""
    people, tasks = status["people"], status["tasks"]
    cards = []
    for (waiter, blocker), items in waiting_on(tasks, states).items():
        lines = "".join(f'<li><b>{esc(root["title"])}</b><span>holds up {len(held)}: '
                        f'{esc("; ".join(task["title"] for task in held))}</span></li>' for root, held in items)
        cards.append(f'<div class="card wait"><h3>{esc(people[waiter])} <span class="arrow">is waiting on</span> '
                     f'{esc(people[blocker])}</h3><ul>{lines}</ul></div>')
    ready = ready_now(tasks, states)
    for key in people:
        if key in ready:
            lines = "".join(f'<li><b>{esc(task["title"])}</b></li>' for task in ready[key])
            cards.append(f'<div class="card ready"><h3>{esc(people[key])} <span class="arrow">can start now</span></h3>'
                         f'<ul>{lines}</ul></div>')
    return f'<div class="cards">{"".join(cards) or "<p>Nobody is waiting.</p>"}</div>'


def checks_section(checks):
    """One line per repo check: pass or not yet, with its detail."""
    rows = []
    for name, (passed, detail) in checks.items():
        mark = '<span class="ok">✓</span>' if passed else '<span class="no">○</span>'
        rows.append(f'<li>{mark}<b>{esc(CHECKS[name][0])}</b><span>{esc(detail)}</span></li>')
    return f'<ul class="checks">{"".join(rows)}</ul>'


def decisions_section(status):
    """Open and settled decisions, the key ones first."""
    items = sorted(status.get("decisions", []), key=lambda d: (d["state"] != "open", not d.get("key")))
    rows = []
    for decision in items:
        css = "settled" if decision["state"] != "open" else ("key" if decision.get("key") else "")
        rows.append(f'<li class="{css}"><b>{esc(decision["title"])}</b>'
                    f'<span>{esc(status["people"][decision["owner"]])} · due {decision["due"]:%a %d %b}'
                    f'{" · settled" if css == "settled" else ""}</span></li>')
    return f'<ul class="decisions">{"".join(rows)}</ul>'


def stats(status, states):
    """Header tiles: next milestone (filled in by JavaScript), tasks done, per-person progress."""
    tasks, people = status["tasks"], status["people"]
    done = sum(1 for task in tasks if states[task["id"]] == "done")
    per_person = []
    for key in people:
        own = [task for task in tasks if key in owners_of(task)]
        own_done = sum(1 for task in own if states[task["id"]] == "done")
        per_person.append(f'<div class="person"><span>{esc(people[key])}</span>'
                          f'<div class="bar"><i style="width:{100 * own_done / max(len(own), 1):.0f}%"></i></div>'
                          f'<b>{own_done}/{len(own)}</b></div>')
    held_up = {(waiter, task["id"]) for (waiter, _), items in waiting_on(tasks, states).items()
               for _, held in items for task in held}
    n_waiting = len({task_id for _, task_id in held_up})
    milestones = json.dumps([{"label": m["label"], "when": m["when"]} for m in status["milestones"]])
    return f"""<div class="stats">
  <div class="tile"><div class="label">Next milestone</div><div class="big" id="next-label">…</div>
    <div class="sub" id="next-when"></div></div>
  <div class="tile"><div class="label">Tasks done</div><div class="big">{done}<small> / {len(tasks)}</small></div>
    <div class="bar"><i style="width:{100 * done / len(tasks):.0f}%"></i></div></div>
  <div class="tile"><div class="label">Waiting on someone else</div><div class="big">{n_waiting}</div>
    <div class="sub">tasks held up by another person</div></div>
  <div class="tile people"><div class="label">By person</div>{"".join(per_person)}</div>
</div>
<script>const MILESTONES = {milestones};</script>"""


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project status</title>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --text:#141413; --text2:#5e5d59; --line:#e3e2dd; --soft:#f0efeb;
          --done:#2f8a4c; --doing:#2c6fd1; --todo:#8a8985; --wait:#b7791f; --blocked:#c2413b; --today:#fff6dc; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) { --bg:#171716; --card:#20201f; --text:#efeee9; --text2:#a6a59f; --line:#383733;
          --soft:#2a2a28; --done:#5cbf7a; --doing:#6aa0ee; --todo:#8f8e88; --wait:#e0a548; --blocked:#ec6f68; --today:#3a3320; }
  }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px 16px 40px; background:var(--bg); color:var(--text);
         font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:1240px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 16px; margin-bottom:16px; }
  h1 { font-size:22px; margin:0; }
  h2 { font-size:15px; margin:28px 0 10px; }
  header p, .muted { color:var(--text2); margin:0; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr)); gap:12px; }
  .tile, .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
  .label { color:var(--text2); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
  .big { font-size:22px; font-weight:650; margin-top:2px; }
  .big small { font-size:14px; color:var(--text2); font-weight:500; }
  .sub { color:var(--text2); font-size:13px; }
  .bar { height:6px; background:var(--soft); border-radius:3px; overflow:hidden; margin-top:8px; flex:1; }
  .bar i { display:block; height:100%; background:var(--done); border-radius:3px; }
  .person { display:flex; align-items:center; gap:8px; margin-top:6px; }
  .person span { width:84px; } .person .bar { margin:0; } .person b { width:36px; text-align:right; font-weight:600; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr)); gap:12px; }
  .card h3 { font-size:14px; margin:0 0 6px; } .card .arrow { color:var(--text2); font-weight:400; }
  .card.wait { border-left:4px solid var(--wait); } .card.ready { border-left:4px solid var(--doing); }
  .card ul, .checks, .decisions { list-style:none; margin:0; padding:0; }
  .card li { padding:4px 0; border-top:1px solid var(--line); display:flex; flex-direction:column; }
  .card li:first-child { border-top:0; } .card li span { color:var(--text2); font-size:13px; }
  .timeline-scroll { overflow-x:auto; border:1px solid var(--line); border-radius:10px; background:var(--card); }
  .timeline { display:grid; }
  .timeline > div { border-right:1px solid var(--line); border-bottom:1px solid var(--line); padding:6px; }
  .corner, .dayhead { background:var(--soft); }
  .dayhead { font-size:13px; color:var(--text2); text-align:center; } .dayhead b { color:var(--text); }
  .rowhead { font-weight:600; background:var(--soft); position:sticky; left:0; z-index:1; }
  .today { background:var(--today) !important; }
  .dayhead.today::after { content:" · today"; color:var(--wait); font-weight:600; }
  .chip { font-size:12.5px; line-height:1.3; padding:5px 7px; margin-bottom:5px; border-radius:6px;
          background:var(--soft); border-left:3px solid var(--todo); cursor:default; }
  .chip .ico { margin-right:5px; font-size:11px; }
  .st-done { border-color:var(--done); color:var(--text2); } .st-done .ico { color:var(--done); }
  .st-doing { border-color:var(--doing); } .st-doing .ico { color:var(--doing); }
  .st-waiting { border-color:var(--wait); } .st-waiting .ico { color:var(--wait); }
  .st-blocked { border-color:var(--blocked); } .st-blocked .ico { color:var(--blocked); }
  .chip.late { outline:1.5px solid var(--blocked); }
  .chip.late::after { content:" · late"; color:var(--blocked); font-weight:600; }
  .mile { font-size:12.5px; font-weight:600; color:var(--blocked); margin-bottom:3px; }
  .mile span { color:var(--text2); font-weight:400; }
  .legend { display:flex; flex-wrap:wrap; gap:6px 14px; margin-top:8px; color:var(--text2); font-size:12.5px; }
  .legend .chip { display:inline-block; margin:0; }
  .two { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr)); gap:0 24px; }
  .checks li, .decisions li { display:flex; flex-wrap:wrap; gap:2px 8px; align-items:baseline; padding:6px 0;
                              border-bottom:1px solid var(--line); }
  .checks li > span:last-child, .decisions li > span:last-child { color:var(--text2); font-size:13px; margin-left:auto; }
  .ok { color:var(--done); font-weight:700; width:14px; } .no { color:var(--todo); width:14px; }
  .decisions li.key b::before { content:"★ "; color:var(--wait); }
  .decisions li.settled b { text-decoration:line-through; color:var(--text2); }
  footer { margin-top:28px; color:var(--text2); font-size:13px; }
  a { color:var(--doing); } code { font-size:12.5px; background:var(--soft); padding:1px 4px; border-radius:4px; }
</style>
</head>
<body>
<main>
<header>
  <h1>Project status</h1>
  <p>AI5109 · Do natural adversarial examples exploit superposition? · updated __UPDATED__</p>
</header>
__STATS__
__PROBLEMS__
<h2>Who is waiting on whom</h2>
__WAITING__
<h2>Timeline</h2>
__TIMELINE__
<div class="legend">
  <span class="chip st-done"><span class="ico">✓</span>done</span>
  <span class="chip st-doing"><span class="ico">●</span>in progress</span>
  <span class="chip"><span class="ico">○</span>to do</span>
  <span class="chip st-waiting"><span class="ico">⏳</span>waiting on an earlier task</span>
  <span class="chip st-blocked"><span class="ico">■</span>blocked</span>
  <span>Hover a task for details. A red outline means its day has passed.</span>
</div>
<div class="two">
  <section><h2>Checked in the repo</h2>__CHECKS__
    <p class="muted" style="margin-top:6px">Worked out from the code and files themselves, not typed in.</p></section>
  <section><h2>Open decisions (prereg.md)</h2>__DECISIONS__</section>
</div>
<footer>
  To update: edit <code>status/status.yaml</code>, run <code>make status</code> (automatic on commit after <code>make hooks</code>), commit both files.
  CI fails if this page is out of date. ·
  <a href="../docs/PLAN.md">Plan</a> · <a href="../docs/REVIEW_CHECKLIST.md">Review checklist</a> ·
  <a href="../docs/MORNING_REPORT.md">Morning report</a> · <a href="../prereg.md">Prereg</a> ·
  <a href="../docs/project-guide.html">Project guide</a>
</footer>
</main>
<script>
// Everything that depends on today's date happens here, so the HTML file itself stays the same each day.
const now = new Date();
const today = now.toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });  // YYYY-MM-DD in IST
document.querySelectorAll('[data-day="' + today + '"]').forEach(el => {
  if (!el.classList.contains("chip")) el.classList.add("today");
});
document.querySelectorAll(".chip[data-day]").forEach(el => {
  if (el.dataset.day < today && el.dataset.state !== "done") el.classList.add("late");
});
const upcoming = MILESTONES.map(m => ({ ...m, time: new Date(m.when + ":00+05:30") }))
  .filter(m => m.time > now).sort((a, b) => a.time - b.time);
if (upcoming.length) {
  const next = upcoming[0], hours = Math.round((next.time - now) / 36e5);
  const left = hours < 48 ? hours + " h" : Math.round(hours / 24) + " days";
  document.getElementById("next-label").textContent = next.label;
  document.getElementById("next-when").textContent =
    next.time.toLocaleString("en-GB", { weekday: "short", day: "numeric", month: "short", hour: "2-digit",
                                        minute: "2-digit", timeZone: "Asia/Kolkata" }) + " IST · in " + left;
} else {
  document.getElementById("next-label").textContent = "All milestones passed";
}
</script>
</body>
</html>
"""


def render_page(status, checks):
    """The whole status page as an HTML string (deterministic for a given status and repo)."""
    states = effective_states(status["tasks"], checks)
    found = problems(status, checks)
    problem_html = ""
    if found:
        problem_html = ('<div class="card" style="border-left:4px solid var(--blocked);margin-top:12px">'
                        '<b>status.yaml has problems:</b><ul>'
                        + "".join(f"<li>{esc(message)}</li>" for message in found) + "</ul></div>")
    parts = {
        "__UPDATED__": esc(status["updated"]),
        "__STATS__": stats(status, states),
        "__PROBLEMS__": problem_html,
        "__WAITING__": waiting_section(status, states),
        "__TIMELINE__": timeline(status, states),
        "__CHECKS__": checks_section(checks),
        "__DECISIONS__": decisions_section(status),
    }
    page = PAGE
    for marker, text in parts.items():
        page = page.replace(marker, text)
    return page


def render_summary(status, checks, now):
    """A short Markdown version for the GitHub Actions run page.

    Args:
        status: parsed status.yaml. checks: from run_checks. now: timezone-aware datetime (for the next milestone).
    """
    tasks, people = status["tasks"], status["people"]
    states = effective_states(tasks, checks)
    done = sum(1 for task in tasks if states[task["id"]] == "done")
    upcoming = [m for m in status["milestones"] if dt.datetime.fromisoformat(m["when"]).replace(tzinfo=IST) > now]
    lines = [f"## Project status (updated {status['updated']})", ""]
    if upcoming:
        lines.append(f"**Next milestone:** {upcoming[0]['label']}, {upcoming[0]['when'].replace('T', ' ')} IST  ")
    lines += [f"**Tasks done:** {done} of {len(tasks)}", "", "### Who is waiting on whom"]
    pairs = waiting_on(tasks, states)
    for (waiter, blocker), items in pairs.items():
        listed = "; ".join(f"{root['title']} (holds up {len(held)})" for root, held in items)
        lines.append(f"- **{people[waiter]} is waiting on {people[blocker]}:** {listed}")
    if not pairs:
        lines.append("- Nobody is waiting.")
    lines += ["", "### Can start now"]
    for key, items in ready_now(tasks, states).items():
        lines.append(f"- **{people[key]}:** " + "; ".join(task["title"] for task in items))
    lines += ["", "### Checked in the repo", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {CHECKS[name][0]} | {'✅' if passed else '⬜'} {detail} |" for name, (passed, detail) in checks.items()]
    found = problems(status, checks)
    if found:
        lines += ["", "### Problems in status.yaml"] + [f"- {message}" for message in found]
    return "\n".join(lines) + "\n"


def load_status(path=YAML_PATH):
    """Parse status.yaml (YAML turns the YYYY-MM-DD fields into datetime.date objects)."""
    return yaml.safe_load(Path(path).read_text())


def main():
    """Write status/index.html, or with --check verify that the committed page is current."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if the page is stale or wrong")
    args = parser.parse_args()

    status = load_status()
    checks = run_checks()
    page = render_page(status, checks)
    found = problems(status, checks)

    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as file:
            file.write(render_summary(status, checks, dt.datetime.now(IST)))

    for message in found:
        print(f"status.yaml: {message}")
    if args.check:
        stale = not PAGE_PATH.exists() or PAGE_PATH.read_text() != page
        if stale:
            print("status/index.html is out of date: run `make status` and commit it.")
        sys.exit(1 if stale or found else 0)
    PAGE_PATH.write_text(page)
    print(f"Wrote {PAGE_PATH.relative_to(REPO_ROOT)}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
