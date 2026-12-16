"""Turn runs into something readable: one transcript per run and a summary of patterns."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .engine import RunResult
from .scenario import Scenario


def transcript_md(scn: Scenario, r: RunResult) -> str:
    out = [f"# {scn.title}: run seed {r.seed}", "", f"**Outcome:** {r.label} after {r.rounds} rounds.", ""]
    for rnd in r.log:
        out += [f"## Round {rnd['round'] + 1}: {rnd['date']}", ""]
        if rnd.get("event"):
            out += [f"*Event:* {rnd['event']}", ""]
        out += [rnd["scene"], ""]
        for m in rnd["moves"]:
            who = scn.actors[m["actor"]].short
            if m.get("error"):
                out.append(f"- **{who}** could not move: {m['error']}")
                continue
            for msg in m.get("messages", []):
                to = "everyone" if msg.get("to") == "all" else scn.actors.get(msg.get("to"), None) and scn.actors[msg["to"]].short
                out.append(f"- **{who}** to {to}: {msg.get('text', '')}")
            for resp in m.get("responses", []):
                out.append(f"- **{who}** {resp.get('decision')}s {resp.get('proposal_id')}: {resp.get('reason', '')}")
            if m.get("proposal"):
                p = m["proposal"]
                from .referee import deal_label
                out.append(f"- **{who}** tables {p['id']}: {deal_label(scn, p['members'], p['support'], p['abstain'])}. {p.get('pitch', '')}")
            if m.get("proposal_refused"):
                out.append(f"- *Referee:* {who}'s proposal was not tabled ({'; '.join(m['proposal_refused'])})")
            if m.get("walked_away"):
                out.append(f"- **{who}** walks away from the talks.")
        if rnd.get("formed"):
            out += ["", f"**{rnd['formed']} forms a government.**"]
        out.append("")
    if r.government:
        g = r.government
        out += ["## The deal", "", f"Confidence vote: {g['vote']['for']} for, {g['vote']['against']} against, "
                f"{g['vote']['abstain']} abstaining.", ""]
        for issue_id, opt in g["terms"].items():
            out.append(f"- {scn.issues[issue_id].title}: {scn.issues[issue_id].options[opt]}")
        out += ["", "## Who gave what", ""]
        for a, s in sorted(r.ledger.items(), key=lambda kv: -scn.actors[kv[0]].weight):
            if a not in [*g["members"], *g["support"], *g["abstain"]]:
                continue
            out.append(f"- **{scn.actors[a].short}** scored {s['score']} of {s['max']}. "
                       f"Gave up: {', '.join(s['gave_up']) or 'nothing'}.")
    if r.errors:
        out += ["", "## Errors", "", *[f"- {e}" for e in r.errors]]
    return "\n".join(out) + "\n"


def summarise(scn: Scenario, results: list[RunResult], brain_name: str) -> dict[str, Any]:
    n = len(results)
    outcomes = Counter(r.label for r in results)
    roles: dict[str, Counter] = defaultdict(Counter)
    terms: dict[str, Counter] = defaultdict(Counter)
    gave_up: dict[str, Counter] = defaultdict(Counter)
    scores: dict[str, list[int]] = defaultdict(list)
    rounds = [r.rounds for r in results]
    for r in results:
        g = r.government
        for a in scn.actors:
            if not g:
                roles[a]["no government"] += 1
            elif a in g["members"]:
                roles[a]["in government"] += 1
            elif a in g["support"]:
                roles[a]["support deal"] += 1
            elif a in g["abstain"]:
                roles[a]["abstains"] += 1
            else:
                roles[a]["opposition"] += 1
        if not g:
            continue
        for issue_id, opt in g["terms"].items():
            terms[issue_id][opt] += 1
        for a in [*g["members"], *g["support"], *g["abstain"]]:
            s = r.ledger[a]
            scores[a].append(s["score"])
            for issue_id in s["gave_up"]:
                gave_up[a][issue_id] += 1
    return {
        "scenario": scn.id, "brain": brain_name, "runs": n,
        "outcomes": dict(outcomes.most_common()),
        "roles": {a: dict(c) for a, c in roles.items()},
        "terms": {i: dict(c.most_common()) for i, c in terms.items()},
        "gave_up": {a: dict(c.most_common()) for a, c in gave_up.items()},
        "avg_score_when_signed": {a: round(sum(v) / len(v), 1) for a, v in scores.items() if v},
        "avg_rounds": round(sum(rounds) / n, 1) if n else 0,
        "errors": sum(len(r.errors) for r in results),
    }


def summary_md(scn: Scenario, s: dict[str, Any]) -> str:
    n = s["runs"]
    pct = lambda k: f"{k} of {n} ({100 * k / n:.0f}%)"  # noqa: E731
    out = [f"# {scn.title}: {n} runs", "",
           f"Brain: `{s['brain']}`. These are explorations of how the talks *could* go, not predictions.", ""]
    if s["brain"] == "stub":
        out += ["> **Stub runs.** The parties here are played by simple rules, not by Claude. "
                "Use these to check the plumbing, not to read anything into NZ politics.", ""]
    out += ["## How it ended", ""]
    for label, k in s["outcomes"].items():
        out.append(f"- {label}: {pct(k)}")
    out += ["", f"Average rounds of talks: {s['avg_rounds']}.", "", "## Where each party ended up", "",
            "| Party | In government | Support deal | Abstains | Opposition | No government |",
            "|---|---|---|---|---|---|"]
    for a in sorted(scn.actors, key=lambda x: -scn.actors[x].weight):
        c = s["roles"].get(a, {})
        out.append(f"| {scn.actors[a].short} | " + " | ".join(str(c.get(k, 0)) for k in
                   ["in government", "support deal", "abstains", "opposition", "no government"]) + " |")
    out += ["", "## What the deals said", "", "How often each option ended up in a government's terms.", ""]
    for issue_id, c in s["terms"].items():
        issue = scn.issues[issue_id]
        parts = [f"{issue.options[o]} {k}" for o, k in c.items()]
        out.append(f"- **{issue.title}:** {'; '.join(parts)}")
    out += ["", "## What each party most often gave up", ""]
    for a, c in s["gave_up"].items():
        top = ", ".join(f"{scn.issues[i].title} ({k})" for i, k in list(c.items())[:4])
        avg = s["avg_score_when_signed"].get(a)
        out.append(f"- **{scn.actors[a].short}** (average score {avg} when it signed): {top}")
    if s["errors"]:
        out += ["", f"{s['errors']} model errors were logged; see the run transcripts."]
    return "\n".join(out) + "\n"


def results_doc(scn: Scenario, results: list[RunResult], s: dict[str, Any],
                meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """One file a reader (Maijel's Maijarium page) can show without the scenario pack (0.2.0)."""
    from .referee import deal_label
    runs = []
    for r in results:
        g = r.government
        runs.append({
            "seed": r.seed, "label": r.label, "outcome": r.outcome, "rounds": r.rounds,
            "errors": len(r.errors), "transcript": f"run-{r.seed:03d}.md",
            "government": None if not g else {
                "label": deal_label(scn, g["members"], g["support"], g["abstain"]),
                "members": g["members"], "support": g["support"], "abstain": g["abstain"],
                "vote": g["vote"], "terms": g["terms"],
            },
        })
    return {
        **(meta or {}),
        "scenario": {"id": scn.id, "title": scn.title},
        "summary": s,
        "labels": {
            "actors": {a.id: {"name": a.name, "short": a.short, "weight": a.weight} for a in scn.actors.values()},
            "issues": {i.id: {"title": i.title, "options": i.options} for i in scn.issues.values()},
        },
        "runs_list": runs,
    }


def write_outputs(scn: Scenario, results: list[RunResult], brain_name: str, out_dir: Path,
                  meta: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        (out_dir / f"run-{r.seed:03d}.json").write_text(json.dumps(r.to_dict(), indent=1, default=list))
        (out_dir / f"run-{r.seed:03d}.md").write_text(transcript_md(scn, r))
    s = summarise(scn, results, brain_name)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    (out_dir / "summary.md").write_text(summary_md(scn, s))
    (out_dir / "results.json").write_text(json.dumps(results_doc(scn, results, s, meta), indent=1, ensure_ascii=False))
    return s
