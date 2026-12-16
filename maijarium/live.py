"""The watchable form of a run (0.3.0): every turn, the referee's rulings, and how close a deal is.

Maijel's Maijarium page shows this while a batch runs (the engine rewrites it after every turn
and the Run workflow pushes it to a `live-<batch>` branch) and replays it once the batch is done
(it is kept beside the results on the `results` branch, as runs/<batch>/live/seed-NNN.json).

It is worked out from the run's log alone, the same way for a run still going and a finished one,
and for logs written before 0.3.0. The referee's rulings are replayed here with the same code
the engine uses (referee.py), so what the page shows is what the engine decided:
  - a proposal tabled, or refused (and why), and older ones of the same party superseded
  - an acceptance the referee refused because it breaches that party's red lines
  - an answer to a proposal that isn't on the table (a party named the wrong one)
  - a party walking away, and a government forming
After each round it scores every open proposal: how many of the seats it needs have said yes.
The best one is the "closest deal", and its yes share is the closeness meter (100 = formed).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .referee import Proposal, confidence_vote, deal_label, red_line_breaches, validate_proposal
from .scenario import Scenario

VERSION = 1


def _proposal(d: dict[str, Any]) -> Proposal:
    p = Proposal(id=d["id"], by=d["by"], round=d.get("round", 0), members=list(d.get("members") or []),
                 support=list(d.get("support") or []), abstain=list(d.get("abstain") or []),
                 terms=dict(d.get("terms") or {}), side_deals=d.get("side_deals", ""), pitch=d.get("pitch", ""))
    p.accepted_by = set(d.get("accepted_by") or [])
    p.rejected_by = dict(d.get("rejected_by") or {})
    return p


def _short(scn: Scenario, a: str) -> str:
    return scn.actors[a].short if a in scn.actors else a


def _standing(scn: Scenario, p: Proposal) -> dict[str, Any]:
    w = lambda ids: sum(scn.actors[a].weight for a in ids if a in scn.actors)  # noqa: E731
    sig = [a for a in p.signatories if a in scn.actors]
    yes = [a for a in sig if a in p.accepted_by]
    no = [a for a in sig if a in p.rejected_by]
    waiting = [a for a in sig if a not in p.accepted_by and a not in p.rejected_by]
    problems = validate_proposal(scn, p)
    need = w(sig) or 1
    return {
        "id": p.id, "by": p.by, "round": p.round, "label": deal_label(scn, p.members, p.support, p.abstain),
        "members": p.members, "support": p.support, "abstain": p.abstain, "pitch": p.pitch,
        "yes": yes, "no": no, "waiting": waiting, "reasons": {a: p.rejected_by[a] for a in no},
        "vote": confidence_vote(scn, p.members, p.support, p.abstain),
        "valid": not problems, "problems": problems,
        "closeness": round(100 * w(yes) / need),
    }


def replay(scn: Scenario, log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The log, round by round, with each turn tidied for reading and the referee's rulings and standings added."""
    proposals: list[Proposal] = []
    walked: set[str] = set()
    rounds: list[dict[str, Any]] = []
    for rl in log:
        rnd = rl.get("round", len(rounds))
        turns: list[dict[str, Any]] = []
        for mv in rl.get("moves") or []:
            a = mv.get("actor", "")
            t: dict[str, Any] = {"actor": a, "rulings": []}
            rulings: list[str] = t["rulings"]
            if mv.get("error"):
                t["error"] = "This party's turn failed, so it said nothing this round."
                turns.append(t)
                continue
            t["said"] = [{"to": m.get("to", "all"), "text": m.get("text", "")} for m in mv.get("messages") or [] if m.get("text")]
            if mv.get("next_steps"):
                t["aim"] = mv["next_steps"]
            answers = []
            for r in mv.get("responses") or []:
                pid, d = r.get("proposal_id"), r.get("decision")
                ans = {"proposal": pid, "decision": d, "reason": r.get("reason", "")}
                p = next((x for x in proposals if x.id == pid and x.status == "open"), None)
                if p is None:
                    ans["ruled"] = "not_on_table"
                    rulings.append(f"{_short(scn, a)} answered {pid}, which isn't on the table, so it counts for nothing.")
                elif d == "withdraw":
                    if p.by == a:
                        p.status = "withdrawn"
                        rulings.append(f"{_short(scn, a)} withdrew {pid}.")
                    else:
                        ans["ruled"] = "not_theirs"
                elif a not in p.signatories:
                    ans["ruled"] = "not_named"
                    rulings.append(f"{_short(scn, a)} isn't named in {pid}, so its answer counts for nothing.")
                elif d == "accept":
                    breaches = red_line_breaches(scn.actors[a], p.terms) if (a in scn.actors and scn.rules.get("red_lines_enforced", True)) else []
                    if breaches:
                        ans["ruled"] = "red_line"
                        titles = ", ".join(scn.issues[i].title if i in scn.issues else i for i in breaches)
                        rulings.append(f"The referee refused {_short(scn, a)}'s yes to {pid}: it breaches its red lines on {titles}.")
                    else:
                        p.accepted_by.add(a)
                        p.rejected_by.pop(a, None)
                elif d == "reject":
                    p.accepted_by.discard(a)
                    p.rejected_by[a] = r.get("reason", "")
                answers.append(ans)
            t["answers"] = answers
            if mv.get("proposal_refused"):
                t["refused"] = mv["proposal_refused"]
                rulings.append(f"The referee didn't table {_short(scn, a)}'s proposal: {'; '.join(mv['proposal_refused'])}.")
            if mv.get("proposal"):
                np_ = _proposal(mv["proposal"])
                for old in proposals:
                    if old.by == a and old.status == "open":
                        old.status = "superseded"
                        rulings.append(f"{old.id} is off the table: {_short(scn, a)}'s new proposal replaces it.")
                proposals.append(np_)
                t["proposal"] = {"id": np_.id, "label": deal_label(scn, np_.members, np_.support, np_.abstain),
                                 "members": np_.members, "support": np_.support, "abstain": np_.abstain,
                                 "terms": np_.terms, "pitch": np_.pitch, "side_deals": np_.side_deals}
            if mv.get("walked_away"):
                walked.add(a)
                t["walked"] = True
                for p in proposals:
                    if p.status == "open":
                        p.accepted_by.discard(a)
                rulings.append(f"{_short(scn, a)} walked away from the talks.")
            turns.append(t)
        out: dict[str, Any] = {"round": rnd, "date": rl.get("date", ""), "event": rl.get("event"),
                               "scene": rl.get("scene", ""), "turns": turns, "rulings": []}
        if rl.get("formed"):
            p = next((x for x in proposals if x.id == rl["formed"]), None)
            if p:
                p.status = "formed"
                out["formed"] = p.id
                out["rulings"].append(f"Everyone named in {p.id} said yes and it wins the confidence vote: "
                                      f"a government is formed ({deal_label(scn, p.members, p.support, p.abstain)}).")
        live = [x for x in proposals if x.status in ("open", "formed")]
        standing = sorted((_standing(scn, x) for x in live), key=lambda s: (s["valid"], s["closeness"], s["round"]), reverse=True)
        out["standing"] = standing
        best = standing[0] if standing else None
        out["closest"] = best["id"] if best else None
        out["closeness"] = 100 if out.get("formed") else (best["closeness"] if best and best["valid"] else 0)
        stances: dict[str, str] = {}
        for a in scn.actors:
            if a in walked:
                stances[a] = "walked"
            elif not best or a not in best["members"] + best["support"] + best["abstain"]:
                stances[a] = "outside"
            elif a in best["yes"]:
                stances[a] = "yes"
            elif a in best["no"]:
                stances[a] = "no"
            else:
                stances[a] = "waiting"
        out["stances"] = stances
        rounds.append(out)
    return rounds


def live_doc(scn: Scenario, seed: int, log: list[dict[str, Any]], *, status: str = "running",
             outcome: str | None = None, label: str | None = None, errors: int = 0) -> dict[str, Any]:
    """One run, ready for the page: the replayed rounds plus what the page needs to label them."""
    rounds = replay(scn, log)
    last = rounds[-1] if rounds else None
    return {
        "version": VERSION, "seed": seed, "status": status, "outcome": outcome, "label": label, "errors": errors,
        "rounds_total": scn.max_rounds, "round_now": (last["round"] + 1) if last else 0,
        "closeness": last["closeness"] if last else 0,
        "track": [r["closeness"] for r in rounds],
        "dates": scn.labels,
        "actors": {a.id: {"name": a.name, "short": a.short, "weight": a.weight} for a in scn.actors.values()},
        "issues": {i.id: {"title": i.title, "options": i.options} for i in scn.issues.values()},
        "rounds": rounds,
    }


def summary_of(doc: dict[str, Any]) -> dict[str, Any]:
    """The line for one run on the batch's live list."""
    last = doc["rounds"][-1] if doc["rounds"] else None
    turns = last["turns"] if last else []
    said = next((t for t in reversed(turns) if t.get("said")), None)
    return {
        "seed": doc["seed"], "status": doc["status"], "outcome": doc.get("outcome"), "label": doc.get("label"),
        "round_now": doc["round_now"], "rounds_total": doc["rounds_total"], "closeness": doc["closeness"],
        "track": doc["track"], "date": last["date"] if last else "", "turns_this_round": len(turns),
        "latest": ({"actor": said["actor"], "text": said["said"][-1]["text"][:200]} if said else None),
        "closest": next((s["label"] for s in (last or {}).get("standing", []) if s["id"] == (last or {}).get("closest")), None),
    }


def write_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.replace(tmp, path)


def seed_file(seed: int) -> str:
    # not run-NNN.json: publish_results leaves files of that name out of the results branch
    return f"seed-{seed:03d}.json"
