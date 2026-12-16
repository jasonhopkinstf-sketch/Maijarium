"""Run a scenario: rounds of referee scene, actor moves, referee rulings.

One run is a story. Many runs (run_many) show patterns.
"""
from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .brains import Brain
from .referee import (
    Proposal, confidence_vote, deal_label, normalise_terms, red_line_breaches, satisfaction,
    validate_proposal,
)
from .scenario import Scenario


@dataclass
class RunResult:
    seed: int
    outcome: str                 # government | <no_deal_outcome>
    label: str
    rounds: int
    government: dict[str, Any] | None
    ledger: dict[str, Any]       # actor id -> satisfaction under the final terms
    log: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _view_for(scn: Scenario, actor_id: str, rnd: int, scene: str, event: str | None,
              proposals: list[Proposal], messages: list[dict[str, Any]], notes: dict[str, list[str]],
              feedback: dict[str, list[str]], walked: set[str]) -> dict[str, Any]:
    visible_msgs = [m for m in messages if m["round"] >= rnd - 2 and (m["to"] in ("all", actor_id) or m["from"] == actor_id)]
    return {
        "round": rnd,
        "rounds_total": scn.max_rounds,
        "date": scn.round_label(rnd),
        "deadline": scn.round_label(scn.max_rounds - 1),
        "scene": scene,
        "event": event,
        "you_are": actor_id,
        "open_proposals": [
            {**p.to_dict(), "signatories": p.signatories,
             "vote": confidence_vote(scn, p.members, p.support, p.abstain)}
            for p in proposals if p.status == "open"
        ],
        "messages": visible_msgs[-30:],
        "your_earlier_aims": notes.get(actor_id, [])[-4:],
        "referee_feedback_to_you": feedback.get(actor_id, [])[-6:],
        "walked_away": sorted(walked),
    }


def run_one(scn: Scenario, brain: Brain, seed: int, on_round: Callable[[int, str], None] | None = None,
            on_step: Callable[[list[dict[str, Any]]], None] | None = None) -> RunResult:
    """on_step (0.3.0) is called with the log so far after the scene is set, after every turn and after each round's
    ruling, so a watcher can follow the run as it happens (see live.py)."""
    rng = random.Random(seed)
    proposals: list[Proposal] = []
    messages: list[dict[str, Any]] = []
    notes: dict[str, list[str]] = {}
    feedback: dict[str, list[str]] = {}
    walked: set[str] = set()
    log: list[dict[str, Any]] = []
    errors: list[str] = []
    next_id = 1
    used_events: set[str] = set()
    formed: Proposal | None = None
    rnd = 0

    for rnd in range(scn.max_rounds):
        # 1. Referee draws an event and sets the scene.
        event = None
        for ev in rng.sample(scn.events, len(scn.events)):
            if ev.id not in used_events and rng.random() < ev.probability:
                event = ev.text
                used_events.add(ev.id)
                break
        state_view = {
            "round": rnd, "date": scn.round_label(rnd), "event": event,
            "open_proposals": [p.to_dict() for p in proposals if p.status == "open"],
            "recent_public_messages": [m for m in messages if m["to"] == "all"][-12:],
            "walked_away": sorted(walked),
        }
        try:
            scene = brain.scene(scn, state_view, rng)
        except Exception as e:  # keep the run going; note it
            scene = f"{scn.round_label(rnd)}."
            errors.append(f"round {rnd} referee: {e}")
        round_log: dict[str, Any] = {"round": rnd, "date": scn.round_label(rnd), "event": event, "scene": scene, "moves": []}
        step = (lambda: on_step(log + [round_log])) if on_step else (lambda: None)
        step()

        # 2. Actors move, in a random order each round.
        order = [a for a in scn.actors if a not in walked]
        rng.shuffle(order)
        for actor_id in order:
            actor = scn.actors[actor_id]
            view = _view_for(scn, actor_id, rnd, scene, event, proposals, messages, notes, feedback, walked)
            try:
                action = brain.act(scn, actor, view, rng)
            except Exception as e:
                errors.append(f"round {rnd} {actor_id}: {e}")
                round_log["moves"].append({"actor": actor_id, "error": str(e)})
                step()
                continue
            move: dict[str, Any] = {"actor": actor_id}
            aim = action.get("next_steps") or action.get("private_note")
            if aim:
                notes.setdefault(actor_id, []).append(f"[{scn.round_label(rnd)}] {aim}")
                move["next_steps"] = aim
            for m in action.get("messages") or []:
                to = m.get("to", "all")
                if to != "all" and to not in scn.actors:
                    continue
                messages.append({"round": rnd, "from": actor_id, "to": to, "text": m.get("text", "")})
            move["messages"] = action.get("messages") or []

            # responses to open proposals
            for r in action.get("responses") or []:
                p = next((x for x in proposals if x.id == r.get("proposal_id") and x.status == "open"), None)
                if p is None:
                    continue
                d = r.get("decision")
                if d == "withdraw" and p.by == actor_id:
                    p.status = "withdrawn"
                elif d == "accept" and actor_id in p.signatories:
                    breaches = red_line_breaches(actor, p.terms) if scn.rules.get("red_lines_enforced", True) else []
                    if breaches:
                        feedback.setdefault(actor_id, []).append(
                            f"Your acceptance of {p.id} was refused: it breaches your red lines on {', '.join(breaches)}.")
                    else:
                        p.accepted_by.add(actor_id)
                        p.rejected_by.pop(actor_id, None)
                elif d == "reject" and actor_id in p.signatories:
                    p.accepted_by.discard(actor_id)
                    p.rejected_by[actor_id] = r.get("reason", "")
            move["responses"] = action.get("responses") or []

            # a new proposal replaces the actor's earlier open ones
            np_ = action.get("new_proposal") or {}
            if np_.get("make_proposal"):
                raw_terms = {t["issue"]: t["option"] for t in np_.get("terms") or [] if "issue" in t and "option" in t}
                members = list(dict.fromkeys(np_.get("members") or []))
                p = Proposal(
                    id=f"P{next_id}", by=actor_id, round=rnd,
                    members=members, support=list(dict.fromkeys(np_.get("support") or [])),
                    abstain=list(dict.fromkeys(np_.get("abstain") or [])),
                    terms=raw_terms, side_deals=np_.get("side_deals", ""), pitch=np_.get("pitch", ""),
                )
                # Unknown issues/options are caught on the raw terms; the rest on the full deal.
                errs = validate_proposal(scn, p)
                if not errs:
                    p.terms = normalise_terms(scn, members, raw_terms)
                    errs = validate_proposal(scn, p)
                if errs:
                    feedback.setdefault(actor_id, []).append(f"Your proposal was not tabled: {'; '.join(errs)}.")
                    move["proposal_refused"] = errs
                else:
                    for old in proposals:
                        if old.by == actor_id and old.status == "open":
                            old.status = "superseded"
                    if actor_id in p.signatories:
                        p.accepted_by.add(actor_id)
                    proposals.append(p)
                    next_id += 1
                    move["proposal"] = p.to_dict()
            if action.get("walk_away"):
                walked.add(actor_id)
                for p in proposals:
                    if p.status == "open" and actor_id in p.signatories:
                        p.accepted_by.discard(actor_id)
                move["walked_away"] = True
            round_log["moves"].append(move)
            step()

        # 3. Referee rules: does any open proposal now form a government?
        ready = [p for p in proposals if p.status == "open" and set(p.signatories) <= p.accepted_by
                 and not validate_proposal(scn, p)]
        if ready:
            formed = max(ready, key=lambda p: (confidence_vote(scn, p.members, p.support, p.abstain)["for"], -p.round))
            formed.status = "formed"
            round_log["formed"] = formed.id
        log.append(round_log)
        if on_step:
            on_step(log)
        if on_round:
            on_round(rnd, scene)
        if formed:
            break
        # 0.2.0: when every party's first turn failed (no key, a refusal on every turn), the rest of the run would fail the
        # same way and still cost money, so it stops here
        if rnd == 0 and round_log["moves"] and all(m.get("error") for m in round_log["moves"]):
            errors.append("every party's first turn failed, so this run stopped after round 1")
            break

    if formed:
        vote = confidence_vote(scn, formed.members, formed.support, formed.abstain)
        ledger = {a: satisfaction(scn.actors[a], formed.terms) for a in scn.actors}
        return RunResult(
            seed=seed, outcome="government",
            label=deal_label(scn, formed.members, formed.support, formed.abstain),
            rounds=rnd + 1,
            government={**formed.to_dict(), "vote": vote},
            ledger=ledger, log=log, errors=errors,
        )
    outcome = scn.rules.get("no_deal_outcome", "no_deal")
    return RunResult(seed=seed, outcome=outcome, label=outcome.replace("_", " "), rounds=len(log),
                     government=None, ledger={}, log=log, errors=errors)


def run_many(scn: Scenario, brain_factory: Callable[[], Brain], runs: int, base_seed: int = 1,
             parallel: int = 1, on_done: Callable[[RunResult], None] | None = None,
             on_step: Callable[[int, list[dict[str, Any]]], None] | None = None) -> list[RunResult]:
    seeds = [base_seed + i for i in range(runs)]

    def one(seed: int) -> RunResult:
        r = run_one(scn, brain_factory(), seed, on_step=(lambda lg: on_step(seed, lg)) if on_step else None)
        if on_done:
            on_done(r)
        return r

    if parallel <= 1:
        return [one(s) for s in seeds]
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        return list(ex.map(one, seeds))
