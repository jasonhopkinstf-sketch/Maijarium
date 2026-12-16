"""The referee's rules: what a valid deal is, when a deal forms, and the score.

These checks are code, not model judgement, so they are the same in every run:
the seat maths, red lines, rule-outs and the ledger of who gave what. The
referee *agent* (see brains.py) only narrates the scene and draws pressure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .scenario import Actor, Scenario


@dataclass
class Proposal:
    id: str
    by: str
    round: int
    members: list[str]
    support: list[str]
    abstain: list[str]
    terms: dict[str, str]          # issue id -> option id (complete after normalise)
    side_deals: str = ""
    pitch: str = ""
    accepted_by: set[str] = field(default_factory=set)
    rejected_by: dict[str, str] = field(default_factory=dict)  # actor -> reason
    status: str = "open"           # open | withdrawn | superseded | formed

    @property
    def signatories(self) -> list[str]:
        return [*self.members, *self.support, *self.abstain]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "by": self.by, "round": self.round,
            "members": self.members, "support": self.support, "abstain": self.abstain,
            "terms": self.terms, "side_deals": self.side_deals, "pitch": self.pitch,
            "accepted_by": sorted(self.accepted_by), "rejected_by": self.rejected_by,
            "status": self.status,
        }


def lead_of(scn: Scenario, members: list[str]) -> str | None:
    if not members:
        return None
    return max(members, key=lambda a: (scn.actors[a].weight, a))


def normalise_terms(scn: Scenario, members: list[str], terms: dict[str, str]) -> dict[str, str]:
    """Fill issues the deal leaves out with the largest member's preference."""
    lead = lead_of(scn, members)
    out: dict[str, str] = {}
    for issue_id in scn.issues:
        if issue_id in terms:
            out[issue_id] = terms[issue_id]
        elif lead is not None:
            out[issue_id] = scn.actors[lead].stance(issue_id).preferred
    return out


def confidence_vote(scn: Scenario, members: list[str], support: list[str], abstain: list[str]) -> dict[str, int]:
    w = lambda ids: sum(scn.actors[a].weight for a in ids)  # noqa: E731
    total = int(scn.rules.get("total_weight") or sum(a.weight for a in scn.actors.values()))
    for_ = w(members) + w(support)
    abst = w(abstain)
    return {"for": for_, "abstain": abst, "against": total - for_ - abst, "total": total}


def passes_confidence(scn: Scenario, vote: dict[str, int]) -> bool:
    rule = scn.rules.get("confidence", "for_greater_than_against")
    if rule == "absolute_majority":
        return vote["for"] > vote["total"] / 2
    return vote["for"] > vote["against"]


def red_line_breaches(actor: Actor, terms: dict[str, str]) -> list[str]:
    out = []
    for issue_id, opt in terms.items():
        st = actor.stances.get(issue_id)
        if st and st.red_line and opt not in st.acceptable:
            out.append(issue_id)
    return out


def validate_proposal(scn: Scenario, p: Proposal) -> list[str]:
    """Problems that make a proposal invalid as written. Empty list = valid."""
    errs: list[str] = []
    ids = p.signatories
    unknown = [a for a in ids if a not in scn.actors]
    if unknown:
        errs.append(f"unknown actors {unknown}")
    if len(set(ids)) != len(ids):
        errs.append("an actor appears in more than one role")
    if not p.members:
        errs.append("a deal needs at least one member of government")
    for issue_id, opt in p.terms.items():
        if issue_id not in scn.issues:
            errs.append(f"unknown issue '{issue_id}'")
        elif opt not in scn.issues[issue_id].options:
            errs.append(f"unknown option '{opt}' for issue '{issue_id}'")
    if errs:
        return errs
    if scn.rules.get("hard_rule_outs_enforced", True):
        # A firm rule-out covers any signed arrangement, abstention deals included.
        inside = p.signatories
        for a in inside:
            for b in inside:
                if a != b and scn.actors[a].hard_rules_out(b):
                    errs.append(f"{scn.actors[a].short} has firmly ruled out any deal with {scn.actors[b].short}")
    if scn.rules.get("red_lines_enforced", True):
        for a in ids:
            breaches = red_line_breaches(scn.actors[a], p.terms)
            if breaches:
                errs.append(f"breaches {scn.actors[a].short}'s red lines on {', '.join(breaches)}")
    vote = confidence_vote(scn, p.members, p.support, p.abstain)
    if not passes_confidence(scn, vote):
        errs.append(f"fails the confidence vote ({vote['for']} for, {vote['against']} against, {vote['abstain']} abstaining)")
    return errs


def satisfaction(actor: Actor, terms: dict[str, str]) -> dict[str, Any]:
    """How an actor fares under a set of terms.

    Per issue: got its preference -> +importance; an acceptable compromise -> 0;
    something it did not want -> -importance. 'gave_up' lists what it conceded.
    """
    score = 0
    won, compromised, gave_up = [], [], []
    for issue_id, opt in terms.items():
        st = actor.stances[issue_id]
        if opt == st.preferred:
            score += st.importance
            won.append(issue_id)
        elif opt in st.acceptable:
            compromised.append(issue_id)
        else:
            score -= st.importance
            gave_up.append(issue_id)
    max_score = sum(s.importance for s in actor.stances.values())
    return {"score": score, "max": max_score, "won": won, "compromised": compromised, "gave_up": gave_up}


def deal_label(scn: Scenario, members: list[str], support: list[str], abstain: list[str]) -> str:
    name = lambda ids: " + ".join(scn.actors[a].short for a in sorted(ids, key=lambda x: -scn.actors[x].weight))  # noqa: E731
    label = name(members)
    if support:
        label += f" (support: {name(support)})"
    if abstain:
        label += f" (abstaining: {name(abstain)})"
    return label
