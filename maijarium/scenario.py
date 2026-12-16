"""Load a scenario pack: actors (character sheets), issues, rules, events.

The engine is generic. A scenario pack is a folder with scenario.yaml, an
issues file and one YAML sheet per actor. Nothing here knows about politics:
"weight" can be seats, shares, votes or anything else the pack declares.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Issue:
    id: str
    title: str
    options: dict[str, str]  # option id -> description


@dataclass
class Stance:
    preferred: str
    acceptable: list[str]
    importance: int  # 1..5
    red_line: bool
    note: str = ""
    status: str = "unverified"  # verified | unverified | inferred


@dataclass
class RuleOut:
    other: str
    firmness: str  # hard | soft


@dataclass
class Actor:
    id: str
    name: str
    short: str
    weight: int
    stances: dict[str, Stance]
    prefers: list[str]
    open_to: list[str]
    rule_outs: list[RuleOut]
    sheet: dict[str, Any]  # the full character sheet, given to the actor's agent

    def stance(self, issue_id: str) -> Stance:
        return self.stances[issue_id]

    def hard_rules_out(self, other: str) -> bool:
        return any(r.other == other and r.firmness == "hard" for r in self.rule_outs)


@dataclass
class Event:
    id: str
    probability: float
    text: str


@dataclass
class Scenario:
    id: str
    title: str
    description: str
    setting_for_referee: str
    actors: dict[str, Actor]
    issues: dict[str, Issue]
    rules: dict[str, Any]
    timeline: list[str]
    events: list[Event] = field(default_factory=list)
    weight_label: str = "weight"
    calendar: dict[str, Any] = field(default_factory=dict)
    rounds: int | None = None  # 0.3.0: a run's own round count, chosen when it starts; None = the pack's max_rounds

    @property
    def max_rounds(self) -> int:
        if self.rounds:
            return int(self.rounds)
        return int(self.rules.get("max_rounds", len(self.timeline) or 8))

    @property
    def labels(self) -> list[str]:
        """One date label per round (0.3.0).

        With the pack's own round count, the pack's timeline. With another count and a calendar
        (start, end, milestones), the rounds are spread evenly from start to end, so the last round
        is still the deadline; each milestone is named on the round that falls on it, or else on the
        first round after it.
        """
        n = self.max_rounds
        if len(self.timeline) == n or not self.calendar.get("start") or not self.calendar.get("end"):
            return [self.timeline[i] if i < len(self.timeline) else f"Round {i + 1}" for i in range(n)]
        start, end = _day(self.calendar["start"]), _day(self.calendar["end"])
        span = (end - start).days
        days = [start + timedelta(days=round(i * span / max(n - 1, 1))) for i in range(n)]
        notes: dict[int, list[str]] = {}
        for when, note in sorted((self.calendar.get("milestones") or {}).items(), key=lambda kv: str(kv[0])):
            d = _day(when)
            i = next((k for k, day in enumerate(days) if day >= d), None)
            if i is None:
                continue
            notes.setdefault(i, []).append(str(note) if days[i] == d else f"since {_fmt(d)}: {note}")
        return [f"{_fmt(day)}" + (f" ({'; '.join(notes[i])})" if i in notes else "") for i, day in enumerate(days)]

    def round_label(self, n: int) -> str:
        labels = self.labels
        return labels[n] if 0 <= n < len(labels) else f"Round {n + 1}"


def _day(v: Any) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


def _fmt(d: date) -> str:
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')}"


def load_scenario(path: str | Path, *, verified_only: bool = False,
                  soft_rule_outs: bool = False, soft_red_lines: bool = False, rounds: int | None = None) -> Scenario:
    """Read a scenario pack from disk.

    verified_only: drop every stance marked 'inferred' (the actor is treated as
      having no strong view: all options acceptable, importance 1) and drop
      characterisation such as leader style, so a run can be repeated without
      anything that was only a reading of the reporting.
    soft_rule_outs: treat every rule-out as soft (agents may reverse them).
    soft_red_lines: let agents accept terms outside their red lines.
    rounds: play this many rounds instead of the pack's max_rounds (2 to 20); the dates
      are spread over the pack's calendar so the last round is still the deadline.
    """
    if rounds is not None and not 2 <= int(rounds) <= 20:
        raise ValueError("rounds must be 2 to 20")
    root = Path(path)
    spec = yaml.safe_load((root / "scenario.yaml").read_text(encoding="utf-8"))

    issues_raw = yaml.safe_load((root / spec.get("issues", "issues.yaml")).read_text(encoding="utf-8"))
    issues = {
        i["id"]: Issue(id=i["id"], title=i["title"], options=dict(i["options"]))
        for i in issues_raw["issues"]
    }

    actors_spec = spec["actors"]
    weight_field = actors_spec.get("weight_field", "weight")
    actors: dict[str, Actor] = {}
    for actor_id in actors_spec["ids"]:
        sheet = yaml.safe_load((root / actors_spec.get("dir", "actors") / f"{actor_id}.yaml").read_text(encoding="utf-8"))
        stances: dict[str, Stance] = {}
        for issue_id, issue in issues.items():
            raw = (sheet.get("issue_stances") or {}).get(issue_id)
            if raw is None:
                raise ValueError(f"{actor_id}: no stance on issue '{issue_id}'")
            st = Stance(
                preferred=raw["preferred"],
                acceptable=list(dict.fromkeys([raw["preferred"], *(raw.get("acceptable") or [])])),
                importance=int(raw.get("importance", 3)),
                red_line=bool(raw.get("red_line", False)),
                note=str(raw.get("note", "") or ""),
                status=str(raw.get("status", "unverified")),
            )
            for opt in st.acceptable:
                if opt not in issue.options:
                    raise ValueError(f"{actor_id}: unknown option '{opt}' on issue '{issue_id}'")
            if verified_only and st.status == "inferred":
                st = Stance(preferred=st.preferred, acceptable=list(issue.options), importance=1,
                            red_line=False, note="(inferred stance dropped for this run)", status="dropped")
            if soft_red_lines:
                st.red_line = False
            stances[issue_id] = st

        cs = sheet.get("coalition_stance") or {}
        rule_outs = [
            RuleOut(other=r["party"], firmness="soft" if soft_rule_outs else r.get("firmness", "soft"))
            for r in (cs.get("rules_out") or [])
            if isinstance(r, dict) and r.get("party")
        ]
        if verified_only:
            sheet = {k: v for k, v in sheet.items() if k not in ("leader_style",)}
            sheet["issue_stances"] = {
                k: v for k, v in (sheet.get("issue_stances") or {}).items() if v.get("status") != "inferred"
            }
        actors[actor_id] = Actor(
            id=actor_id,
            name=sheet.get("name", actor_id),
            short=sheet.get("short", actor_id),
            weight=int(sheet.get(weight_field) or 0),
            stances=stances,
            prefers=list(cs.get("prefers") or []),
            open_to=list(cs.get("open_to") or []),
            rule_outs=rule_outs,
            sheet=sheet,
        )

    known = set(actors)
    for a in actors.values():
        for r in a.rule_outs:
            if r.other not in known:
                raise ValueError(f"{a.id}: rules out unknown actor '{r.other}'")

    rules = dict(spec.get("rules") or {})
    if soft_rule_outs:
        rules["hard_rule_outs_enforced"] = False
    if soft_red_lines:
        rules["red_lines_enforced"] = False

    return Scenario(
        id=spec["id"],
        title=spec.get("title", spec["id"]),
        description=spec.get("description", ""),
        setting_for_referee=spec.get("setting_for_referee", ""),
        actors=actors,
        issues=issues,
        rules=rules,
        timeline=list(spec.get("timeline") or []),
        events=[Event(**e) for e in (spec.get("events") or [])],
        weight_label=actors_spec.get("weight_label", "weight"),
        calendar=dict(spec.get("calendar") or {}),
        rounds=int(rounds) if rounds else None,
    )
