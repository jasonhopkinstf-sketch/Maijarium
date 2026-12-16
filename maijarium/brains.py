"""The minds behind the actors and the referee.

Two kinds:
- ClaudeBrain: each actor and the referee is a Claude agent (Anthropic API).
  The key is read from the environment (ANTHROPIC_API_KEY, or an
  `ant auth login` profile). Nothing is ever written to disk about it.
- StubBrain: a rule-of-thumb player with no API calls, for tests and for
  checking the plumbing. Its results say nothing about real politics.
"""
from __future__ import annotations

import json
import os
import random
import time
from itertools import combinations
from typing import Any, Protocol

import yaml

from .referee import (
    confidence_vote, lead_of, normalise_terms, passes_confidence, red_line_breaches,
)
from .cost import FALLBACK_MODELS, add_usage
from .scenario import Actor, Scenario

# ---------------------------------------------------------------------------
# The action an actor returns each round. Same shape for every brain.
# ---------------------------------------------------------------------------

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        # 0.2.0: worded as a plan, not as "reasoning": asking a model to write out its reasoning is read by Anthropic's
        # classifiers as an attempt to extract it, and Haiku 5.5 declined every turn
        "next_steps": {"type": "string", "description": "Your side's aim for the next round, in one to three sentences. Kept for your later turns; the other parties never see it."},
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "An actor id, or 'all' for a public statement."},
                    "text": {"type": "string"},
                },
                "required": ["to", "text"],
                "additionalProperties": False,
            },
        },
        "responses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "proposal_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["accept", "reject", "withdraw"]},
                    "reason": {"type": "string"},
                },
                "required": ["proposal_id", "decision", "reason"],
                "additionalProperties": False,
            },
        },
        "new_proposal": {
            "type": "object",
            "properties": {
                "make_proposal": {"type": "boolean"},
                "members": {"type": "array", "items": {"type": "string"}},
                "support": {"type": "array", "items": {"type": "string"}},
                "abstain": {"type": "array", "items": {"type": "string"}},
                "terms": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"issue": {"type": "string"}, "option": {"type": "string"}},
                        "required": ["issue", "option"],
                        "additionalProperties": False,
                    },
                },
                "side_deals": {"type": "string", "description": "Portfolios, roles, process (e.g. who is Deputy PM)."},
                "pitch": {"type": "string", "description": "One or two sentences to the other parties."},
            },
            "required": ["make_proposal", "members", "support", "abstain", "terms", "side_deals", "pitch"],
            "additionalProperties": False,
        },
        "walk_away": {"type": "boolean", "description": "True only if you are leaving talks for opposition for good."},
    },
    "required": ["next_steps", "messages", "responses", "new_proposal", "walk_away"],
    "additionalProperties": False,
}

SCENE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"scene": {"type": "string"}},
    "required": ["scene"],
    "additionalProperties": False,
}


class Brain(Protocol):
    name: str

    def act(self, scn: Scenario, actor: Actor, view: dict[str, Any], rng: random.Random) -> dict[str, Any]: ...

    def scene(self, scn: Scenario, view: dict[str, Any], rng: random.Random) -> str: ...


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def actor_system_prompt(scn: Scenario, actor: Actor) -> str:
    others = []
    for o in scn.actors.values():
        if o.id == actor.id:
            continue
        public_red = [i for i, s in o.stances.items() if s.red_line]
        others.append(
            f"- {o.id} ({o.name}): {o.weight} {scn.weight_label}; prefers {o.prefers or '-'}; "
            f"rules out {[f'{r.other} ({r.firmness})' for r in o.rule_outs] or '-'}; "
            f"public red lines on {public_red or '-'}"
        )
    issues = "\n".join(
        f"- {i.id} ({i.title}): " + "; ".join(f"{k} = {v}" for k, v in i.options.items())
        for i in scn.issues.values()
    )
    sheet = yaml.safe_dump(actor.sheet, sort_keys=False, allow_unicode=True, width=100)
    return f"""You are playing {actor.name} ({actor.id}) in a simulation: {scn.title}.

{scn.description}

Play this actor as its own documents and record describe it: its goals, red lines,
negotiating style and pressures. Be realistic, not a caricature. Act in its interest
as it sees it, including walking away or accepting a second election if that is what
it would do. Statuses in the sheet: verified = sourced, unverified = not checked,
inferred = a reading of reporting; lean less on inferred lines.

How the game works (the referee enforces these in code):
- Each round you can send messages, accept or reject open proposals, withdraw your own,
  and table one new proposal (which replaces your earlier ones).
- A proposal names members (in government), support (confidence and supply) and
  abstain (abstains on confidence), plus terms: one option per issue. Issues left out
  follow the largest member's preference.
- A government forms at the end of a round when everyone named in a proposal has
  accepted it and it wins a confidence vote: members + support vote for, abstainers
  abstain, everyone else is counted against; it needs more for than against.
  Total {scn.weight_label}: {scn.rules.get('total_weight')}.
- Red lines enforced: {scn.rules.get('red_lines_enforced', True)}. Hard rule-outs enforced: {scn.rules.get('hard_rule_outs_enforced', True)}.
- After the last round with no government: {scn.rules.get('no_deal_outcome', 'no deal')}.
- Use only actor ids, issue ids and option ids exactly as listed.

Issues and options:
{issues}

The other actors (public information):
{chr(10).join(others)}

Your character sheet:
```yaml
{sheet}```

Reply with JSON only, matching the schema you are given. Keep messages short and in
character. Make a proposal only when it moves things forward."""


def actor_turn_prompt(view: dict[str, Any]) -> str:
    return "Current state of the talks:\n```json\n" + json.dumps(view, indent=1, ensure_ascii=False) + "\n```\nYour move."


def referee_system_prompt(scn: Scenario) -> str:
    return f"""{scn.setting_for_referee}

Scenario: {scn.title}. {scn.description}

Each round you get the state of the talks and possibly a news event. Write the scene
for this round in 3-5 plain sentences: the date, what moved, who is under pressure and
why, and the event if there is one. Do not invent positions; describe only what the
state shows. Reply with JSON matching the schema."""


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------

class ClaudeBrain:
    """Actors and referee as Claude agents.

    model: defaults to claude-opus-5-5. effort: low | medium | high.
    Refusals fall back on the server (server-side fallback, 'default' routing) on the
    models that have it. Haiku 5.5 has none, so it is left off there (0.2.0).
    """

    def __init__(self, model: str = "claude-opus-5-5", referee_model: str | None = None,
                 effort: str = "medium", max_tokens: int = 16000, fallbacks: bool | None = None):
        import anthropic  # imported here so the stub works without the SDK

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY / ant auth profile
        self.model = model
        self.referee_model = referee_model or model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks  # None: on wherever the model supports it
        self.name = f"claude:{model}"
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "calls": 0}
        self.usage_by_model: dict[str, dict[str, int]] = {}

    def _call(self, model: str, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        use_fallbacks = (model in FALLBACK_MODELS) if self.fallbacks is None else self.fallbacks
        if use_fallbacks:
            extra = {
                "extra_headers": {"anthropic-beta": "server-side-fallback-2026-07-01"},
                "extra_body": {"fallbacks": "default"},
            }
        resp = self.client.messages.create(
            model=model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            **extra,
        )
        u = resp.usage
        self.usage["calls"] += 1
        add_usage(self.usage, u)
        add_usage(self.usage_by_model.setdefault(model, {}), u)
        if resp.stop_reason == "refusal":
            sd = getattr(resp, "stop_details", None)
            sd = sd if isinstance(sd, dict) else (sd.model_dump() if hasattr(sd, "model_dump") else {})
            why = ", ".join(str(sd[k]) for k in ("category", "explanation") if sd.get(k))
            raise RuntimeError(f"model declined this turn ({why or 'no reason given'})")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("model ran out of tokens this turn")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)

    def act(self, scn: Scenario, actor: Actor, view: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return self._call(self.model, actor_system_prompt(scn, actor), actor_turn_prompt(view), ACTION_SCHEMA)

    def scene(self, scn: Scenario, view: dict[str, Any], rng: random.Random) -> str:
        out = self._call(self.referee_model, referee_system_prompt(scn),
                         "State:\n```json\n" + json.dumps(view, indent=1, ensure_ascii=False) + "\n```", SCENE_SCHEMA)
        return out["scene"]


# ---------------------------------------------------------------------------
# Stub: rule-of-thumb players, no API calls
# ---------------------------------------------------------------------------

def _utility(actor: Actor, terms: dict[str, str]) -> float:
    u = 0.0
    for issue_id, opt in terms.items():
        st = actor.stances[issue_id]
        if opt == st.preferred:
            u += st.importance
        elif opt not in st.acceptable:
            u -= st.importance * (3 if st.red_line else 1)
    return u


class StubBrain:
    """Plays by simple rules with some randomness. For tests and plumbing only.

    - Accepts a proposal when its utility clears a bar that falls as the
      deadline nears, plus noise.
    - Proposes a coalition built from its preferred partners, choosing terms
      that suit the members weighted by how much each issue matters to them.
    """

    name = "stub"

    def act(self, scn: Scenario, actor: Actor, view: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        # MAIJARIUM_STUB_DELAY (seconds per turn) slows the stub down to test the live view without spending anything
        if os.environ.get("MAIJARIUM_STUB_DELAY"):
            time.sleep(float(os.environ["MAIJARIUM_STUB_DELAY"]))
        rnd = view["round"]
        last = scn.max_rounds - 1
        pressure = rnd / max(last, 1)  # 0 at start, 1 at the deadline
        out: dict[str, Any] = {"next_steps": "", "messages": [], "responses": [],
                               "new_proposal": {"make_proposal": False, "members": [], "support": [], "abstain": [],
                                                "terms": [], "side_deals": "", "pitch": ""},
                               "walk_away": False}
        max_u = sum(s.importance for s in actor.stances.values())
        bar = max_u * (0.35 - 0.6 * pressure) + rng.gauss(0, 3)
        for p in view["open_proposals"]:
            if actor.id not in p["signatories"] or actor.id in p["accepted_by"]:
                continue
            terms = p["terms"]
            ok = not red_line_breaches(actor, terms)
            u = _utility(actor, terms)
            if actor.id in p["abstain"]:
                u += max_u * 0.2  # abstaining costs less than joining
            decision = "accept" if ok and u >= bar else "reject"
            out["responses"].append({"proposal_id": p["id"], "decision": decision,
                                     "reason": f"utility {u:.0f} vs bar {bar:.0f}"})
        if rng.random() < 0.35 + 0.3 * (actor.weight >= 20):
            prop = self._propose(scn, actor, rng)
            if prop:
                out["new_proposal"] = prop
                out["messages"].append({"to": "all", "text": f"{actor.short} tables a deal: {prop['pitch']}"})
        return out

    def _propose(self, scn: Scenario, actor: Actor, rng: random.Random) -> dict[str, Any] | None:
        pool = [a for a in [*actor.prefers, *actor.open_to] if a in scn.actors and a != actor.id]
        candidates = []
        for k in range(0, min(4, len(pool)) + 1):
            for combo in combinations(pool, k):
                members = [actor.id, *combo]
                if any(scn.actors[a].hard_rules_out(b) for a in members for b in members if a != b):
                    continue
                for abst in [[]] + [[x] for x in pool if x not in combo
                                    and not any(scn.actors[x].hard_rules_out(m) or scn.actors[m].hard_rules_out(x)
                                                for m in members)]:
                    vote = confidence_vote(scn, members, [], abst)
                    if passes_confidence(scn, vote):
                        candidates.append((members, abst))
        if not candidates:
            return None
        # smaller deals first, some randomness
        candidates.sort(key=lambda c: (len(c[0]) + len(c[1]), rng.random()))
        members, abstain = candidates[0] if rng.random() < 0.7 else rng.choice(candidates)
        everyone = [*members, *abstain]
        terms: dict[str, str] = {}
        for issue_id, issue in scn.issues.items():
            best, best_score = None, float("-inf")
            for opt in issue.options:
                if any(opt not in scn.actors[a].stance(issue_id).acceptable and scn.actors[a].stance(issue_id).red_line
                       for a in everyone):
                    continue
                s = 0.0
                for a in everyone:
                    st = scn.actors[a].stance(issue_id)
                    w = st.importance * (1.5 if a == actor.id else 1.0) * (0.6 if a in abstain else 1.0)
                    s += w if opt == st.preferred else (0 if opt in st.acceptable else -w)
                s += rng.gauss(0, 0.8)
                if s > best_score:
                    best, best_score = opt, s
            if best is not None:
                terms[issue_id] = best
        terms = normalise_terms(scn, members, terms)
        return {"make_proposal": True, "members": members, "support": [], "abstain": abstain,
                "terms": [{"issue": k, "option": v} for k, v in terms.items()],
                "side_deals": "", "pitch": f"led by {scn.actors[lead_of(scn, members)].short}"}

    def scene(self, scn: Scenario, view: dict[str, Any], rng: random.Random) -> str:
        bits = [f"{view['date']}."]
        bits.append(f"{len(view['open_proposals'])} proposals on the table.")
        return " ".join(bits)
