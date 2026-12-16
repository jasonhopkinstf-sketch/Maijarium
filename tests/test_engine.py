"""Tests use the stub brain and a fake Claude client, so they need no API key."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from maijarium.brains import ACTION_SCHEMA, ClaudeBrain, StubBrain
from maijarium.engine import run_many, run_one
from maijarium.referee import Proposal, confidence_vote, normalise_terms, validate_proposal
from maijarium.report import summarise, write_outputs
from maijarium.scenario import load_scenario

PACK = Path(__file__).resolve().parents[1] / "scenarios" / "nz-coalition-2026"


@pytest.fixture(scope="module")
def scn():
    return load_scenario(PACK)


def test_pack_loads_with_all_stances(scn):
    assert len(scn.actors) == 7
    assert sum(a.weight for a in scn.actors.values()) == 130
    for a in scn.actors.values():
        assert set(a.stances) == set(scn.issues), a.id


def _deal(scn, members, support=(), abstain=(), **terms):
    p = Proposal("P", members[0], 0, list(members), list(support), list(abstain), {})
    p.terms = normalise_terms(scn, p.members, terms)
    return p


def test_right_bloc_with_top_abstaining_passes_confidence(scn):
    v = confidence_vote(scn, ["national", "act", "nz-first"], [], ["top"])
    assert v["for"] == 65 and v["abstain"] == 7


def test_firm_rule_out_blocks_deal(scn):
    p = _deal(scn, ["labour", "nz-first", "greens"])
    assert any("ruled out" in e for e in validate_proposal(scn, p))


def test_red_line_blocks_deal(scn):
    p = _deal(scn, ["national", "act", "nz-first", "top"], paris_agreement="withdraw")
    assert any("red lines" in e for e in validate_proposal(scn, p))


def test_known_feasible_deal_is_valid(scn):
    p = _deal(scn, ["national", "act", "nz-first", "top"],
              new_taxes="none", paris_agreement="stay", climate_commission="keep_independent",
              bottom_trawling="phased_with_review", competition="stronger_powers",
              lobbying_donations="caps_and_register", health_plan="cross_party_10yr",
              foreign_minister="someone_else")
    assert validate_proposal(scn, p) == []


def test_stub_runs_are_reproducible(scn):
    a = run_one(scn, StubBrain(), seed=7)
    b = run_one(scn, StubBrain(), seed=7)
    assert a.label == b.label and a.rounds == b.rounds


def test_twenty_stub_runs_write_a_summary(scn, tmp_path):
    results = run_many(scn, StubBrain, 20)
    s = write_outputs(scn, results, "stub", tmp_path)
    assert s["runs"] == 20
    assert (tmp_path / "summary.md").exists() and len(list(tmp_path.glob("run-*.md"))) == 20
    for r in results:
        if r.government:  # every formed deal must pass the referee's own checks
            p = Proposal(**{k: r.government[k] for k in ["id", "by", "round", "members", "support", "abstain", "terms"]})
            assert validate_proposal(scn, p) == []


def test_verified_only_drops_inferred_stances(scn):
    v = load_scenario(PACK, verified_only=True)
    inferred = [(a.id, i) for a in scn.actors.values() for i, s in a.stances.items() if s.status == "inferred"]
    assert inferred, "expected some inferred stances in the pack"
    aid, iid = inferred[0]
    assert v.actors[aid].stances[iid].importance == 1


def test_claude_brain_request_shape(scn, monkeypatch):
    """Check what we send to the API, with a fake client instead of the network."""
    sent = {}

    class FakeMessages:
        def create(self, **kw):
            sent.update(kw)
            empty = {"private_note": "", "messages": [], "responses": [], "walk_away": False,
                     "new_proposal": {"make_proposal": False, "members": [], "support": [], "abstain": [],
                                      "terms": [], "side_deals": "", "pitch": ""}}
            return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                                   content=[SimpleNamespace(type="text", text=json.dumps(empty))])

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: SimpleNamespace(messages=FakeMessages()))
    brain = ClaudeBrain()
    out = brain.act(scn, scn.actors["top"], {"round": 0}, None)
    assert out["walk_away"] is False
    assert sent["model"] == "claude-opus-5-5"
    assert sent["output_config"]["format"]["schema"] is ACTION_SCHEMA
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in sent
    assert "Opportunity" in sent["system"][0]["text"]


def test_haiku_has_no_fallbacks(scn, monkeypatch):
    """Haiku 5.5 has no server-side fallback, so we must not ask for it (0.2.0)."""
    sent = []

    class FakeMessages:
        def create(self, **kw):
            sent.append(kw)
            return SimpleNamespace(stop_reason="end_turn",
                                   usage=SimpleNamespace(input_tokens=5, output_tokens=2, cache_read_input_tokens=100),
                                   content=[SimpleNamespace(type="text", text=json.dumps({"scene": "x"}))])

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: SimpleNamespace(messages=FakeMessages()))
    ClaudeBrain(model="claude-haiku-5-5").scene(scn, {"round": 0}, None)
    ClaudeBrain(model="claude-opus-5-5").scene(scn, {"round": 0}, None)
    assert "extra_body" not in sent[0] and "extra_headers" not in sent[0]
    assert sent[1]["extra_body"] == {"fallbacks": "default"}


def test_cost_estimates():
    from maijarium.cost import cost_usd, estimate_usd
    assert estimate_usd("claude-haiku-5-5", 5) < 2
    assert estimate_usd("claude-opus-5-5", 20) > estimate_usd("claude-sonnet-5-5", 20) > estimate_usd("claude-haiku-5-5", 20)
    assert estimate_usd("some-other-model", 5) is None
    assert cost_usd("claude-haiku-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == 0.6


def test_results_json_for_maijel(scn, tmp_path):
    from maijarium.report import write_outputs
    results = run_many(scn, StubBrain, 3, base_seed=1)
    write_outputs(scn, results, "stub", tmp_path, {"model": "stub"})
    doc = json.loads((tmp_path / "results.json").read_text())
    assert doc["model"] == "stub" and len(doc["runs_list"]) == 3
    assert doc["labels"]["actors"] and doc["labels"]["issues"]
    assert all((tmp_path / r["transcript"]).exists() for r in doc["runs_list"])


def test_publish_results(scn, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pub", Path(__file__).parent.parent / "tools" / "publish_results.py")
    pub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pub)
    batch = tmp_path / "out"
    write_outputs(scn, run_many(scn, StubBrain, 2, base_seed=1), "stub", batch, {"model": "stub", "runs": 2,
                                                                               "started": "2026-12-16T05:00:00Z"})
    checkout = tmp_path / "results"
    assert pub.main([str(checkout), str(batch), "123", "--request", "abc"]) == 0
    idx = json.loads((checkout / "index.json").read_text())
    assert idx["batches"][0]["id"] == "123" and idx["batches"][0]["request"] == "abc"
    assert (checkout / "runs" / "123" / "run-001.md").exists()
    assert not (checkout / "runs" / "123" / "run-001.json").exists()


def test_run_stops_when_every_first_turn_fails(scn):
    class Broken(StubBrain):
        def act(self, *a, **k):
            raise RuntimeError("model declined this turn (test)")
    r = run_one(scn, Broken(), seed=1)
    assert r.rounds == 1 and r.government is None
    assert r.errors[-1].startswith("every party's first turn failed")
