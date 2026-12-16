"""Command line: python -m maijarium run scenarios/nz-coalition-2026 --runs 20"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from .brains import ClaudeBrain, StubBrain
from .cost import estimate_usd, total_cost
from .engine import run_many
from .live import live_doc, seed_file, summary_of, write_atomic
from .report import write_outputs
from .scenario import load_scenario


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="maijarium", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a scenario pack several times and summarise the patterns")
    r.add_argument("scenario", help="path to a scenario pack folder")
    r.add_argument("--runs", type=int, default=20)
    r.add_argument("--rounds", type=int, default=None,
                   help="rounds per run, 2 to 20 (default: the pack's own; dates are spread over the pack's calendar)")
    r.add_argument("--seed", type=int, default=1, help="first seed; run i uses seed+i")
    r.add_argument("--stub", action="store_true", help="play the actors with simple rules instead of Claude (free)")
    r.add_argument("--model", default="claude-opus-5-5", help="model for the actors")
    r.add_argument("--referee-model", default=None, help="model for the referee's narration (default: same)")
    r.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--parallel", type=int, default=1, help="runs at once")
    r.add_argument("--verified-only", action="store_true", help="drop inferred stances and leader style")
    r.add_argument("--soft-rule-outs", action="store_true", help="let parties break their firm rule-outs")
    r.add_argument("--soft-red-lines", action="store_true", help="let parties break their red lines")
    r.add_argument("--out", default=None, help="output folder (default runs/<scenario>-<time>)")
    r.add_argument("--no-live", action="store_true", help="don't write the live/ files the Maijel page watches")
    a = ap.parse_args(argv)

    try:
        scn = load_scenario(a.scenario, verified_only=a.verified_only, rounds=a.rounds,
                            soft_rule_outs=a.soft_rule_outs, soft_red_lines=a.soft_red_lines)
    except ValueError as e:
        ap.error(str(e))
    if a.stub:
        factory, name = StubBrain, "stub"
    else:
        brains: list[ClaudeBrain] = []

        def factory():
            b = ClaudeBrain(model=a.model, referee_model=a.referee_model, effort=a.effort)
            brains.append(b)
            return b
        name = a.model
    out = Path(a.out or f"runs/{scn.id}-{time.strftime('%Y%m%d-%H%M%S')}")
    if not a.stub:
        est = estimate_usd(a.model, a.runs, scn.max_rounds)
        if est is not None:
            print(f"Estimated cost: up to about US${est:.2f} for {a.runs} runs of {scn.max_rounds} rounds on {a.model}",
                  file=sys.stderr)
    started = time.time()

    done = 0
    # 0.3.0: live/ holds one file per run, rewritten after every turn, and an index of all runs, so the Maijel page can
    # follow the talks as they happen (the Run workflow pushes the folder to GitHub every few seconds)
    live_dir = out / "live"
    lock = threading.Lock()
    lines: dict[int, dict] = {}

    def write_index(status: str = "running") -> None:
        write_atomic(live_dir / "index.json", {
            "version": 1, "status": status, "model": name, "runs": a.runs, "rounds": scn.max_rounds,
            "scenario": scn.title, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seeds": [lines.get(a.seed + i) or {"seed": a.seed + i, "status": "waiting", "round_now": 0,
                                                "rounds_total": scn.max_rounds, "closeness": 0, "track": []}
                      for i in range(a.runs)],
        })

    def live_step(seed: int, log: list) -> None:
        doc = live_doc(scn, seed, log)
        with lock:
            write_atomic(live_dir / seed_file(seed), doc)
            lines[seed] = summary_of(doc)
            write_index()

    def tick(res):
        nonlocal done
        if not a.no_live:
            doc = live_doc(scn, res.seed, res.log, status="done", outcome=res.outcome, label=res.label, errors=len(res.errors))
            with lock:
                write_atomic(live_dir / seed_file(res.seed), doc)
                lines[res.seed] = summary_of(doc)
                write_index()
        done += 1
        print(f"[{done}/{a.runs}] seed {res.seed}: {res.label} after {res.rounds} rounds", file=sys.stderr)

    if not a.no_live:
        write_index()
    results = run_many(scn, factory, a.runs, base_seed=a.seed, parallel=a.parallel, on_done=tick,
                       on_step=None if a.no_live else live_step)
    if not a.no_live:
        write_index("done")
    results.sort(key=lambda x: x.seed)
    meta: dict = {"model": name, "effort": None if a.stub else a.effort, "runs": a.runs, "rounds": scn.max_rounds,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                  "seconds": round(time.time() - started)}
    calls = 0
    if not a.stub:
        by_model: dict[str, dict[str, int]] = {}
        for b in brains:
            for m, u in b.usage_by_model.items():
                tgt = by_model.setdefault(m, {})
                for k, v in u.items():
                    tgt[k] = tgt.get(k, 0) + v
        calls = sum(b.usage["calls"] for b in brains)
        meta.update({"calls": calls, "usage": by_model, "cost_usd": total_cost(by_model)})
    write_outputs(scn, results, name, out, meta)
    print((out / "summary.md").read_text())
    if not a.stub:
        tot: dict[str, int] = {}
        for u in meta["usage"].values():
            for k, v in u.items():
                tot[k] = tot.get(k, 0) + v
        print(f"Claude calls: {calls}; tokens in {tot.get('input_tokens', 0):,}, cache writes "
              f"{tot.get('cache_creation_input_tokens', 0):,}, cache reads {tot.get('cache_read_input_tokens', 0):,}, "
              f"out {tot.get('output_tokens', 0):,}", file=sys.stderr)
        if meta["cost_usd"] is not None:
            print(f"Cost: about US${meta['cost_usd']:.2f}", file=sys.stderr)
    print(f"Transcripts and summary written to {out}/", file=sys.stderr)
    if not a.stub and calls == 0:
        errs = [e for r in results for e in r.errors][:3]
        print("No Claude call succeeded. First errors:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
