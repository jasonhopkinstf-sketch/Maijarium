"""Build the live/ replay files for a batch that ran before 0.3.0, from its raw run-NNN.json records
(the Actions artifact maijarium-<run id>), so Maijel can replay it turn by turn too.

    python tools/backfill_live.py <scenario-pack> <batch-folder>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maijarium.live import live_doc, seed_file, summary_of, write_atomic  # noqa: E402
from maijarium.scenario import load_scenario  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("batch")
    a = ap.parse_args(argv)
    batch = Path(a.batch)
    meta = json.loads((batch / "results.json").read_text()) if (batch / "results.json").exists() else {}
    scn = load_scenario(a.scenario, rounds=meta.get("rounds"))
    lines = []
    for p in sorted(batch.glob("run-*.json")):
        r = json.loads(p.read_text())
        doc = live_doc(scn, r["seed"], r.get("log") or [], status="done", outcome=r.get("outcome"),
                       label=r.get("label"), errors=len(r.get("errors") or []))
        write_atomic(batch / "live" / seed_file(r["seed"]), doc)
        lines.append(summary_of(doc))
    write_atomic(batch / "live" / "index.json", {
        "version": 1, "status": "done", "model": meta.get("model"), "runs": len(lines), "rounds": scn.max_rounds,
        "scenario": scn.title, "started": meta.get("started"), "updated": meta.get("started"), "seeds": lines,
        "backfilled": True,
    })
    print(f"Wrote {len(lines)} replays to {batch / 'live'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
