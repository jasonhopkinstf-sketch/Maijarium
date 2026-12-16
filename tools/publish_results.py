"""Copy one finished batch into a checkout of the `results` branch and rebuild index.json.

Used by .github/workflows/run.yml. Maijel's Maijarium page reads index.json for the list
and runs/<id>/results.json plus the run-NNN.md transcripts for one batch (0.2.0), and
runs/<id>/live/ to replay a batch turn by turn (0.3.0).

    python tools/publish_results.py <results-checkout> <batch-folder> <id> [--request R] [--event E]
    python tools/publish_results.py <results-checkout> --reindex      (only rebuild index.json)
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

KEEP = 200  # newest batches listed in index.json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkout")
    ap.add_argument("batch", nargs="?")
    ap.add_argument("id", nargs="?")
    ap.add_argument("--reindex", action="store_true")
    ap.add_argument("--request", default="")
    ap.add_argument("--event", default="")
    ap.add_argument("--commit", default="")
    a = ap.parse_args(argv)

    root = Path(a.checkout)
    if not a.reindex:
        if not (a.batch and a.id):
            ap.error("batch and id are needed unless --reindex")
        publish(root, a)
    reindex(root)
    return 0


def publish(root: Path, a: argparse.Namespace) -> None:
    dest = root / "runs" / a.id
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(a.batch, dest, ignore=shutil.ignore_patterns("run-*.json"))  # raw logs stay in the Actions artifact

    doc_path = dest / "results.json"
    doc = json.loads(doc_path.read_text())
    doc.update({"id": a.id, "request": a.request, "event": a.event, "commit": a.commit})
    doc_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False))


def reindex(root: Path) -> None:
    rows = []
    for p in (root / "runs").glob("*/results.json"):
        d = json.loads(p.read_text())
        s = d.get("summary", {})
        rows.append({
            "id": d.get("id", p.parent.name), "request": d.get("request", ""), "event": d.get("event", ""),
            "scenario": d.get("scenario", {}).get("title", ""), "model": d.get("model"),
            "effort": d.get("effort"), "runs": d.get("runs"), "rounds": d.get("rounds"), "started": d.get("started"),
            "live": (p.parent / "live" / "index.json").exists(),
            "seconds": d.get("seconds"), "cost_usd": d.get("cost_usd"), "outcomes": s.get("outcomes", {}),
            "errors": s.get("errors", 0),
        })
    rows.sort(key=lambda r: r.get("started") or "", reverse=True)
    (root / "index.json").write_text(json.dumps({"batches": rows[:KEEP]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
