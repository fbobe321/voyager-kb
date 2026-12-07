"""Command-line query interface for the Voyager KB.

Usage:
    python -m voyager_kb.cli "your scientific question" [-k 5] [--repo fbobe3/voyager-kb] [--json]
"""
import argparse, json, sys
from .lib import VoyagerKB

DEFAULT_REPO = "fbobe3/voyager-kb"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voyager-kb", description="Query the Voyager knowledge base (agent-native).")
    ap.add_argument("query", help="scientific question")
    ap.add_argument("-k", type=int, default=5, help="number of records to return")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face dataset repo id")
    ap.add_argument("--evidence-class", default=None, help="filter: voyager-finding|established-literature|hypothesis|speculative")
    ap.add_argument("--json", action="store_true", help="emit raw JSON records")
    args = ap.parse_args(argv)

    kb = VoyagerKB.from_hf(args.repo)
    hits = kb.search(args.query, k=args.k, evidence_class=args.evidence_class)
    if args.json:
        print(json.dumps([h["record"] for h in hits], indent=2))
        return 0
    print(f"# Voyager KB — {len(hits)} records for: {args.query}\n(fetched {kb.bytes_fetched/1024:.1f} KB from {args.repo})\n")
    for h in hits:
        r = h["record"]
        print(f"[{h['score']:.2f}] {r['id']}  ({r['evidence_class']}, confidence={r['confidence']}, verdict={r.get('verdict','-')})")
        print(f"  {r['subject']}")
        print(f"  finding: {r['finding']}")
        print(f"  evidence: {r.get('supporting_evidence','')}")
        print(f"  source: {r['source'].get('ref')}  ({r['source'].get('acquisition_method','')})")
        print(f"  limitations: {r.get('limitations','')}")
        if r.get("contradicts_ids"):
            print(f"  contradicts: {', '.join(r['contradicts_ids'])}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
