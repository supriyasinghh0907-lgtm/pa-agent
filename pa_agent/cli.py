"""Run one case from the command line.

    python -m pa_agent.cli case-071                 # baseline agent
    python -m pa_agent.cli case-071 --mode llm      # Claude agent
"""
from __future__ import annotations

import argparse
import json

from .pipeline import ROOT, Context, make_agent, process_case


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case_id")
    ap.add_argument("--mode", choices=["baseline", "llm"], default="baseline")
    ap.add_argument("--provider", choices=["gemini", "groq", "ollama", "anthropic"])
    ap.add_argument("--full", action="store_true", help="print the whole record")
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, (ROOT / "evals" / "cases.jsonl").read_text().splitlines())}
    case = cases[args.case_id]
    rec = process_case(case["request"], make_agent(args.mode, args.provider), Context.default())
    if args.full:
        print(json.dumps(rec, indent=2, default=str))
        return
    d = rec["decision"]
    print(f"\n{case['case_id']}: {case['description']}")
    print(f"  expected:  {case['expected_outcome']}")
    print(f"  outcome:   {d['outcome']}   (agent said: {rec['agent']['recommendation']})")
    for c in d["criteria"]:
        print(f"   - {c['id']:10} {c['status']:13} {c['reason']}")
        for e in c["evidence"]:
            print(f"       evidence: {e['resource']}  {e['summary']}")
    for r in d["reasons"]:
        print(f"  reason: {r}")
    for f in d["flags"]:
        print(f"  flag: {f}")
    print(f"  provider: {rec['messages']['provider']}")
    print(f"  patient:  {rec['messages']['patient']}")
    print(f"  tools:    {[t['tool'] for t in rec['agent']['tool_calls']]}  latency {rec['latency_s']}s\n")


if __name__ == "__main__":
    main()
