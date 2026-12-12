"""Batch fraud report over a set of cases (the eval set by default).

    python scripts/fraud_report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pa_agent.agent import BaselineAgent  # noqa: E402
from pa_agent.fraud import evidence_notes, find_templated_notes  # noqa: E402
from pa_agent.pipeline import ROOT, Context, process_case  # noqa: E402


def main() -> None:
    ctx = Context.default(audit_path=None)
    cases = [json.loads(l) for l in (ROOT / "evals" / "cases.jsonl").read_text().splitlines() if l.strip()]
    records = [process_case(c["request"], BaselineAgent(), ctx) for c in cases]
    findings = find_templated_notes(evidence_notes(records, ctx.fhir))
    print(f"Scanned {len(records)} cases. {len(findings)} suspicious pattern(s).")
    for f in findings:
        print(f"\n  Prescriber NPI {f['prescriber_npi']}: near-identical notes for {len(f['patients'])} patients "
              f"(similarity >= {f['min_similarity']})")
        print(f"    cases: {', '.join(f['case_ids'])}")
        print(f"    text:  {f['sample_text']!r}")
        print(f"    next:  {f['action']}")


if __name__ == "__main__":
    main()
