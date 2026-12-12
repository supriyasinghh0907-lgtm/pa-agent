"""Cross-case pattern detection (a batch job, like an insurer's special investigations unit runs).

Looks for notes used as evidence that are near-identical across DIFFERENT
patients from the SAME prescriber. Copy-pasted clinical notes are a common
sign of fabricated documentation. Output is a lead for human investigators,
never an automatic decision.
"""
from __future__ import annotations

import re
from itertools import combinations

from .notes import load_notes


def shingles(text: str, k: int = 5) -> set[tuple]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def similarity(a: str, b: str) -> float:
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def evidence_notes(records: list[dict], fhir) -> list[dict]:
    """One row per note cited as evidence in a case."""
    rows = []
    for rec in records:
        req = rec["request"]
        cited = {e["resource"] for c in rec["decision"]["criteria"] for e in c["evidence"]
                 if e["resource"].startswith("DocumentReference/")}
        if not cited:
            continue
        for n in load_notes(fhir, req["patient_id"]):
            if n["id"] in cited:
                rows.append({"case_id": rec["case_id"], "patient_id": req["patient_id"],
                             "npi": str((req.get("prescriber") or {}).get("npi", "")),
                             "note_id": n["id"], "text": n["text"]})
    return rows


def find_templated_notes(rows: list[dict], threshold: float = 0.8, min_patients: int = 3) -> list[dict]:
    """Group near-duplicate notes per prescriber; report groups spanning min_patients+ patients."""
    by_npi: dict[str, list[dict]] = {}
    for r in rows:
        by_npi.setdefault(r["npi"], []).append(r)

    findings = []
    for npi, items in by_npi.items():
        parent = list(range(len(items)))

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in combinations(range(len(items)), 2):
            if items[i]["patient_id"] != items[j]["patient_id"] and \
                    similarity(items[i]["text"], items[j]["text"]) >= threshold:
                parent[root(i)] = root(j)
        groups: dict[int, list[dict]] = {}
        for i, it in enumerate(items):
            groups.setdefault(root(i), []).append(it)
        for g in groups.values():
            patients = sorted({it["patient_id"] for it in g})
            if len(patients) >= min_patients:
                pair_scores = [similarity(a["text"], b["text"]) for a, b in combinations(g, 2)
                               if a["patient_id"] != b["patient_id"]]
                findings.append({
                    "prescriber_npi": npi,
                    "patients": patients,
                    "case_ids": sorted({it["case_id"] for it in g}),
                    "min_similarity": round(min(pair_scores), 2),
                    "sample_text": g[0]["text"][:200],
                    "action": "Refer to special investigations; spot-check source records with the clinic",
                })
    return findings
