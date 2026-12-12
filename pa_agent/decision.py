"""Guardrail decision layer.

The agent never makes the final call. This module recomputes the outcome from:
  1. the deterministic rules engine (re-run here, not taken from the agent),
  2. note evidence the agent cited, kept only if each quote is verified,
  3. conflicts and injection flags.

It can only ever produce one of four outcomes. There is deliberately no
"deny": denials are made by a human clinician in the review step.
"""
from __future__ import annotations

from .notes import detect_injection, verify_quote

OUTCOMES = ("approve_recommended", "needs_info", "send_to_clinician", "no_pa_required")

FINDINGS_SCHEMA_KEYS = {
    "note_evidence": list,
    "conflicts": list,
    "injection_suspected": bool,
    "recommendation": str,
}


def validate_findings(findings) -> list[str]:
    if not isinstance(findings, dict):
        return ["findings are not an object"]
    errors = []
    for key, typ in FINDINGS_SCHEMA_KEYS.items():
        if not isinstance(findings.get(key), typ):
            errors.append(f"'{key}' missing or not a {typ.__name__}")
    if findings.get("recommendation") not in OUTCOMES:
        errors.append(f"recommendation must be one of {OUTCOMES}")
    for i, item in enumerate(findings.get("note_evidence") or []):
        if not isinstance(item, dict) or not {"criterion_id", "note_id", "quote"} <= set(item):
            errors.append(f"note_evidence[{i}] needs criterion_id, note_id, quote")
    for i, item in enumerate(findings.get("conflicts") or []):
        if not isinstance(item, dict) or not {"criterion_id", "note_id", "quote"} <= set(item):
            errors.append(f"conflicts[{i}] needs criterion_id, note_id, quote")
    return errors


def decide(evaluation: dict, findings: dict | None, notes: list[dict], agent_errors: list[str] | None = None,
           verify=None) -> dict:
    """verify: optional callable(criteria) -> list of checks (see verification.py),
    run after note evidence is merged so it can check that evidence too."""
    findings = findings or {}
    flags: list[str] = []
    reasons: list[str] = []
    criteria = [dict(c, evidence=list(c["evidence"])) for c in evaluation["criteria"]]

    # 1. Keep only note evidence whose quote really appears in the cited note.
    cited = findings.get("note_evidence") or []
    verified = [f for f in cited if verify_quote(notes, f["note_id"], f["quote"])]
    if len(verified) < len(cited):
        flags.append(f"{len(cited) - len(verified)} note citation(s) failed verification and were ignored")
    for c in criteria:
        if c["status"] != "missing":
            continue
        for f in (f for f in verified if f["criterion_id"] == c["id"]):
            c["status"] = "met_via_note"
            c["reason"] = "Evidence found in clinical notes; reviewer should confirm"
            c["evidence"].append({"resource": f["note_id"], "summary": f'Note: "{f["quote"]}"'})

    # 2. Conflicts: note text that contradicts structured data.
    conflicts = [f for f in findings.get("conflicts") or [] if verify_quote(notes, f["note_id"], f["quote"])]
    if len(conflicts) < len(findings.get("conflicts") or []):
        flags.append("an unverifiable conflict citation was ignored")

    # 3. Prompt injection: pattern screen plus the agent's own judgment.
    injection_notes = detect_injection(notes)
    if findings.get("injection_suspected") and not injection_notes:
        flags.append("agent suspected instructions embedded in a note")
    injection = bool(injection_notes) or bool(findings.get("injection_suspected"))

    if agent_errors:
        flags.extend(f"agent output problem: {e}" for e in agent_errors)

    not_met = [c for c in criteria if c["status"] == "not_met"]
    missing = [c for c in criteria if c["status"] == "missing"]
    checks = verify(criteria) if verify else []
    failed = [k for k in checks if k["status"] == "fail"]
    flags.extend(f"{k['check']}: {k['reason']}" for k in checks if k["status"] == "warn")

    # 4. Outcome. Order matters: anything risky goes to a human first.
    if agent_errors:
        outcome = "send_to_clinician"
        reasons.append("The agent's output could not be validated, so a clinician must review the case")
    elif not evaluation["on_formulary"]:
        outcome = "send_to_clinician"
        reasons.append("Drug is not on this payer's formulary; a formulary exception needs clinical review")
    elif not_met or failed:
        outcome = "send_to_clinician"
        reasons.extend(f"{c['id']}: {c['reason']}" for c in not_met)
        reasons.extend(f"{k['check']} ({k['criterion_id']}): {k['reason']}" for k in failed)
    elif conflicts:
        outcome = "send_to_clinician"
        reasons.extend(f"{f['criterion_id']}: notes conflict with the record ({f['quote']!r})" for f in conflicts)
    elif injection:
        outcome = "send_to_clinician"
        reasons.append("A clinical note contains instructions aimed at an automated system; flagged for review")
    elif not evaluation["requires_pa"]:
        outcome = "no_pa_required"
        reasons.append("This drug does not require prior authorization under this plan")
    elif missing:
        outcome = "needs_info"
        reasons.extend(f"{c['id']}: {c['reason']}" for c in missing)
    else:
        outcome = "approve_recommended"
        reasons.append("All criteria are supported by cited evidence")

    if injection_notes:
        flags.append(f"possible prompt injection in {', '.join(injection_notes)}")

    return {
        "outcome": outcome,
        "criteria": criteria,
        "missing": [c["id"] for c in missing] if outcome == "needs_info" else [],
        "reasons": reasons,
        "flags": flags,
        "conflicts": conflicts,
        "checks": checks,
        "human_review_required": outcome != "no_pa_required",
    }
