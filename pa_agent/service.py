"""Case workflow with role-based access. Framework-agnostic so it's easy to test."""
from __future__ import annotations

import hashlib
import os
import threading
from datetime import datetime, timezone

from .fraud import evidence_notes, find_templated_notes
from .pipeline import Context, process_case

ROLES = {"submitter", "reviewer", "patient", "admin"}

# Random audits: a second reviewer re-checks a sample of approvals.
AUDIT_BASE_RATE = float(os.environ.get("AUDIT_BASE_RATE", "0.10"))
AUDIT_HIGH_RISK_RATE = float(os.environ.get("AUDIT_HIGH_RISK_RATE", "0.50"))
AUDIT_SALT = os.environ.get("AUDIT_SALT", "change-me")  # secret, so submitters can't predict selection


def audit_risk(rec: dict) -> list[str]:
    reasons = []
    if any(c["status"] == "met_via_note" for c in rec["decision"]["criteria"]):
        reasons.append("approval relied on evidence from clinical notes")
    if rec["decision"]["flags"]:
        reasons.append("case had flags")
    if rec["decision"]["outcome"] != "approve_recommended":
        reasons.append("reviewer approved against the agent's recommendation")
    return reasons


def selected_for_audit(case_id: str, rate: float) -> bool:
    """Deterministic (reproducible for auditors) but unpredictable without the salt."""
    h = int(hashlib.sha256(f"{AUDIT_SALT}:{case_id}".encode()).hexdigest(), 16)
    return (h % 10_000) / 10_000 < rate


class AccessDenied(PermissionError):
    pass


class CaseService:
    def __init__(self, ctx: Context, agent):
        self.ctx, self.agent = ctx, agent
        self.cases: dict[str, dict] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _require(role: str, *allowed: str) -> None:
        if role not in ROLES:
            raise AccessDenied(f"Unknown role '{role}'")
        if role not in allowed:
            raise AccessDenied(f"Role '{role}' cannot do this")

    def submit(self, request: dict, role: str, user: str) -> dict:
        self._require(role, "submitter", "admin")
        self.ctx.audit.log(user, "submit", request.get("case_id"), role=role)
        record = process_case(request, self.agent, self.ctx)
        with self._lock:
            self.cases[record["case_id"]] = record
        return self.view(record["case_id"], role, user)

    def view(self, case_id: str, role: str, user: str) -> dict:
        self._require(role, *ROLES)
        rec = self.cases.get(case_id)
        if rec is None:
            raise KeyError(case_id)
        self.ctx.audit.log(user, "view", case_id, role=role)
        d = rec["decision"]
        base = {"case_id": case_id, "status": rec["status"], "drug": rec["request"]["drug"]}
        if role == "patient":  # plain-language status only
            return {**base, "message": rec["messages"]["patient"]}
        if role == "submitter":  # what the provider office needs to act on
            return {**base, "outcome": d["outcome"], "missing": d["missing"],
                    "message": rec["messages"]["provider"], "human_decision": rec["human_decision"]}
        return {**rec, "audit_trail": self.ctx.audit.for_case(case_id) if role == "admin" else None}

    def queue(self, role: str, user: str) -> list[dict]:
        self._require(role, "reviewer", "admin")
        urgency = {"expedited": 0, "standard": 1}
        items = [r for r in self.cases.values() if r["status"] == "awaiting_review"]
        items.sort(key=lambda r: (urgency.get(r["request"].get("urgency"), 1), r["case_id"]))
        return [{"case_id": r["case_id"], "drug": r["request"]["drug"], "urgency": r["request"].get("urgency"),
                 "recommendation": r["decision"]["outcome"], "flags": r["decision"]["flags"]} for r in items]

    def decide(self, case_id: str, role: str, user: str, decision: str, rationale: str = "") -> dict:
        """The only place a case is approved or denied, and only by a reviewer."""
        self._require(role, "reviewer")
        if decision not in ("approve", "deny", "request_info"):
            raise ValueError("decision must be approve, deny, or request_info")
        if decision == "deny" and len(rationale.strip()) < 20:
            raise ValueError("A denial needs a written clinical rationale (at least 20 characters)")
        rec = self.cases[case_id]
        if rec["status"] != "awaiting_review":
            raise ValueError(f"Case is {rec['status']}, not awaiting review")
        rec["human_decision"] = {"decision": decision, "reviewer": user, "rationale": rationale,
                                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "agreed_with_agent": {"approve": "approve_recommended",
                                                       "request_info": "needs_info"}.get(decision) == rec["decision"]["outcome"]}
        rec["status"] = {"approve": "approved", "deny": "denied", "request_info": "pending_info"}[decision]
        if decision == "approve":
            risk = audit_risk(rec)
            rate = AUDIT_HIGH_RISK_RATE if risk else AUDIT_BASE_RATE
            chosen = selected_for_audit(case_id, rate)
            rec["audit"] = {"selected": chosen, "rate": rate, "risk_reasons": risk,
                            "status": "pending" if chosen else "not_selected"}
            if chosen:
                self.ctx.audit.log("system", "selected_for_audit", case_id, rate=rate, risk=risk)
        rec["messages"]["patient"] = {
            "approved": "Your plan approved your medication. Your pharmacy can fill it now.",
            "denied": "Your plan did not approve this medication. You'll get a letter explaining why and how to appeal. Your doctor can suggest other options.",
            "pending_info": rec["messages"]["patient"],
        }[rec["status"]]
        self.ctx.audit.log(user, f"human_decision:{decision}", case_id, role=role, rationale=rationale)
        return self.view(case_id, role, user)

    # ---- random audits -------------------------------------------------- #
    def audit_queue(self, role: str, user: str) -> list[dict]:
        self._require(role, "reviewer", "admin")
        return [{"case_id": r["case_id"], "drug": r["request"]["drug"],
                 "original_reviewer": r["human_decision"]["reviewer"], "risk_reasons": r["audit"]["risk_reasons"]}
                for r in self.cases.values() if r.get("audit", {}).get("status") == "pending"
                and r["human_decision"]["reviewer"] != user]

    def audit_review(self, case_id: str, role: str, user: str, agree: bool, notes: str = "") -> dict:
        self._require(role, "reviewer")
        rec = self.cases[case_id]
        if rec.get("audit", {}).get("status") != "pending":
            raise ValueError("Case is not awaiting audit")
        if rec["human_decision"]["reviewer"] == user:
            raise AccessDenied("An audit must be done by a different reviewer than the original")
        if not agree and len(notes.strip()) < 20:
            raise ValueError("A disagreement needs written notes (at least 20 characters)")
        rec["audit"].update(status="agreed" if agree else "disagreed", auditor=user, notes=notes,
                            at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        if not agree:
            rec["status"] = "reopened"  # goes back for clinical review; patient isn't told until resolved
        self.ctx.audit.log(user, "audit_review", case_id, agree=agree, notes=notes)
        return rec["audit"]

    def audit_stats(self, role: str, user: str) -> dict:
        self._require(role, "admin")
        audits = [r["audit"] for r in self.cases.values() if r.get("audit")]
        done = [a for a in audits if a["status"] in ("agreed", "disagreed")]
        disagreed = sum(a["status"] == "disagreed" for a in done)
        return {"approvals": len(audits), "selected": sum(a["selected"] for a in audits),
                "completed": len(done), "disagreements": disagreed,
                "disagreement_rate": round(disagreed / len(done), 3) if done else None}

    # ---- pattern detection ---------------------------------------------- #
    def fraud_report(self, role: str, user: str) -> list[dict]:
        self._require(role, "admin")
        self.ctx.audit.log(user, "fraud_report", None)
        return find_templated_notes(evidence_notes(list(self.cases.values()), self.ctx.fhir))
