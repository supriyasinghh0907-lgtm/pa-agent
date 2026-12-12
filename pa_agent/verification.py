"""Fraud and integrity checks that don't depend on trusting the paperwork.

1. Pharmacy claims cross-check: a step-therapy trial the record or a note
   describes should show up in the insurer's own pharmacy claims.
2. Prescriber verification: the NPI must be well formed (check digit), found
   in the registry, active, and the registry's specialty must match the form.
3. Document provenance: evidence that exists ONLY in a document the submitter
   uploaded (not one received from the medical record system) gets human review.

Each check returns {"check", "criterion_id", "status": pass|warn|fail, "reason"}.
"fail" routes the case to a clinician; "warn" is shown to the reviewer.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

TRUSTED_SOURCES = {"urn:source:ehr-interface"}
PORTAL_SOURCE = "urn:source:provider-portal-upload"


def _d(value: str) -> date:
    return date.fromisoformat(value[:10])


# --------------------------------------------------------------------- #
# 1. Pharmacy claims
# --------------------------------------------------------------------- #
class ClaimsStore:
    """The payer's own pharmacy claims (paid fills). One JSON object per line:
    {"payer_id", "patient_id", "drug", "fill_date", "days_supply"}."""

    def __init__(self, path: str | Path):
        self.claims: list[dict] = []
        p = Path(path)
        if p.exists():
            self.claims = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    def fills(self, payer_id: str, patient_id: str, drug_names: list[str], start: date, end: date) -> list[dict]:
        names = [n.lower() for n in drug_names]
        return [c for c in self.claims
                if c["payer_id"] == payer_id and c["patient_id"] == patient_id
                and any(n in c["drug"].lower() for n in names)
                and start <= _d(c["fill_date"]) <= end]


def coverage_start(fhir, request: dict) -> date | None:
    for cov in fhir.get(request["patient_id"], "Coverage"):
        payers = [p.get("identifier", {}).get("value") for p in cov.get("payor", [])]
        if request["payer_id"] in payers and cov.get("period", {}).get("start"):
            return _d(cov["period"]["start"])
    return None


def check_claims(criteria: list[dict], rules: dict | None, request: dict, fhir, claims: ClaimsStore) -> list[dict]:
    out = []
    cfg = {c["id"]: c for c in (rules or {}).get("criteria", []) or []}
    on = _d(request["request_date"])
    cov_start = coverage_start(fhir, request)
    for c in criteria:
        spec = cfg.get(c["id"], {})
        if spec.get("type") != "tried_and_failed" or c["status"] not in ("met", "met_via_note"):
            continue
        if cov_start is None:
            out.append({"check": "pharmacy_claims", "criterion_id": c["id"], "status": "warn",
                        "reason": "No coverage start date; pharmacy claims could not be checked"})
            continue
        fills = claims.fills(request["payer_id"], request["patient_id"], spec["drugs"], cov_start, on)
        days = sum(f["days_supply"] for f in fills)
        if days >= spec["min_days"]:
            out.append({"check": "pharmacy_claims", "criterion_id": c["id"], "status": "pass",
                        "reason": f"{len(fills)} paid fill(s) covering {days} days confirm the trial"})
            continue
        # Did the trial (per the structured record) start before this coverage began?
        trial_starts = [_d(ms["effectivePeriod"]["start"]) for ms in fhir.get(request["patient_id"], "MedicationStatement")
                        if ms.get("effectivePeriod", {}).get("start")
                        and any(n.lower() in ms.get("medicationCodeableConcept", {}).get("text", "").lower()
                                for n in spec["drugs"])]
        if trial_starts and min(trial_starts) < cov_start:
            out.append({"check": "pharmacy_claims", "criterion_id": c["id"], "status": "warn",
                        "reason": f"Trial began before coverage started ({cov_start}); claims show only {days} days"})
        else:
            out.append({"check": "pharmacy_claims", "criterion_id": c["id"], "status": "fail",
                        "reason": f"Pharmacy claims show {days} days of {'/'.join(spec['drugs'])} since {cov_start}; "
                                  f"policy needs {spec['min_days']}. The documented trial is not confirmed by fills"})
    return out


def claims_report(rules: dict | None, request: dict, fhir, claims: ClaimsStore) -> dict:
    """Agent-facing view of the pharmacy-claims check: for each step-therapy criterion, the paid fills
    since coverage start, total days supplied, days required, and the same verdict check_claims gives."""
    cov_start = coverage_start(fhir, request)
    on = _d(request["request_date"])
    out = []
    for c in (rules or {}).get("criteria", []) or []:
        if c.get("type") != "tried_and_failed":
            continue
        fills = claims.fills(request["payer_id"], request["patient_id"], c["drugs"], cov_start, on) if cov_start else []
        days = sum(f["days_supply"] for f in fills)
        verdict = check_claims([{"id": c["id"], "status": "met"}], rules, request, fhir, claims)
        out.append({"criterion_id": c["id"], "drugs": c["drugs"], "coverage_start": str(cov_start) if cov_start else None,
                    "paid_fills": [{"drug": f["drug"], "fill_date": f["fill_date"], "days_supply": f["days_supply"]} for f in fills],
                    "total_days_supplied": days, "days_required": c["min_days"],
                    "claims_confirm_trial": days >= c["min_days"],
                    "verdict": verdict[0]["status"] if verdict else None,
                    "reason": verdict[0]["reason"] if verdict else None})
    return {"step_therapy_criteria": out,
            "note": "No step-therapy criteria apply to this drug" if not out else
                    "Only fills paid by this insurer since coverage start count"}


# --------------------------------------------------------------------- #
# 2. Prescriber (NPI)
# --------------------------------------------------------------------- #
def _luhn_check_digit(payload: str) -> int:
    total = 0
    for i, ch in enumerate(reversed(payload)):
        n = int(ch)
        if i % 2 == 0:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return (10 - total % 10) % 10


def npi_is_valid(npi: str) -> bool:
    """NPI check digit: Luhn algorithm over the prefix 80840 + the first 9 digits."""
    return len(npi) == 10 and npi.isdigit() and _luhn_check_digit("80840" + npi[:9]) == int(npi[9])


def make_npi(first9: str) -> str:
    return first9 + str(_luhn_check_digit("80840" + first9))


class NpiRegistry:
    """Local copy of provider data, shaped like the public NPPES registry.
    In production, query https://npiregistry.cms.hhs.gov/api/ instead."""

    def __init__(self, path: str | Path):
        p = Path(path)
        self.providers: dict[str, dict] = json.loads(p.read_text()) if p.exists() else {}

    def lookup(self, npi: str) -> dict | None:
        return self.providers.get(npi)


def check_prescriber(request: dict, registry: NpiRegistry) -> dict:
    pres = request.get("prescriber") or {}
    npi = str(pres.get("npi") or "")
    form_spec = (pres.get("specialty") or "").strip().lower()
    result = {"check": "prescriber_npi", "criterion_id": "prescriber"}
    if not npi_is_valid(npi):
        return {**result, "status": "fail", "reason": f"NPI '{npi}' is not a valid NPI (failed check digit)"}
    entry = registry.lookup(npi)
    if entry is None:
        return {**result, "status": "fail", "reason": f"NPI {npi} not found in the provider registry"}
    if entry.get("status") != "active":
        return {**result, "status": "fail", "reason": f"NPI {npi} is {entry.get('status', 'not active')} in the registry"}
    reg_spec = entry.get("specialty", "").lower()
    if form_spec and reg_spec and form_spec != reg_spec:
        return {**result, "status": "fail",
                "reason": f"Form lists specialty '{form_spec}' but the registry lists '{reg_spec}' for NPI {npi}"}
    return {**result, "status": "pass", "reason": f"NPI {npi} active; registry specialty '{reg_spec}'",
            "registry_specialty": reg_spec}


def prescriber_report(request: dict, registry: NpiRegistry) -> dict:
    """Agent-facing view of check_prescriber: check-digit result, registry entry, active status, specialty match."""
    pres = request.get("prescriber") or {}
    npi = str(pres.get("npi") or "")
    entry = registry.lookup(npi) if npi_is_valid(npi) else None
    form_spec = (pres.get("specialty") or "").strip().lower()
    reg_spec = (entry or {}).get("specialty", "").lower()
    verdict = check_prescriber(request, registry)
    return {"npi": npi, "check_digit_valid": npi_is_valid(npi), "registry_entry": entry,
            "active": bool(entry) and entry.get("status") == "active",
            "form_specialty": form_spec or None, "registry_specialty": reg_spec or None,
            "specialty_matches_form": bool(entry) and (not form_spec or not reg_spec or form_spec == reg_spec),
            "verdict": verdict["status"], "reason": verdict["reason"]}


# --------------------------------------------------------------------- #
# 3. Document provenance
# --------------------------------------------------------------------- #
def check_provenance(criteria: list[dict], notes: list[dict], request: dict) -> list[dict]:
    by_id = {n["id"]: n for n in notes}
    on = _d(request["request_date"])
    out = []
    for c in criteria:
        if c["status"] != "met_via_note":
            continue
        cited = [by_id[e["resource"]] for e in c["evidence"] if e["resource"] in by_id]
        if cited and all(n.get("source") not in TRUSTED_SOURCES for n in cited):
            late = [n for n in cited if n["date"] and _d(n["date"]) >= on]
            when = " on or after the request date" if late else ""
            out.append({"check": "document_provenance", "criterion_id": c["id"], "status": "fail",
                        "reason": f"Only evidence is a document uploaded by the submitter{when}, "
                                  f"not received from the medical record system"})
        elif cited:
            out.append({"check": "document_provenance", "criterion_id": c["id"], "status": "pass",
                        "reason": "Evidence came from the medical record system"})
    return out


def make_verifier(request: dict, ctx, notes: list[dict]):
    """Bundle all per-case checks into the callback decision.decide() expects."""
    def verify(criteria: list[dict]) -> list[dict]:
        rules = ctx.engine.drug_rules(request["payer_id"], request["drug"])
        checks = [check_prescriber(request, ctx.npi_registry)]
        checks += check_claims(criteria, rules, request, ctx.fhir, ctx.claims)
        checks += check_provenance(criteria, notes, request)
        return checks
    return verify
