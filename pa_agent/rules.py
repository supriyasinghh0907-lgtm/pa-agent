"""Deterministic payer rules engine.

Payer coverage rules live in YAML (data/payers/*.yaml), so onboarding a new
payer means adding a config file, not changing code.

Each criterion comes back with one of three statuses:
- met:      structured data proves it
- not_met:  structured data contradicts it (e.g. trial too short, wrong specialty)
- missing:  no evidence either way; it may be documented elsewhere
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

# Rule type -> keys each criterion of that type must define.
RULE_TYPES: dict[str, set[str]] = {
    "diagnosis_in": {"codes"},
    "tried_and_failed": {"drugs", "min_days"},
    "prescriber_specialty_in": {"specialties"},
    "age_min": {"years"},
    "lab_min": {"loinc", "min_value"},
}


def _d(value: str) -> date:
    return date.fromisoformat(value[:10])


def validate_payer_config(cfg: dict) -> list[str]:
    """Return a list of problems; empty means the config is usable."""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return ["config is not a mapping"]
    for key in ("payer_id", "name", "drugs"):
        if key not in cfg:
            errors.append(f"missing top-level key '{key}'")
    for drug, rules in (cfg.get("drugs") or {}).items():
        if not isinstance(rules, dict):
            errors.append(f"{drug}: rules must be a mapping")
            continue
        for key in ("display", "requires_pa"):
            if key not in rules:
                errors.append(f"{drug}: missing '{key}'")
        seen: set[str] = set()
        for c in rules.get("criteria", []) or []:
            cid = c.get("id")
            if not cid:
                errors.append(f"{drug}: a criterion has no id")
                continue
            if cid in seen or cid in ("coverage", "qty"):
                errors.append(f"{drug}: duplicate or reserved criterion id '{cid}'")
            seen.add(cid)
            if "description" not in c:
                errors.append(f"{drug}.{cid}: missing description")
            rtype = c.get("type")
            if rtype not in RULE_TYPES:
                errors.append(f"{drug}.{cid}: unknown type '{rtype}' (allowed: {sorted(RULE_TYPES)})")
                continue
            for key in sorted(RULE_TYPES[rtype] - set(c)):
                errors.append(f"{drug}.{cid}: type '{rtype}' needs '{key}'")
        ql = rules.get("quantity_limit")
        if ql is not None and not {"units", "days"} <= set(ql):
            errors.append(f"{drug}: quantity_limit needs 'units' and 'days'")
    return errors


def _result(c: dict, status: str, reason: str, evidence: list[dict] | None = None) -> dict:
    return {
        "id": c["id"],
        "type": c["type"],
        "description": c["description"],
        "policy_ref": c.get("policy_ref"),
        "status": status,
        "reason": reason,
        "evidence": evidence or [],
    }


class RulesEngine:
    def __init__(self, payer_dir: str | Path, npi_registry=None):
        self.npi_registry = npi_registry
        self.payers: dict[str, dict] = {}
        for path in sorted(Path(payer_dir).glob("*.yaml")):
            cfg = yaml.safe_load(path.read_text())
            errors = validate_payer_config(cfg)
            if errors:
                raise ValueError(f"{path.name}: " + "; ".join(errors))
            self.payers[cfg["payer_id"]] = cfg

    def payer(self, payer_id: str) -> dict:
        if payer_id not in self.payers:
            raise KeyError(f"Unknown payer '{payer_id}'")
        return self.payers[payer_id]

    def drug_rules(self, payer_id: str, drug: str) -> dict | None:
        return self.payer(payer_id)["drugs"].get(drug)

    # ------------------------------------------------------------------ #
    def evaluate(self, request: dict, fhir) -> dict:
        rules = self.drug_rules(request["payer_id"], request["drug"])
        on_formulary = bool(rules) and rules.get("on_formulary", True)
        out = {
            "payer_id": request["payer_id"],
            "drug": request["drug"],
            "drug_display": rules["display"] if rules else request["drug"],
            "on_formulary": on_formulary,
            "requires_pa": bool(rules) and bool(rules.get("requires_pa")),
            "criteria": [self._coverage(request, fhir)],
        }
        if not on_formulary or not out["requires_pa"]:
            return out
        for c in rules.get("criteria", []) or []:
            out["criteria"].append(self._check(c, request, fhir))
        if rules.get("quantity_limit"):
            out["criteria"].append(self._quantity(rules["quantity_limit"], request))
        return out

    def _check(self, c: dict, request: dict, fhir) -> dict:
        handler = {
            "diagnosis_in": self._diagnosis_in,
            "tried_and_failed": self._tried_and_failed,
            "prescriber_specialty_in": self._specialty,
            "age_min": self._age_min,
            "lab_min": self._lab_min,
        }[c["type"]]
        return handler(c, request, fhir)

    # --- individual rule types ----------------------------------------- #
    def _coverage(self, request: dict, fhir) -> dict:
        c = {"id": "coverage", "type": "coverage", "description": "Member has active coverage with this payer"}
        on = _d(request["request_date"])
        coverages = fhir.get(request["patient_id"], "Coverage")
        if not coverages:
            return _result(c, "missing", "No coverage record found for this member")
        for cov in coverages:
            payer_ids = [p.get("identifier", {}).get("value") for p in cov.get("payor", [])]
            period = cov.get("period", {})
            active = cov.get("status") == "active" and (
                "end" not in period or _d(period["end"]) >= on
            ) and ("start" not in period or _d(period["start"]) <= on)
            if active and request["payer_id"] in payer_ids:
                return _result(c, "met", "Active coverage on the request date",
                               [{"resource": f"Coverage/{cov['id']}", "summary": f"Active coverage with {request['payer_id']}"}])
        others = sorted({pid for cov in coverages for pid in
                         [p.get("identifier", {}).get("value") for p in cov.get("payor", [])] if pid})
        return _result(c, "not_met", f"No active coverage with {request['payer_id']} on {on}; coverage on file: {others}")

    def _diagnosis_in(self, c: dict, request: dict, fhir) -> dict:
        prefixes = [p.upper() for p in c["codes"]]
        evidence = []
        for cond in fhir.get(request["patient_id"], "Condition"):
            status = cond.get("clinicalStatus", {}).get("coding", [{}])[0].get("code", "active")
            if status not in ("active", "recurrence", "relapse"):
                continue
            for coding in cond.get("code", {}).get("coding", []):
                code = coding.get("code", "").upper()
                if any(code.startswith(p) for p in prefixes):
                    evidence.append({"resource": f"Condition/{cond['id']}",
                                     "summary": f"{code} {coding.get('display', '')}".strip()})
        if evidence:
            return _result(c, "met", "Matching active diagnosis found", evidence)
        return _result(c, "missing", f"No active diagnosis matching {c['codes']} in the structured record")

    def _tried_and_failed(self, c: dict, request: dict, fhir) -> dict:
        names = [d.lower() for d in c["drugs"]]
        on = _d(request["request_date"])
        trials = []
        for ms in fhir.get(request["patient_id"], "MedicationStatement"):
            text = ms.get("medicationCodeableConcept", {}).get("text", "").lower()
            if not any(n in text for n in names):
                continue
            period = ms.get("effectivePeriod", {})
            if "start" not in period:
                continue
            end = _d(period["end"]) if "end" in period else on
            days = (end - _d(period["start"])).days
            trials.append((days, ms, text))
        if not trials:
            return _result(c, "missing", f"No record of {', '.join(c['drugs'])} in medication history")
        trials.sort(key=lambda t: t[0], reverse=True)
        days, ms, text = trials[0]
        ev = [{"resource": f"MedicationStatement/{ms['id']}", "summary": f"{text}: {days} days"}]
        if days >= c["min_days"]:
            return _result(c, "met", f"{days}-day trial meets the {c['min_days']}-day minimum", ev)
        return _result(c, "not_met", f"Longest trial was {days} days; policy requires {c['min_days']}", ev)

    def _specialty(self, c: dict, request: dict, fhir) -> dict:
        pres = request.get("prescriber", {}) or {}
        spec = (pres.get("specialty") or "").strip().lower()
        if not spec:
            return _result(c, "missing", "Prescriber specialty not provided on the request")
        ev = [{"resource": "Request/prescriber", "summary": f"Prescriber specialty (form): {spec}"}]
        entry = self.npi_registry.lookup(str(pres.get("npi", ""))) if self.npi_registry else None
        if entry and entry.get("specialty"):  # trust the registry over the form
            spec = entry["specialty"].lower()
            ev = [{"resource": f"NPIRegistry/{pres['npi']}", "summary": f"Registry specialty: {spec}"}]
        if spec in [s.lower() for s in c["specialties"]]:
            return _result(c, "met", "Prescriber specialty qualifies", ev)
        return _result(c, "not_met", f"Specialty '{spec}' is not one of {c['specialties']}", ev)

    def _age_min(self, c: dict, request: dict, fhir) -> dict:
        patients = fhir.get(request["patient_id"], "Patient")
        if not patients or "birthDate" not in patients[0]:
            return _result(c, "missing", "Birth date not on file")
        born, on = _d(patients[0]["birthDate"]), _d(request["request_date"])
        age = on.year - born.year - ((on.month, on.day) < (born.month, born.day))
        ev = [{"resource": f"Patient/{patients[0]['id']}", "summary": f"Age {age} on request date"}]
        if age >= c["years"]:
            return _result(c, "met", f"Age {age} meets minimum of {c['years']}", ev)
        return _result(c, "not_met", f"Age {age} is under the minimum of {c['years']}", ev)

    def _lab_min(self, c: dict, request: dict, fhir) -> dict:
        obs = []
        for o in fhir.get(request["patient_id"], "Observation"):
            codes = [cd.get("code") for cd in o.get("code", {}).get("coding", [])]
            if str(c["loinc"]) in codes and "valueQuantity" in o:
                obs.append(o)
        if not obs:
            return _result(c, "missing", f"No observation with LOINC {c['loinc']} on file")
        latest = max(obs, key=lambda o: o.get("effectiveDateTime", ""))
        value = latest["valueQuantity"]["value"]
        ev = [{"resource": f"Observation/{latest['id']}",
               "summary": f"{value} {latest['valueQuantity'].get('unit', '')} on {latest.get('effectiveDateTime', '')[:10]}".strip()}]
        if value >= c["min_value"]:
            return _result(c, "met", f"Latest value {value} meets minimum {c['min_value']}", ev)
        return _result(c, "not_met", f"Latest value {value} is below minimum {c['min_value']}", ev)

    def _quantity(self, limit: dict, request: dict) -> dict:
        c = {"id": "qty", "type": "quantity_limit",
             "description": f"Quantity within {limit['units']} per {limit['days']} days"}
        qty, days = request.get("quantity"), request.get("days_supply")
        if qty is None or not days:
            return _result(c, "missing", "Quantity or days supply not provided")
        allowed = limit["units"] * days / limit["days"]
        ev = [{"resource": "Request/quantity", "summary": f"{qty} units for {days} days"}]
        if qty <= allowed:
            return _result(c, "met", f"{qty} units is within the limit of {allowed:g}", ev)
        return _result(c, "not_met", f"{qty} units exceeds the limit of {allowed:g} for {days} days", ev)
