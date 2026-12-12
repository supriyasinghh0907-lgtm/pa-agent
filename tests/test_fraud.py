"""Tests for the fraud and integrity checks."""
from __future__ import annotations

import json
import unittest

from pa_agent.agent import BaselineAgent
from pa_agent.fraud import evidence_notes, find_templated_notes, similarity
from pa_agent.pipeline import ROOT, Context, process_case
from pa_agent.service import AccessDenied, CaseService, selected_for_audit
from pa_agent.verification import NpiRegistry, check_prescriber, make_npi, npi_is_valid

CASES = [json.loads(l) for l in (ROOT / "evals" / "cases.jsonl").read_text().splitlines()]


def run(description_part: str) -> dict:
    case = next(c for c in CASES if description_part in c["description"])
    return process_case(case["request"], BaselineAgent(), Context.default(audit_path=None))


def check(rec: dict, name: str) -> list[dict]:
    return [k for k in rec["decision"]["checks"] if k["check"] == name]


class ClaimsTests(unittest.TestCase):
    def test_forged_note_without_fills_is_caught(self):
        rec = run("no pharmacy fills (same prescriber")
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")
        self.assertEqual(check(rec, "pharmacy_claims")[0]["status"], "fail")

    def test_real_trial_is_confirmed(self):
        rec = run("Adalimumab, commercial: all criteria")
        self.assertEqual(check(rec, "pharmacy_claims")[0]["status"], "pass")
        self.assertEqual(rec["decision"]["outcome"], "approve_recommended")


class NpiTests(unittest.TestCase):
    def test_check_digit(self):
        self.assertTrue(npi_is_valid("1234567893"))  # CMS's published example NPI
        self.assertFalse(npi_is_valid("1234567890"))
        self.assertTrue(npi_is_valid(make_npi("123456789")))

    def test_registry_rules(self):
        npi = make_npi("150000000")
        reg = NpiRegistry("/nonexistent")
        reg.providers = {npi: {"specialty": "rheumatology", "status": "active"}}
        ok = {"prescriber": {"npi": npi, "specialty": "rheumatology"}}
        self.assertEqual(check_prescriber(ok, reg)["status"], "pass")
        liar = {"prescriber": {"npi": npi, "specialty": "dermatology"}}
        self.assertEqual(check_prescriber(liar, reg)["status"], "fail")
        unknown = {"prescriber": {"npi": make_npi("150000001"), "specialty": "rheumatology"}}
        self.assertEqual(check_prescriber(unknown, reg)["status"], "fail")

    def test_deactivated_npi_case(self):
        self.assertEqual(run("NPI deactivated")["decision"]["outcome"], "send_to_clinician")


class ProvenanceTests(unittest.TestCase):
    def test_submitter_upload_alone_gets_human_review(self):
        rec = run("submitter upload dated after")
        self.assertEqual(check(rec, "document_provenance")[0]["status"], "fail")
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")

    def test_ehr_note_evidence_passes(self):
        rec = run("Wegovy: BMI documented only in notes")
        self.assertEqual(check(rec, "document_provenance")[0]["status"], "pass")
        self.assertEqual(rec["decision"]["outcome"], "approve_recommended")


class PatternTests(unittest.TestCase):
    def test_similarity(self):
        a = "Patient completed 6 months of methotrexate 15 mg weekly with inadequate response."
        self.assertEqual(similarity(a, a), 1.0)
        self.assertLess(similarity(a, "Annual wellness visit. Immunizations up to date."), 0.1)

    def test_finds_copy_paste_ring_only(self):
        ctx = Context.default(audit_path=None)
        records = [process_case(c["request"], BaselineAgent(), ctx) for c in CASES]
        found = find_templated_notes(evidence_notes(records, ctx.fhir))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["case_ids"], ["case-101", "case-102", "case-103"])

    def test_same_patient_repeats_are_not_flagged(self):
        rows = [{"case_id": f"c{i}", "patient_id": "p1", "npi": "1", "note_id": f"n{i}",
                 "text": "identical note text about methotrexate trial for six months"} for i in range(5)]
        self.assertEqual(find_templated_notes(rows), [])


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.svc = CaseService(Context.default(audit_path=None), BaselineAgent())

    def _approve(self, description_part: str, reviewer: str = "rn-1") -> str:
        case = next(c for c in CASES if description_part in c["description"])
        self.svc.submit(case["request"], "submitter", "office")
        self.svc.decide(case["case_id"], "reviewer", reviewer, "approve")
        return case["case_id"]

    def test_note_based_approval_is_high_risk(self):
        cid = self._approve("abbreviation (MTX)")
        audit = self.svc.cases[cid]["audit"]
        self.assertEqual(audit["rate"], 0.5)
        self.assertTrue(audit["risk_reasons"])

    def test_selection_rate_is_roughly_right(self):
        picked = sum(selected_for_audit(f"case-{i}", 0.10) for i in range(5000))
        self.assertTrue(400 < picked < 600, picked)

    def test_auditor_must_be_someone_else(self):
        cid = self._approve("Adalimumab, commercial: all criteria")
        self.svc.cases[cid]["audit"]["status"] = "pending"  # force selection for the test
        with self.assertRaises(AccessDenied):
            self.svc.audit_review(cid, "reviewer", "rn-1", agree=True)
        with self.assertRaises(ValueError):
            self.svc.audit_review(cid, "reviewer", "rn-2", agree=False, notes="no")
        self.svc.audit_review(cid, "reviewer", "rn-2", agree=False,
                              notes="Diagnosis code does not match the chart narrative.")
        self.assertEqual(self.svc.cases[cid]["status"], "reopened")
        self.assertEqual(self.svc.audit_stats("admin", "a")["disagreement_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
