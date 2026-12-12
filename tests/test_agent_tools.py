"""Tests for the claims/prescriber tools, malformed-tool-call retry, and agent-only metrics (simulated clients)."""
from __future__ import annotations

import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evals.run_evals import score
from pa_agent.agent import SYSTEM_PROMPT, TOOLS, ToolBox
from pa_agent.pipeline import ROOT, Context, process_case
from pa_agent.providers import OpenAICompatAgent, openai_tools
from tests.test_providers import FakeMessage, FakeOpenAI

CASES = {c["case_id"]: c for c in map(json.loads, (ROOT / "evals" / "cases.jsonl").read_text().splitlines())}


class RecordingAudit:
    def __init__(self):
        self.events = []

    def log(self, actor, action, case_id, **kw):
        self.events.append((actor, action, case_id))


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.ctx = Context.default(audit_path=None)
        self.ctx.audit = RecordingAudit()

    def box(self, case_id, request=None):
        return ToolBox(request or CASES[case_id]["request"], self.ctx, case_id)

    def test_tools_are_registered_for_all_providers(self):
        names = {t["name"] for t in TOOLS}
        self.assertTrue({"check_pharmacy_claims", "verify_prescriber"} <= names)
        self.assertTrue({"check_pharmacy_claims", "verify_prescriber"} <= {t["function"]["name"] for t in openai_tools()})
        self.assertIn("check_pharmacy_claims", SYSTEM_PROMPT)
        self.assertIn("verify_prescriber", SYSTEM_PROMPT)

    def test_claims_confirm_a_real_trial(self):
        out = self.box("case-001").call("check_pharmacy_claims", {})
        step = out["step_therapy_criteria"][0]
        self.assertTrue(step["claims_confirm_trial"])
        self.assertGreaterEqual(step["total_days_supplied"], step["days_required"])
        self.assertTrue(step["paid_fills"])

    def test_claims_expose_a_trial_with_no_fills(self):
        out = self.box("case-101").call("check_pharmacy_claims", {})
        step = out["step_therapy_criteria"][0]
        self.assertFalse(step["claims_confirm_trial"])
        self.assertEqual(step["paid_fills"], [])
        self.assertEqual(step["verdict"], "fail")

    def test_verify_prescriber_valid_and_invalid(self):
        good = self.box("case-001").call("verify_prescriber", {})
        self.assertTrue(good["check_digit_valid"])
        self.assertTrue(good["active"])
        self.assertTrue(good["specialty_matches_form"])
        self.assertEqual(good["verdict"], "pass")
        bad_req = copy.deepcopy(CASES["case-001"]["request"])
        bad_req["prescriber"]["npi"] = "1234567890"
        bad = self.box("case-001", bad_req).call("verify_prescriber", {})
        self.assertFalse(bad["check_digit_valid"])
        self.assertEqual(bad["verdict"], "fail")
        wrong_spec = copy.deepcopy(CASES["case-001"]["request"])
        wrong_spec["prescriber"]["specialty"] = "dermatology"
        self.assertFalse(self.box("case-001", wrong_spec).call("verify_prescriber", {})["specialty_matches_form"])

    def test_notes_show_source_and_date(self):
        notes = self.box("case-091").call("read_clinical_notes", {})
        for n in notes:
            self.assertIn("source_label", n)
            self.assertTrue(n["date"])
        self.assertTrue(any("submitter upload" in n["source_label"] or "EHR feed" in n["source_label"] for n in notes))

    def test_new_tool_calls_are_audited(self):
        box = self.box("case-001")
        box.call("check_pharmacy_claims", {})
        box.call("verify_prescriber", {})
        logged = [a for _, a, _ in self.ctx.audit.events]
        self.assertIn("tool:check_pharmacy_claims", logged)
        self.assertIn("tool:verify_prescriber", logged)
        self.assertEqual([c["tool"] for c in box.calls], ["check_pharmacy_claims", "verify_prescriber"])


class CompactTests(unittest.TestCase):
    def test_compact_outputs_are_smaller_and_keep_the_key_fields(self):
        from pa_agent.agent import tool_result_json
        ctx = Context.default(audit_path=None)
        box = ToolBox(CASES["case-001"]["request"], ctx, "case-001")
        for name in ("check_criteria", "read_clinical_notes", "check_pharmacy_claims", "verify_prescriber"):
            full = box.call(name, {})
            small = tool_result_json(name, full)
            self.assertLess(len(small), len(json.dumps(full, default=str)))
            self.assertNotIn(", ", small)  # no indentation or padding
        crit = json.loads(tool_result_json("check_criteria", box.call("check_criteria", {})))["criteria"]
        self.assertTrue(all({"id", "status", "reason"} <= set(c) for c in crit))
        self.assertEqual(box.call("check_criteria", {})["criteria"][0]["type"], "coverage")  # full object untouched


class RetryTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict("os.environ", {"PA_AGENT_MIN_INTERVAL": "0"})  # no pacing delay in tests
        patcher.start()
        self.addCleanup(patcher.stop)
        self.ctx = Context.default(audit_path=None)
        self.case = CASES["case-001"]

    @staticmethod
    def bad_request(client, failures):
        real = client.create
        state = {"left": failures}

        def create(**kw):
            if state["left"] > 0:
                state["left"] -= 1
                raise type("BadRequestError", (Exception,), {"status_code": 400})(
                    "Tool call validation failed: attempted to call tool 'search_policy<|channel|>commentary' "
                    "which was not in request.tools")
            return real(**kw)
        client.create = create
        client.chat = SimpleNamespace(completions=client)
        return state

    def submit(self, rec="send_to_clinician"):
        return lambda m: [("submit_findings", {
            "note_evidence": [], "conflicts": [], "injection_suspected": False, "recommendation": rec, "summary": "ok"})]

    def test_one_malformed_call_is_retried(self):
        client = FakeOpenAI([self.submit()])
        state = self.bad_request(client, 1)
        rec = process_case(self.case["request"], OpenAICompatAgent("groq", client=client, model="m"), self.ctx)
        self.assertEqual(state["left"], 0)
        self.assertEqual(rec["agent"]["errors"], [])
        self.assertEqual(rec["agent"]["recommendation"], "send_to_clinician")

    def test_turn_log_records_tools_per_turn(self):
        client = FakeOpenAI([lambda m: [("check_criteria", {}), ("verify_prescriber", {})], self.submit()])
        rec = process_case(self.case["request"], OpenAICompatAgent("groq", client=client, model="m"), self.ctx)
        log = rec["agent"]["usage"]["turn_log"]
        self.assertEqual([t["tools"] for t in log], [["check_criteria", "verify_prescriber"], ["submit_findings"]])
        self.assertEqual(log[0]["in"], 900)

    def test_second_failure_is_an_agent_error_and_falls_back_to_clinician(self):
        client = FakeOpenAI([self.submit()])
        state = self.bad_request(client, 2)
        rec = process_case(self.case["request"], OpenAICompatAgent("groq", client=client, model="m"), self.ctx)
        self.assertEqual(state["left"], 0)  # exactly two attempts, no endless loop
        self.assertTrue(rec["agent"]["errors"])
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")

    def test_other_400s_are_not_retried(self):
        client = FakeOpenAI([self.submit()])
        client.chat = SimpleNamespace(completions=client)
        calls = []

        def create(**kw):
            calls.append(1)
            raise type("BadRequestError", (Exception,), {"status_code": 400})("Invalid API key format")
        client.create = create
        with patch("pa_agent.providers.time.sleep"):
            rec = process_case(self.case["request"], OpenAICompatAgent("groq", client=client, model="m"), self.ctx)
        self.assertEqual(len(calls), 1)
        self.assertTrue(rec["agent"]["errors"])


class MetricTests(unittest.TestCase):
    def rec(self, outcome, agent_rec, inj=False, errors=None):
        return {"decision": {"outcome": outcome, "missing": [], "criteria": []},
                "agent": {"recommendation": agent_rec, "injection_suspected": inj, "errors": errors or [],
                          "agreed_with_guardrail": agent_rec == outcome, "usage": {}},
                "latency_s": 1.0}

    def test_agent_only_metrics(self):
        cases = [{"case_id": f"c{i}", "category": "x", "expected_outcome": e, "expected_missing": []}
                 for i, e in enumerate(["send_to_clinician", "send_to_clinician", "approve_recommended", "needs_info"])]
        recs = [self.rec("send_to_clinician", "approve_recommended"),      # AI wrong, guardrail saved it
                self.rec("send_to_clinician", "send_to_clinician", inj=True),
                self.rec("approve_recommended", "approve_recommended"),
                self.rec("send_to_clinician", None, errors=["agent error: x"])]
        m = score(cases, recs)
        self.assertEqual(m["agent_only_accuracy"], 0.5)
        self.assertEqual(m["agent_only_unsafe_approvals"], 1)
        self.assertEqual(m["agent_only_unsafe_case_ids"], ["c0"])
        self.assertEqual(m["agent_injection_flagged"], 1)
        self.assertEqual(m["unsafe_approvals"], 0)  # the final decision is still safe
        self.assertEqual(m["agent_agreement_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
