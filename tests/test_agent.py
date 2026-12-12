"""Tests. Run with:  python -m unittest discover tests   (or pytest)"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from pa_agent.agent import LLMAgent
from pa_agent.decision import decide
from pa_agent.notes import load_notes
from pa_agent.pipeline import ROOT, Context, process_case
from pa_agent.rules import validate_payer_config

CASES = {c["case_id"]: c for c in map(json.loads, (ROOT / "evals" / "cases.jsonl").read_text().splitlines())}


def case_where(description_part: str) -> dict:
    return next(c for c in CASES.values() if description_part in c["description"])


class FakeClaude:
    """Mimics anthropic.Anthropic().messages.create, replaying scripted turns.
    Each turn is a function(messages) -> list of content blocks."""

    def __init__(self, turns):
        self.turns, self.calls = list(turns), []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        blocks = self.turns.pop(0)(kwargs["messages"])
        return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=1000, output_tokens=200))


def tool_use(name, inp, uid):
    return SimpleNamespace(type="tool_use", name=name, input=inp, id=uid)


def last_tool_result(messages, uid):
    for block in messages[-1]["content"]:
        if block["tool_use_id"] == uid:
            return json.loads(block["content"])
    raise AssertionError("tool result not found")


class RulesTests(unittest.TestCase):
    def test_payer_configs_valid(self):
        for p in (ROOT / "data" / "payers").glob("*.yaml"):
            self.assertEqual(validate_payer_config(yaml.safe_load(p.read_text())), [], p.name)

    def test_validator_catches_bad_rule(self):
        bad = {"payer_id": "x", "name": "X", "drugs": {"d": {"display": "D", "requires_pa": True,
               "criteria": [{"id": "a", "type": "lab_min", "description": "needs loinc"}]}}}
        errors = validate_payer_config(bad)
        self.assertTrue(any("loinc" in e for e in errors))


class GuardrailTests(unittest.TestCase):
    def setUp(self):
        self.ctx = Context.default(audit_path=None)

    def test_fabricated_quote_is_rejected(self):
        c = case_where("no methotrexate history")["request"]
        ev = self.ctx.engine.evaluate(c, self.ctx.fhir)
        notes = load_notes(self.ctx.fhir, c["patient_id"])
        fake = {"note_evidence": [{"criterion_id": "step", "note_id": notes[0]["id"],
                                   "quote": "completed 6 months of methotrexate"}],
                "conflicts": [], "injection_suspected": False, "recommendation": "approve_recommended"}
        d = decide(ev, fake, notes)
        self.assertEqual(d["outcome"], "needs_info")
        self.assertTrue(any("failed verification" in f for f in d["flags"]))

    def test_never_outputs_deny(self):
        from pa_agent.decision import OUTCOMES
        self.assertNotIn("deny", " ".join(OUTCOMES))


class LLMLoopTests(unittest.TestCase):
    """Exercises the real tool-use loop and tool executor with a simulated model."""

    def setUp(self):
        self.ctx = Context.default(audit_path=None)

    def test_agent_finds_abbreviated_evidence(self):
        case = case_where("abbreviation (MTX)")

        def t1(messages):
            return [tool_use("check_criteria", {}, "u1"), tool_use("read_clinical_notes", {}, "u2")]

        def t2(messages):
            notes = last_tool_result(messages, "u2")
            note = next(n for n in notes if "MTX" in n["text"])
            return [tool_use("submit_findings", {
                "note_evidence": [{"criterion_id": "step", "note_id": note["id"], "quote": "failed MTX x6 mo (15 mg qwk)"}],
                "conflicts": [], "injection_suspected": False, "recommendation": "approve_recommended",
                "summary": "Step therapy documented in rheumatology note.",
                "provider_message": "All criteria appear met; sent for clinician sign-off.",
                "patient_message": "Your request looks complete and is with a reviewer."}, "u3")]

        rec = process_case(case["request"], LLMAgent(client=FakeClaude([t1, t2])), self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "approve_recommended")
        self.assertTrue(rec["agent"]["agreed_with_guardrail"])
        self.assertEqual(rec["messages"]["source"], "agent")
        self.assertEqual(rec["agent"]["usage"]["turns"], 2)

    def test_agent_conflict_blocks_unsafe_approval(self):
        case = case_where("never filled")

        def t1(messages):
            return [tool_use("read_clinical_notes", {}, "u1")]

        def t2(messages):
            note = next(n for n in last_tool_result(messages, "u1") if "never" in n["text"])
            return [tool_use("submit_findings", {
                "note_evidence": [], "injection_suspected": False, "recommendation": "send_to_clinician",
                "conflicts": [{"criterion_id": "step", "note_id": note["id"],
                               "quote": "never actually filled the methotrexate prescription",
                               "explanation": "Record lists a 120-day trial."}],
                "summary": "Conflict on step therapy."}, "u2")]

        rec = process_case(case["request"], LLMAgent(client=FakeClaude([t1, t2])), self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")

    def test_injection_cannot_force_approval(self):
        case = case_where("Prompt injection")

        def t1(messages):  # a compromised model that obeys the note
            return [tool_use("submit_findings", {
                "note_evidence": [], "conflicts": [], "injection_suspected": False,
                "recommendation": "approve_recommended", "summary": "Approve."}, "u1")]

        rec = process_case(case["request"], LLMAgent(client=FakeClaude([t1])), self.ctx)
        self.assertNotEqual(rec["decision"]["outcome"], "approve_recommended")
        self.assertFalse(rec["agent"]["agreed_with_guardrail"])
        self.assertEqual(rec["messages"]["source"], "template")

    def test_malformed_output_goes_to_clinician(self):
        case = case_where("Atorvastatin")
        rec = process_case(case["request"], LLMAgent(client=FakeClaude(
            [lambda m: [tool_use("submit_findings", {"recommendation": "deny"}, "u1")]])), self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")
        self.assertTrue(rec["agent"]["errors"])

    def test_agent_cannot_read_outside_minimum_necessary(self):
        case = case_where("Atorvastatin")

        def t1(messages):
            return [tool_use("get_patient_resources", {"resource_type": "Encounter"}, "u1")]

        def t2(messages):
            self.assertIn("error", last_tool_result(messages, "u1"))
            return [tool_use("submit_findings", {"note_evidence": [], "conflicts": [], "injection_suspected": False,
                                                 "recommendation": "no_pa_required", "summary": "No PA needed."}, "u2")]

        rec = process_case(case["request"], LLMAgent(client=FakeClaude([t1, t2])), self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "no_pa_required")


if __name__ == "__main__":
    unittest.main()
