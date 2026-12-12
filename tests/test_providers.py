"""Tests for the OpenAI-compatible adapter (Gemini, Groq, Ollama) using a simulated client."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from pa_agent.pipeline import ROOT, Context, process_case
from pa_agent.providers import OpenAICompatAgent, openai_tools

CASES = [json.loads(l) for l in (ROOT / "evals" / "cases.jsonl").read_text().splitlines()]


def case_where(part):
    return next(c for c in CASES if part in c["description"])


class FakeMessage:
    def __init__(self, calls):
        self.tool_calls = [SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                           for i, (n, a) in enumerate(calls)]
        self.content = None

    def model_dump(self, exclude_none=True):
        return {"role": "assistant", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments},
             "extra_content": {"google": {"thought_signature": "sig"}}} for c in self.tool_calls]}


class FakeOpenAI:
    """Mimics openai.OpenAI().chat.completions.create."""

    def __init__(self, turns, fail_first_with_429=False):
        self.turns, self.sent = list(turns), []
        self.fail = fail_first_with_429
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        if self.fail:
            self.fail = False
            raise type("RateLimitError", (Exception,), {"status_code": 429})("slow down")
        self.sent.append(json.loads(json.dumps(kw["messages"], default=str)))
        msg = FakeMessage(self.turns.pop(0)(kw["messages"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=900, completion_tokens=150))


def tool_output(messages, call_id):
    return json.loads(next(m["content"] for m in messages if m.get("role") == "tool" and m["tool_call_id"] == call_id))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.ctx = Context.default(audit_path=None)

    def test_tool_format(self):
        tools = {t["function"]["name"]: t["function"] for t in openai_tools()}
        self.assertNotIn("parameters", tools["check_criteria"])  # empty schemas are omitted
        self.assertIn("parameters", tools["submit_findings"])

    def test_gemini_style_loop_finds_brand_name_evidence(self):
        case = case_where("Glucophage")

        def t1(messages):
            return [("read_clinical_notes", {})]

        def t2(messages):
            note = next(n for n in tool_output(messages, "call_0") if "Glucophage" in n["text"])
            return [("submit_findings", {
                "note_evidence": [{"criterion_id": "step", "note_id": note["id"],
                                   "quote": "On Glucophage 1 g BID since last spring (about 7 months)"}],
                "conflicts": [], "injection_suspected": False, "recommendation": "approve_recommended",
                "summary": "Metformin (Glucophage) for about 7 months per endocrine note.",
                "provider_message": "Criteria appear met; sent for clinician sign-off.",
                "patient_message": "Your request looks complete and is with a reviewer."})]

        client = FakeOpenAI([t1, t2], fail_first_with_429=True)
        agent = OpenAICompatAgent("gemini", client=client, model="test-model")
        from unittest.mock import patch
        with patch("pa_agent.providers.time.sleep"):  # don't actually wait in tests
            rec = process_case(case["request"], agent, self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "approve_recommended")
        self.assertEqual(rec["agent"]["usage"]["provider"], "gemini")
        # The assistant turn (with Gemini's thought signature) was sent back on turn 2.
        assistant_turn = next(m for m in client.sent[1] if m.get("role") == "assistant")
        self.assertIn("extra_content", assistant_turn["tool_calls"][0])

    def test_bad_json_from_model_goes_to_clinician(self):
        case = case_where("Atorvastatin")

        class BadMsg(FakeMessage):
            def __init__(self):
                self.tool_calls = [SimpleNamespace(id="c0", function=SimpleNamespace(
                    name="submit_findings", arguments="{not json"))]
                self.content = None

        client = FakeOpenAI([])
        client.create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=BadMsg())], usage=None)
        rec = process_case(case["request"], OpenAICompatAgent("groq", client=client, model="m"), self.ctx)
        self.assertEqual(rec["decision"]["outcome"], "send_to_clinician")

    def test_missing_key_is_a_clear_error(self):
        import os
        os.environ.pop("GEMINI_API_KEY", None)
        try:
            import openai  # noqa: F401
        except ImportError:
            self.skipTest("openai SDK not installed")
        with self.assertRaises(RuntimeError):
            OpenAICompatAgent("gemini")


if __name__ == "__main__":
    unittest.main()
