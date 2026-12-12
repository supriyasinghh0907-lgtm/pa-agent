"""Runs one prior authorization case end to end."""
from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import letters
from .agent import BaselineAgent, LLMAgent, ToolBox
from .audit import AuditLog
from .decision import decide, validate_findings
from .fhir import make_store
from .notes import load_notes
from .providers import QuotaExhausted
from .policies import PolicyIndex
from .rules import RulesEngine
from .verification import ClaimsStore, NpiRegistry, make_verifier

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FIELDS = ("patient_id", "payer_id", "drug", "request_date")


@dataclass
class Context:
    fhir: object
    engine: RulesEngine
    policies: PolicyIndex
    audit: AuditLog
    claims: ClaimsStore
    npi_registry: NpiRegistry

    @classmethod
    def default(cls, fhir_source: str | None = None, audit_path: str | None = "logs/audit.jsonl") -> "Context":
        source = fhir_source or os.environ.get("FHIR_BASE_URL") or str(ROOT / "data" / "patients")
        registry = NpiRegistry(ROOT / "data" / "npi_registry.json")
        return cls(
            fhir=make_store(source),
            engine=RulesEngine(ROOT / "data" / "payers", npi_registry=registry),
            claims=ClaimsStore(ROOT / "data" / "claims" / "pharmacy_claims.jsonl"),
            npi_registry=registry,
            policies=PolicyIndex(ROOT / "data" / "policies"),
            audit=AuditLog(ROOT / audit_path if audit_path else None),
        )


def make_agent(mode: str, provider: str | None = None):
    """mode 'baseline' needs no AI. mode 'llm' uses PA_AGENT_PROVIDER:
    anthropic (Claude), gemini, groq, or ollama."""
    if mode != "llm":
        return BaselineAgent()
    provider = provider or os.environ.get("PA_AGENT_PROVIDER", "gemini")
    if provider == "anthropic":
        return LLMAgent()
    from .providers import OpenAICompatAgent
    return OpenAICompatAgent(provider)


def process_case(request: dict, agent, ctx: Context) -> dict:
    missing_fields = [f for f in REQUIRED_FIELDS if not request.get(f)]
    if missing_fields:
        raise ValueError(f"Request is missing required fields: {missing_fields}")
    case_id = request.get("case_id") or f"case-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    ctx.audit.log("system", "case_received", case_id, drug=request["drug"], payer=request["payer_id"])

    toolbox = ToolBox(request, ctx, case_id)
    try:
        findings, usage = agent.run(toolbox)
        agent_errors = ["agent did not submit findings"] if findings is None else validate_findings(findings)
    except QuotaExhausted:
        raise  # let the caller stop the run cleanly
    except Exception as e:  # an agent crash must never block or auto-decide a case
        findings, usage, agent_errors = None, {}, [f"agent error: {type(e).__name__}: {e}"]

    # The guardrail recomputes everything itself rather than trusting the agent.
    evaluation = ctx.engine.evaluate(request, ctx.fhir)
    notes = load_notes(ctx.fhir, request["patient_id"])
    decision = decide(evaluation, None if agent_errors else findings, notes, agent_errors,
                      verify=make_verifier(request, ctx, notes))

    agreed = bool(findings) and not agent_errors and findings.get("recommendation") == decision["outcome"]
    use_agent_text = agreed and findings.get("provider_message") and findings.get("patient_message")
    case_view = {"drug_display": evaluation["drug_display"]}
    record = {
        "case_id": case_id,
        "request": request,
        "decision": decision,
        "summary": (findings or {}).get("summary", ""),
        "messages": {
            "provider": findings["provider_message"] if use_agent_text else letters.provider_message(case_view, decision),
            "patient": findings["patient_message"] if use_agent_text else letters.patient_message(case_view, decision),
            "source": "agent" if use_agent_text else "template",
        },
        "agent": {
            "mode": agent.mode,
            "recommendation": (findings or {}).get("recommendation"),
            "agreed_with_guardrail": agreed,
            "errors": agent_errors,
            "injection_suspected": bool((findings or {}).get("injection_suspected")),
            "tool_calls": toolbox.calls,
            "usage": usage,
        },
        "latency_s": round(time.perf_counter() - t0, 3),
        "status": "closed_no_pa" if decision["outcome"] == "no_pa_required" else "awaiting_review",
        "human_decision": None,
    }
    ctx.audit.log("agent", "recommendation", case_id, outcome=decision["outcome"],
                  agent_recommendation=record["agent"]["recommendation"], flags=decision["flags"])
    return record
