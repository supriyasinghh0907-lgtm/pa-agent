"""REST API.  uvicorn pa_agent.api:app --reload   then open http://localhost:8000/docs

Demo auth: pass X-Role (submitter | reviewer | patient | admin) and X-User headers.
Replace with real authentication (OAuth/OIDC) before any non-demo use.
"""
from __future__ import annotations

import os

import secrets

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .pipeline import Context, make_agent
from .service import AccessDenied, CaseService

# Defaults to baseline (no AI, no cost). Set PA_AGENT_MODE=llm and PA_AGENT_PROVIDER to use a model.
MODE = os.environ.get("PA_AGENT_MODE", "baseline")
DEMO_ACCESS_KEY = os.environ.get("DEMO_ACCESS_KEY", "")


def require_demo_key(request: Request, x_demo_key: str = Header("", description="Demo access key (ask the author)")):
    """When DEMO_ACCESS_KEY is set, every call except / and /health needs it, so strangers can't run up API costs."""
    if request.url.path in ("/", "/health"):
        return
    if DEMO_ACCESS_KEY and not secrets.compare_digest(x_demo_key, DEMO_ACCESS_KEY):
        raise HTTPException(401, "Missing or wrong X-Demo-Key header")


service = CaseService(Context.default(), make_agent(MODE))
app = FastAPI(title="Prior Authorization Agent", version="0.1.0",
              description=f"Synthetic data only. Agent mode: {MODE}. Every denial is made by a human reviewer.",
              dependencies=[Depends(require_demo_key)])


class Prescriber(BaseModel):
    name: str
    specialty: str = ""
    npi: str = ""


class PARequest(BaseModel):
    case_id: str | None = None
    patient_id: str
    payer_id: str
    drug: str
    quantity: float | None = None
    days_supply: int | None = None
    request_date: str
    urgency: str = Field("standard", pattern="^(standard|expedited)$")
    prescriber: Prescriber


class Decision(BaseModel):
    decision: str = Field(pattern="^(approve|deny|request_info)$")
    rationale: str = ""


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except AccessDenied as e:
        raise HTTPException(403, str(e))
    except KeyError as e:
        raise HTTPException(404, f"Not found: {e}")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"ok": True, "mode": MODE, "payers": sorted(service.ctx.engine.payers)}


@app.post("/cases")
def submit(req: PARequest, x_role: str = Header(...), x_user: str = Header("demo-user")):
    return _call(service.submit, req.model_dump(), x_role, x_user)


@app.get("/cases/{case_id}")
def get_case(case_id: str, x_role: str = Header(...), x_user: str = Header("demo-user")):
    return _call(service.view, case_id, x_role, x_user)


@app.get("/queue")
def review_queue(x_role: str = Header(...), x_user: str = Header("demo-user")):
    return _call(service.queue, x_role, x_user)


@app.post("/cases/{case_id}/decision")
def human_decision(case_id: str, body: Decision, x_role: str = Header(...), x_user: str = Header(...)):
    return _call(service.decide, case_id, x_role, x_user, body.decision, body.rationale)


class AuditReview(BaseModel):
    agree: bool
    notes: str = ""


@app.get("/audits/queue")
def audit_queue(x_role: str = Header(...), x_user: str = Header(...)):
    return _call(service.audit_queue, x_role, x_user)


@app.post("/cases/{case_id}/audit")
def audit_review(case_id: str, body: AuditReview, x_role: str = Header(...), x_user: str = Header(...)):
    return _call(service.audit_review, case_id, x_role, x_user, body.agree, body.notes)


@app.get("/audits/stats")
def audit_stats(x_role: str = Header(...), x_user: str = Header("demo-user")):
    return _call(service.audit_stats, x_role, x_user)


@app.get("/fraud/report")
def fraud_report(x_role: str = Header(...), x_user: str = Header("demo-user")):
    return _call(service.fraud_report, x_role, x_user)
