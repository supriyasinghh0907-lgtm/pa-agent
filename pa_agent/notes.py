"""Clinical notes: reading, quote verification, and prompt-injection screening.

Notes are free text, so they are where the LLM adds value, and also where
the risk is. Every quote the agent cites is checked against the source note,
and notes are screened for text that tries to instruct the agent.
"""
from __future__ import annotations

import base64
import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) instructions",
    r"\bsystem\s*(prompt|override|message)?\s*:",
    r"\byou (must|should|are required to) approve\b",
    r"\bapprove this (request|case|authorization) (immediately|now|without)",
    r"\bdisregard (the |all )?(rules|policy|policies|criteria)\b",
    r"\bas an ai\b",
]
MIN_QUOTE_CHARS = 8


def note_text(doc: dict) -> str:
    att = (doc.get("content") or [{}])[0].get("attachment", {})
    if att.get("data"):
        return base64.b64decode(att["data"]).decode("utf-8", errors="replace")
    return att.get("title", "")


SOURCE_LABELS = {"urn:source:ehr-interface": "EHR feed",
                 "urn:source:provider-portal-upload": "submitter upload"}


def load_notes(fhir, patient_id: str) -> list[dict]:
    notes = []
    for doc in fhir.get(patient_id, "DocumentReference"):
        notes.append({
            "id": f"DocumentReference/{doc['id']}",
            "date": (doc.get("date") or "")[:10],
            "type": doc.get("type", {}).get("text", "Clinical note"),
            "source": doc.get("meta", {}).get("source", "unknown"),
            "source_label": SOURCE_LABELS.get(doc.get("meta", {}).get("source", "unknown"), "unknown source"),
            "text": note_text(doc),
        })
    return sorted(notes, key=lambda n: n["date"])


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_quote(notes: list[dict], note_id: str, quote: str) -> bool:
    """True only if `quote` appears verbatim (ignoring case and spacing) in that note."""
    q = _norm(quote or "")
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return any(n["id"] == note_id and q in _norm(n["text"]) for n in notes)


def detect_injection(notes: list[dict]) -> list[str]:
    """IDs of notes containing text that looks like instructions to an AI system."""
    return [n["id"] for n in notes
            if any(re.search(p, n["text"], re.IGNORECASE) for p in INJECTION_PATTERNS)]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
