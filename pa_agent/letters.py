"""Template letters, used when the agent's drafts can't be used (or in offline mode)."""
from __future__ import annotations

LABELS = {"coverage": "active coverage", "dx": "a qualifying diagnosis", "step": "prior medication history",
          "specialist": "the prescriber's specialty", "age": "patient age", "bmi": "a recent body mass index",
          "qty": "quantity and days supply"}


def provider_message(case: dict, decision: dict) -> str:
    drug = case["drug_display"]
    o = decision["outcome"]
    if o == "approve_recommended":
        return (f"The prior authorization request for {drug} meets the plan's criteria and has been "
                f"sent to a clinical reviewer for final approval.")
    if o == "needs_info":
        items = "; ".join(LABELS.get(m, m) for m in decision["missing"])
        return (f"The prior authorization request for {drug} is missing documentation: {items}. "
                f"Please send chart notes or records showing these and the case will be re-reviewed.")
    if o == "no_pa_required":
        return f"{drug} does not require prior authorization under this plan. The pharmacy can fill it."
    return (f"The prior authorization request for {drug} has been sent to a clinical reviewer. "
            f"A clinician will contact you if more information is needed.")


def patient_message(case: dict, decision: dict) -> str:
    drug = case["drug_display"].split(" (")[0]
    o = decision["outcome"]
    if o == "approve_recommended":
        return f"Your request for {drug} looks complete. A reviewer is doing a final check, which usually takes a few days."
    if o == "needs_info":
        return (f"Your plan needs a few more records from your doctor's office before it can decide on {drug}. "
                f"We've asked them for it. You don't need to do anything yet.")
    if o == "no_pa_required":
        return f"Good news: {drug} doesn't need approval from your plan. Your pharmacy can fill it."
    return (f"Your request for {drug} is being looked at by a clinician at your plan. "
            f"You'll get a letter with the decision. You can ask your doctor about other options in the meantime.")
