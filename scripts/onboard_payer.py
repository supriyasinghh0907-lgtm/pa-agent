"""Onboard a new payer from its written policy: the FDE demo.

    python scripts/onboard_payer.py path/to/policy.md --payer-id acme_health --name "Acme Health"

1. Claude reads the policy and drafts a rules config (YAML).
2. The draft is validated against the rule schema; Claude gets the errors
   back and fixes them (up to 3 attempts).
3. The draft is written to data/payers/drafts/ for HUMAN REVIEW. It is not
   live until a person moves it into data/payers/.

Policy text can come from a PDF: pdftotext policy.pdf policy.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pa_agent.agent import DEFAULT_MODEL  # noqa: E402
from pa_agent.pipeline import ROOT  # noqa: E402
from pa_agent.rules import RULE_TYPES, validate_payer_config  # noqa: E402

EXAMPLE = (ROOT / "data" / "payers" / "northwind_commercial.yaml").read_text()

PROMPT = """Convert this payer's prior authorization policy into a rules config for our engine.

Allowed criterion types and their required keys:
{types}

Rules:
- Only encode criteria the policy actually states. If a criterion can't be expressed with the allowed types, leave it out and list it under a top-level key `unsupported_criteria` (a list of strings) for a human to handle.
- Every criterion needs `description` and `policy_ref` (the policy section id it came from).
- Drug keys are lowercase snake_case generic names.
- Use payer_id: {payer_id} and name: {name}.
- Reply with ONLY the YAML, no code fences.

Example of the format:
{example}

Policy:
{policy}"""


def draft(policy: str, payer_id: str, name: str, client, model: str) -> tuple[str, list[str]]:
    types = "\n".join(f"- {t}: {sorted(keys)}" for t, keys in RULE_TYPES.items())
    messages = [{"role": "user", "content": PROMPT.format(
        types=types, payer_id=payer_id, name=name, example=EXAMPLE, policy=policy)}]
    errors: list[str] = []
    for attempt in range(1, 4):
        resp = client.messages.create(model=model, max_tokens=4000, messages=messages)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        text = text.removeprefix("```yaml").removeprefix("```").removesuffix("```").strip()
        try:
            cfg = yaml.safe_load(text)
            errors = validate_payer_config(cfg)
        except yaml.YAMLError as e:
            errors = [f"invalid YAML: {e}"]
        print(f"attempt {attempt}: {'valid' if not errors else f'{len(errors)} problem(s)'}")
        if not errors:
            return text, []
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Fix these problems and reply with only the corrected YAML:\n- "
                      + "\n- ".join(errors)}]
    return text, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy_file")
    ap.add_argument("--payer-id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    import anthropic
    text, errors = draft(Path(args.policy_file).read_text(), args.payer_id, args.name,
                         anthropic.Anthropic(), args.model)
    out = ROOT / "data" / "payers" / "drafts" / f"{args.payer_id}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# DRAFT generated from {Path(args.policy_file).name}. Review every rule against the policy\n"
                   f"# before moving this file to data/payers/.\n{text}\n")
    print(f"\nDraft written to {out.relative_to(ROOT)}")
    if errors:
        print("Still has problems a human must fix:\n- " + "\n- ".join(errors))
    else:
        print("Next: review it, move it to data/payers/, generate test cases, and run the evals.")


if __name__ == "__main__":
    main()
