"""Load the synthetic patient bundles into a FHIR server (HAPI FHIR in docker-compose).

    docker compose up -d fhir
    python scripts/load_hapi.py http://localhost:8080/fhir
    FHIR_BASE_URL=http://localhost:8080/fhir python -m evals.run_evals

Uses transaction bundles with PUT so resource ids (and references) are preserved.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def to_transaction(bundle: dict) -> dict:
    entries = []
    for e in bundle["entry"]:
        r = e["resource"]
        entries.append({"fullUrl": f"{r['resourceType']}/{r['id']}", "resource": r,
                        "request": {"method": "PUT", "url": f"{r['resourceType']}/{r['id']}"}})
    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/fhir").rstrip("/")
    files = sorted((ROOT / "data" / "patients").glob("pt-*.json"))
    for i, path in enumerate(files, 1):
        body = json.dumps(to_transaction(json.loads(path.read_text()))).encode()
        req = urllib.request.Request(base, data=body, method="POST",
                                     headers={"Content-Type": "application/fhir+json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status >= 300:
                raise SystemExit(f"{path.name}: HTTP {resp.status}")
        print(f"\r loaded {i}/{len(files)}", end="", flush=True)
    print(f"\nDone. Set FHIR_BASE_URL={base} to run against the server.")


if __name__ == "__main__":
    main()
