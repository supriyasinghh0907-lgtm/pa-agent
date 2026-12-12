"""FHIR data access.

Two interchangeable stores:
- LocalFhirStore reads FHIR R4 bundles from disk (no setup needed).
- HapiFhirStore queries a running FHIR server over its REST API.

Both enforce "minimum necessary": only the resource types a prior
authorization review needs can be read.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

ALLOWED_TYPES = {
    "Patient",
    "Coverage",
    "Condition",
    "MedicationStatement",
    "Observation",
    "DocumentReference",
}


class FhirAccessError(PermissionError):
    pass


def _check_type(resource_type: str) -> None:
    if resource_type not in ALLOWED_TYPES:
        raise FhirAccessError(
            f"Resource type '{resource_type}' is outside the minimum-necessary set: {sorted(ALLOWED_TYPES)}"
        )


class LocalFhirStore:
    def __init__(self, bundle_dir: str | Path):
        self.dir = Path(bundle_dir)
        self._cache: dict[str, dict] = {}

    def _bundle(self, patient_id: str) -> dict:
        if patient_id not in self._cache:
            path = self.dir / f"{patient_id}.json"
            if not path.exists():
                raise KeyError(f"Unknown patient '{patient_id}'")
            self._cache[patient_id] = json.loads(path.read_text())
        return self._cache[patient_id]

    def get(self, patient_id: str, resource_type: str) -> list[dict]:
        _check_type(resource_type)
        return [
            e["resource"]
            for e in self._bundle(patient_id).get("entry", [])
            if e["resource"]["resourceType"] == resource_type
        ]


class HapiFhirStore:
    """Reads from a FHIR R4 server such as HAPI FHIR (see docker-compose.yml)."""

    def __init__(self, base_url: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, url: str) -> dict:
        req = urllib.request.Request(url, headers={"Accept": "application/fhir+json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def get(self, patient_id: str, resource_type: str) -> list[dict]:
        _check_type(resource_type)
        pid = urllib.parse.quote(patient_id)
        if resource_type == "Patient":
            return [self._get_json(f"{self.base}/Patient/{pid}")]
        param = "beneficiary" if resource_type == "Coverage" else "patient"
        url = f"{self.base}/{resource_type}?{param}=Patient/{pid}&_count=200"
        out: list[dict] = []
        while url:
            page = self._get_json(url)
            out.extend(e["resource"] for e in page.get("entry", []))
            url = next((l["url"] for l in page.get("link", []) if l.get("relation") == "next"), None)
        return out


def make_store(source: str) -> LocalFhirStore | HapiFhirStore:
    """'http(s)://…' → live server, anything else → local bundle folder."""
    if source.startswith("http://") or source.startswith("https://"):
        return HapiFhirStore(source)
    return LocalFhirStore(source)
