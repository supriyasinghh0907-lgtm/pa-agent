"""Searchable index of payer policy documents, so the agent can cite policy sections."""
from __future__ import annotations

import re
from pathlib import Path


class PolicyIndex:
    def __init__(self, policy_dir: str | Path):
        self.sections: dict[str, list[dict]] = {}
        for path in sorted(Path(policy_dir).glob("*.md")):
            parts = re.split(r"^### ", path.read_text(), flags=re.MULTILINE)[1:]
            secs = []
            for part in parts:
                heading, _, body = part.partition("\n")
                bits = [b.strip() for b in heading.split("·")]
                secs.append({
                    "section_id": bits[0],
                    "drug": bits[1] if len(bits) > 1 else "",
                    "title": bits[2] if len(bits) > 2 else "",
                    "text": body.strip(),
                })
            self.sections[path.name] = secs

    def search(self, policy_file: str, drug: str, query: str = "", limit: int = 5) -> list[dict]:
        terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
        hits = []
        for s in self.sections.get(policy_file, []):
            if s["drug"] not in (drug, "all drugs"):
                continue
            blob = f"{s['title']} {s['text']}".lower()
            score = sum(blob.count(t) for t in terms) if terms else 1
            hits.append((score, s))
        hits.sort(key=lambda h: h[0], reverse=True)
        return [s for _, s in hits[:limit]]
