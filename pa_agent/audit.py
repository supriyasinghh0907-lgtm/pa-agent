"""Append-only audit log (JSON Lines). Records every data read, agent step, and human decision."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, actor: str, action: str, case_id: str | None = None, **detail) -> None:
        if not self.path:
            return
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "actor": actor,
            "action": action,
            "case_id": case_id,
            "detail": detail,
        }
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def for_case(self, case_id: str) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        with self.path.open() as f:
            return [e for e in map(json.loads, f) if e.get("case_id") == case_id]
