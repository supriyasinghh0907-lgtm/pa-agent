"""API tests: the homepage redirect and the demo-key check."""
from __future__ import annotations

import unittest
from unittest.mock import patch

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - httpx may be missing
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi test client (httpx) not installed")
class HomepageTests(unittest.TestCase):
    def setUp(self):
        from pa_agent import api
        self.api = api
        self.client = TestClient(api.app)

    def test_root_redirects_to_docs(self):
        r = self.client.get("/", follow_redirects=False)
        self.assertIn(r.status_code, (302, 307))
        self.assertEqual(r.headers["location"], "/docs")

    def test_root_needs_no_demo_key_but_cases_do(self):
        with patch.object(self.api, "DEMO_ACCESS_KEY", "secret-key"):
            self.assertIn(self.client.get("/", follow_redirects=False).status_code, (302, 307))
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertEqual(self.client.get("/queue").status_code, 401)  # still protected

    def test_root_is_hidden_from_the_docs_schema(self):
        self.assertNotIn("/", self.api.app.openapi()["paths"])


if __name__ == "__main__":
    unittest.main()
