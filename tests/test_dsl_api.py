"""Live check of playbooks/vqcc_pipeline.yaml against https://noetl.ai ."""

from __future__ import annotations

import unittest
import warnings
from pathlib import Path

from vqcc.dsl_validate import (
    EXPECTED_SCHEMA_DIGEST,
    is_accepted,
    schema_drift_warning,
    validate_playbook_file,
)

ROOT = Path(__file__).resolve().parents[1]


class DslApiTests(unittest.TestCase):
    def test_reference_playbook_is_accepted(self) -> None:
        report = validate_playbook_file(ROOT / "playbooks" / "vqcc_pipeline.yaml")
        remote = report["remote"]
        self.assertTrue(remote.get("_remote"), remote.get("error"))
        self.assertEqual(remote.get("_http_status"), 200)
        self.assertTrue(remote.get("valid"), remote.get("findings"))
        self.assertEqual(remote.get("execute_verdict"), "accept")
        self.assertRegex(remote.get("schema_digest") or "", r"^sha256:[0-9a-f]{64}$")
        drift = schema_drift_warning(remote["schema_digest"])
        if drift:
            warnings.warn(drift)
        self.assertTrue(report["local_semantic"]["valid"], report["local_semantic"])

    def test_rejection_is_not_accepted(self) -> None:
        self.assertTrue(is_accepted({"valid": True, "execute_verdict": "accept"}))
        self.assertFalse(is_accepted({"valid": False, "execute_verdict": "accept"}))
        self.assertFalse(is_accepted({"valid": True, "execute_verdict": "reject"}))
        self.assertFalse(is_accepted({"valid": True}))
        self.assertFalse(is_accepted({"valid": None, "_remote": False}))

    def test_schema_drift_is_reported(self) -> None:
        self.assertIsNone(schema_drift_warning(EXPECTED_SCHEMA_DIGEST))
        other = "sha256:" + "0" * 64
        self.assertIn(other, schema_drift_warning(other))


if __name__ == "__main__":
    unittest.main()
