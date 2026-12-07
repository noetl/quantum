"""Live check of playbooks/vqcc_pipeline.yaml against https://noetl.ai ."""

from __future__ import annotations

import io
import os
import unittest
import urllib.error
import warnings
from pathlib import Path
from unittest import mock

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
        self.assertTrue(report["local_semantic"]["valid"], report["local_semantic"])
        unreachable = remote.get("_remote") is False and remote.get("_http_status") is None
        # In CI an outage must fail, not pass as a skip.
        if unreachable and "CI" not in os.environ:
            self.skipTest(f"NoETL DSL API unreachable: {remote.get('error')}")
        self.assertTrue(remote.get("_remote"), remote.get("error"))
        self.assertEqual(remote.get("_http_status"), 200)
        self.assertTrue(remote.get("valid"), remote.get("findings"))
        self.assertEqual(remote.get("execute_verdict"), "accept")
        self.assertRegex(remote.get("schema_digest") or "", r"^sha256:[0-9a-f]{64}$")
        drift = schema_drift_warning(remote["schema_digest"])
        if drift:
            warnings.warn(drift)

    def test_rejection_is_not_accepted(self) -> None:
        good = {"_remote": True, "_http_status": 200, "valid": True, "execute_verdict": "accept"}
        self.assertTrue(is_accepted(good))
        for change in (
            {"valid": False},
            {"valid": None},
            {"execute_verdict": "reject"},
            {"_remote": False},
            {"_http_status": 201},
            {"_http_status": 500},
            {"_http_status": None},
        ):
            self.assertFalse(is_accepted({**good, **change}), change)
        for key in good:
            self.assertFalse(is_accepted({k: v for k, v in good.items() if k != key}), key)

    def test_schema_drift_is_reported(self) -> None:
        self.assertIsNone(schema_drift_warning(EXPECTED_SCHEMA_DIGEST))
        other = "sha256:" + "0" * 64
        self.assertIn(other, schema_drift_warning(other))


class DslApiTransportTests(unittest.TestCase):
    """Runs the live test with a replaced transport; no network is used."""

    def _run_live_test(self, error: Exception, ci: str | None) -> unittest.TestResult:
        result = unittest.TestResult()
        with mock.patch.dict(os.environ), mock.patch("urllib.request.urlopen", side_effect=error):
            os.environ.pop("CI", None)
            if ci is not None:
                os.environ["CI"] = ci
            DslApiTests("test_reference_playbook_is_accepted").run(result)
        self.assertEqual(result.errors, [])
        return result

    def test_unreachable_api_skips_outside_ci(self) -> None:
        for error in (urllib.error.URLError("offline"), TimeoutError("timed out")):
            result = self._run_live_test(error, ci=None)
            self.assertEqual((len(result.skipped), len(result.failures)), (1, 0), error)

    def test_unreachable_api_fails_in_ci(self) -> None:
        for error in (urllib.error.URLError("offline"), TimeoutError("timed out")):
            result = self._run_live_test(error, ci="true")
            self.assertEqual((len(result.skipped), len(result.failures)), (0, 1), error)

    def test_http_error_fails_outside_ci(self) -> None:
        error = urllib.error.HTTPError("url", 503, "unavailable", {}, io.BytesIO(b"down"))
        result = self._run_live_test(error, ci=None)
        self.assertEqual((len(result.skipped), len(result.failures)), (0, 1))


if __name__ == "__main__":
    unittest.main()
