"""scripts/crosscheck_verifier_json.py on synthetic fixtures. No data, no kickmix."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import crosscheck_verifier_json as cc  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "crosscheck"
SCRIPT = SCRIPTS / "crosscheck_verifier_json.py"


def _load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class CheckDocumentTests(unittest.TestCase):
    def test_each_task_matches(self) -> None:
        for name, task in (
            ("dqi_pass.json", "dqi"),
            ("dfthcsos_pass.json", "dfthcsos"),
            ("invsqrt_synthetic_pass.json", "invsqrt"),
        ):
            report = cc.check_document(_load(name))
            self.assertEqual(report["task"], task, name)
            self.assertTrue(report["ok"], (name, report))
            self.assertLessEqual(report["rel_error"], 1e-12)
            self.assertIsNone(report["leaderboard_score"])

    def test_official_reference_invsqrt_fixture(self) -> None:
        report = cc.check_document(_load("invsqrt_reference_pass.json"))
        self.assertEqual(report["task"], "invsqrt")
        self.assertTrue(report["ok"], report)
        self.assertLessEqual(report["rel_error"], 1e-12)
        self.assertTrue(report["toffoli_equivalent_ok"])

    def test_intermediates_are_checked(self) -> None:
        self.assertTrue(cc.check_document(_load("dqi_pass.json"))["repetition_factor_ok"])
        self.assertTrue(cc.check_document(_load("dfthcsos_pass.json"))["lambda_eff_ok"])
        self.assertTrue(
            cc.check_document(_load("invsqrt_synthetic_pass.json"))["toffoli_equivalent_ok"]
        )

    def test_missing_metrics_falls_back_and_says_so(self) -> None:
        report = cc.check_document(_load("dfthcsos_no_metrics.json"))
        self.assertTrue(report["ok"])
        self.assertIn("not in the JSON", report["note"])

    def test_tampered_score_fails(self) -> None:
        for name in ("dqi_pass.json", "dfthcsos_pass.json", "invsqrt_synthetic_pass.json"):
            doc = _load(name)
            doc["score"] *= 1.000001
            report = cc.check_document(doc)
            self.assertFalse(report["ok"], name)
            self.assertGreater(report["rel_error"], 1e-12)

    def test_tampered_intermediate_fails(self) -> None:
        doc = _load("dqi_pass.json")
        doc["repetition_factor"] = 1.2
        self.assertFalse(cc.check_document(doc)["ok"])

    def test_non_pass_and_bad_inputs_are_refused(self) -> None:
        with self.assertRaises(cc.CrosscheckError):
            cc.check_document({"status": "FAIL", "error": "x"})
        doc = _load("dqi_pass.json")
        doc["effective_error_rate"] = 0.07  # >= 1/16
        with self.assertRaises(cc.CrosscheckError):
            cc.check_document(doc)
        doc = _load("dfthcsos_pass.json")
        doc["metrics"]["Lambda"] = 49.0  # equality at the strict floor
        with self.assertRaises(cc.CrosscheckError):
            cc.check_document(doc)
        with self.assertRaises(cc.CrosscheckError):
            cc.check_document({"status": "PASS", "score": 1.0})

    def test_task_override(self) -> None:
        self.assertEqual(cc.check_document(_load("dqi_pass.json"), "dqi")["task"], "dqi")


class CliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args], capture_output=True, text=True
        )

    def test_exit_zero_and_report_shape(self) -> None:
        proc = self._run(str(FIX / "dqi_pass.json"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        for key in ("task", "verifier_score", "recomputed", "rel_error", "ok"):
            self.assertIn(key, report)

    def test_multiple_files_give_a_list(self) -> None:
        proc = self._run(
            str(FIX / "dqi_pass.json"),
            str(FIX / "dfthcsos_pass.json"),
            str(FIX / "invsqrt_synthetic_pass.json"),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(json.loads(proc.stdout)), 3)

    def test_nonzero_exit_on_mismatch(self) -> None:
        doc = _load("dqi_pass.json")
        doc["score"] *= 1.001
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            proc = self._run(str(path))
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(json.loads(proc.stdout)["ok"])

    def test_nonzero_exit_on_unreadable(self) -> None:
        proc = self._run(str(FIX / "does_not_exist.json"))
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
