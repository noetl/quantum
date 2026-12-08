"""scripts/dfthcsos_c36_verify.sh with a stand-in for generate.py (no competition data)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dfthcsos_c36_verify.sh"
SHA = "d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3"
SCORE = 687476141.4637724
GOOD = {"official_full": True, "salts": ["", "noetl-s1", "noetl-s2"], "scores": [SCORE] * 3,
        "score": SCORE, "ratio_vs_reference": 4.881, "submission_sha256": SHA}


class C36VerifyScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.table = self.dir / "table.npz"
        self.table.write_bytes(b"synthetic, not a table")
        self.table_sha = hashlib.sha256(self.table.read_bytes()).hexdigest()

    def _run(self, report=GOOD, sha=None, work=None, rc=0):
        """Run the script; the fake PYTHON writes ``report`` in place of generate.py."""
        fake_report = self.dir / "fake.json"
        fake_report.write_text(json.dumps(report))
        python = shlex.quote(sys.executable)
        fake = self.dir / "python"
        fake.write_text(
            "#!/bin/sh\n"
            f'[ "$1" = - ] && exec {python} "$@"\n'
            f'echo "$@" > {shlex.quote(str(self.dir / "argv"))}\n'
            'while [ $# -gt 1 ]; do [ "$1" = --out ] && out=$2; shift; done\n'
            f'cp {shlex.quote(str(fake_report))} "$out.report.json"\n'
            f"exit {rc}\n")
        fake.chmod(0o755)
        env = {**os.environ, "DATA": str(self.dir), "PYTHON": str(fake), "NICE": "0"}
        for name in ("EXPECTED_SUBMISSION_SHA256", "EXPECTED_SCORE"):
            env.pop(name, None)
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.table), sha or self.table_sha,
             str(work or self.dir / "work")],
            env=env, capture_output=True, text=True)

    def test_reproduced_result_passes_with_the_recorded_flags(self):
        res = self._run()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("PASS: official 3-salt result reproduced", res.stdout)
        self.assertIn(SHA, res.stdout)
        argv = (self.dir / "argv").read_text()
        self.assertIn("--brot 8 --batch-size auto --ancillas auto --gauge global "
                      "--kickmix official --salts ,noetl-s1,noetl-s2", argv)

    def test_differences_fail(self):
        changes = ({"submission_sha256": "0" * 64}, {"official_full": False},
                   {"scores": [SCORE, SCORE, SCORE + 10]}, {"salts": [""]},
                   {"scores": [SCORE + 0.5] * 3}, {"scores": [SCORE, SCORE, SCORE + 0.5]},
                   {"score": SCORE + 0.5}, {"score": None})
        for i, change in enumerate(changes):
            with self.subTest(**change):
                res = self._run({**GOOD, **change}, work=self.dir / f"w{i}")
                self.assertEqual(res.returncode, 1, res.stdout)
                self.assertIn("FAIL", res.stderr)

    def test_generate_failure_fails(self):
        self.assertEqual(self._run(rc=1).returncode, 1)

    def test_wrong_table_or_work_inside_repo_runs_nothing(self):
        inside = ROOT / "c36-verify-test-work"
        for kwargs in ({"sha": "0" * 64}, {"work": inside}):
            with self.subTest(**kwargs):
                res = self._run(**kwargs)
                self.assertEqual(res.returncode, 2, res.stdout)
                self.assertFalse((self.dir / "argv").exists())
        self.assertFalse(inside.exists())


if __name__ == "__main__":
    unittest.main()
