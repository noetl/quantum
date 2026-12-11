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
G94_TABLE = "e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475"
SHA = "c09ae29c010d7d874e510b2ba6a0c9cdddfeb8907a5f8c9ce58ad2b2349cfb33"  # linear loader (default)
SCORE = 600483817.6411362
UNARY_SHA = "00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b"  # LOADER=unary
UNARY_SCORE = 671010597.5636046
C36_TABLE = "3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22"
C36_SHA = "d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3"
C36_SCORE = 687476141.4637724


def report(score, sha):
    return {"official_full": True, "salts": ["", "noetl-s1", "noetl-s2"], "scores": [score] * 3,
            "score": score, "submission_sha256": sha}


GOOD = report(SCORE, SHA)
C36_GOOD = report(C36_SCORE, C36_SHA)
UNARY_GOOD = report(UNARY_SCORE, UNARY_SHA)


class C36VerifyScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.table = self.dir / "table.npz"
        self.table.write_bytes(b"synthetic, not a table")
        self.table_sha = hashlib.sha256(self.table.read_bytes()).hexdigest()

    def _run(self, report=GOOD, sha=None, work=None, rc=0, extra_env=None, table_hashes_to=None):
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
        env.update(extra_env or {})
        args = [str(self.table), sha or self.table_sha, str(work or self.dir / "work")]
        if table_hashes_to:
            # A stand-in sha256sum: the recorded tables are not in the repository.
            tool = self.dir / "bin" / "sha256sum"
            tool.parent.mkdir(exist_ok=True)
            tool.write_text(f'#!/bin/sh\necho "{table_hashes_to}  $1"\n')
            tool.chmod(0o755)
            env["PATH"] = f"{tool.parent}{os.pathsep}{env['PATH']}"
            if sha is None:
                args[1] = ""  # an empty argument selects the default table
        return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)

    def test_reproduced_result_passes_with_the_recorded_flags(self):
        res = self._run()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("PASS: official 3-salt result reproduced", res.stdout)
        self.assertIn(SHA, res.stdout)
        argv = (self.dir / "argv").read_text()
        self.assertIn("--brot 8 --batch-size auto --ancillas auto --gauge global "
                      "--loader linear --kickmix official --salts ,noetl-s1,noetl-s2", argv)

    def test_unary_opt_out_and_the_older_table_use_the_unary_loader(self):
        res = self._run(UNARY_GOOD, extra_env={"LOADER": "unary"}, work=self.dir / "u")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("--loader unary", (self.dir / "argv").read_text())
        res = self._run(GOOD, extra_env={"LOADER": "unary"}, work=self.dir / "u2")
        self.assertEqual(res.returncode, 1, res.stdout)
        res = self._run(C36_GOOD, sha=C36_TABLE, table_hashes_to=C36_TABLE, work=self.dir / "c")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("--loader unary", (self.dir / "argv").read_text())
        res = self._run(extra_env={"LOADER": "binary"}, work=self.dir / "b")
        self.assertEqual(res.returncode, 2, res.stdout)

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

    def test_default_table_is_g94(self):
        res = self._run(table_hashes_to=G94_TABLE, work=self.dir / "w")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn(f"table sha256 OK: {G94_TABLE}", res.stdout)
        res = self._run(table_hashes_to=C36_TABLE, work=self.dir / "w2")
        self.assertEqual(res.returncode, 2, res.stdout)

    def test_previous_c36_table_is_selected_by_its_sha(self):
        kw = {"sha": C36_TABLE, "table_hashes_to": C36_TABLE}
        res = self._run(C36_GOOD, work=self.dir / "ok", **kw)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        for i, bad in enumerate((GOOD, {**C36_GOOD, "score": C36_SCORE + 0.5},
                                 {**C36_GOOD, "scores": [C36_SCORE + 0.5] * 3})):
            with self.subTest(case=i):
                res = self._run(bad, work=self.dir / f"w{i}", **kw)
                self.assertEqual(res.returncode, 1, res.stdout)

    def test_environment_overrides_the_recorded_values(self):
        env = {"EXPECTED_SCORE": repr(C36_SCORE), "EXPECTED_SUBMISSION_SHA256": C36_SHA}
        res = self._run(C36_GOOD, extra_env=env)
        self.assertEqual(res.returncode, 0, res.stderr)
        res = self._run(GOOD, extra_env=env, work=self.dir / "w")
        self.assertEqual(res.returncode, 1, res.stdout)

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
