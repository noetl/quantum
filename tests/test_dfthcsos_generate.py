"""tasks/dfthcsos/generate.py fails closed (fake verifiers, a tiny fake baseline)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / "tasks" / "dfthcsos" / "generate.py"


def _module():
    spec = importlib.util.spec_from_file_location("dfthcsos_generate", GENERATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_data(root: Path, status: str, log: Path, bad_sha: bool = False) -> Path:
    script = root / OFFICIAL_SCRIPTS["dfthcsos"]
    script.parent.mkdir(parents=True)
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from vqcc.dfthcsos_submission import submission_sha256\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[2:]) + '\\n')\n"
        f"status = {status!r}\n"
        f"sha = 'bad' if {bad_sha!r} else submission_sha256(sys.argv[1])\n"
        "print(json.dumps({'status': status, 'score': 1000.0, 'lambda_eff': 50.0,\n"
        "                  'toffoli_count': 7.0, 'num_qubits': 9, 'submission_sha256': sha,\n"
        "                  'metrics': {'Lambda': 1.0, 'E_gap': 2.0}, 'resources': {},\n"
        "                  'angle_words': [[1]]}))\n"
        "sys.exit(0 if status == 'PASS' else 1)\n", encoding="utf-8")
    (root / FIXTURE_MARKER).write_text("fixture\n", encoding="utf-8")
    kx = root / "kickmix"
    kx.mkdir()
    (kx / "kickmix.py").write_text("VERSION = 'stub'\n", encoding="utf-8")
    base = root / "sample_submission" / "dfthcsos"
    base.mkdir(parents=True)
    rng = np.random.default_rng(0)
    edges = np.array([[i, i + 1] for i in range(75)], dtype=np.int64)
    np.savez(base / "submission.npz",
             U=rng.normal(size=(2, 3, 76)).astype(np.float32),
             W=rng.normal(size=(2, 3, 4)).astype(np.float32),
             H2_I=rng.normal(size=(2, 4)).astype(np.float32),
             H1_I=np.float32(1.0), Hsym_lower=rng.normal(size=2926).astype(np.float32),
             tree_edges=edges, angle_words=rng.integers(0, 4096, size=(82, 75)))
    return root


@unittest.skipIf(km is None, "kickmix is not installed")
class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.module = _module()

    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.module.main(argv)
        return code, out.getvalue()

    def test_refuses_without_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, text = self._run(["--data-dir", str(Path(tmp) / "nope"),
                                    "--out", str(Path(tmp) / "out")])
            self.assertEqual(code, 2)
            self.assertIn("blocked", text)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_refuses_when_the_verifier_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "FAIL", tmp / "calls.log")
            target = tmp / "outdir" / "dfthcsos"
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--salts", ",s1"])
            self.assertEqual(code, 1)
            self.assertFalse(target.parent.exists())
            self.assertEqual(len((tmp / "calls.log").read_text().splitlines()), 1)

    def test_refuses_on_submission_sha_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log", bad_sha=True)
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d")])
            self.assertEqual(code, 1)
            self.assertIn("submission_sha256", text)
            self.assertFalse((tmp / "o").exists())

    def test_writes_only_after_every_salt_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            target = tmp / "out" / "dfthcsos"  # fixture data -> forced to a .dev directory
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--salts", ",s1,s2"])
            self.assertEqual(code, 0)
            self.assertFalse(target.exists())
            dev = tmp / "out" / "dfthcsos.dev"
            names = sorted(p.name for p in dev.iterdir())
            self.assertEqual(names, sorted([f"angle_k_{k}.kmb" for k in range(10)]
                                           + ["submission.npz"]))
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 3)
            self.assertNotIn("--salt", calls[0])
            self.assertIn("--salt s2", calls[2])
            report = json.loads((tmp / "out" / "dfthcsos.dev.report.json").read_text())
            self.assertFalse(report["official_full"])
            self.assertEqual(report["scores"], [1000.0] * 3)
            self.assertAlmostEqual(report["ratio_vs_reference"], 3355599588.3155375 / 1000.0)
            self.assertNotIn("angle_words", report["runs"][0])
            self.assertEqual(report["params"]["circuits"], 10)
            with zipfile.ZipFile(dev / "submission.npz") as z:
                self.assertEqual(sorted(z.namelist()), sorted(
                    f"{k}.npy" for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")))
            circuit = km.Circuit.from_file(str(dev / "angle_k_0.kmb"), format="kmb")
            self.assertEqual(len(circuit.register_data["selection"]), 7)  # 82 addresses
            self.assertEqual(len(circuit.register_data["word_7"]), 12)
            self.assertEqual([p.name for p in (tmp / "out").iterdir() if p.suffix == ".part"], [])
            # an existing output is not replaced without --overwrite
            code, text = self._run(["--data-dir", str(data), "--out", str(target),
                                    "--salts", ","])
            self.assertEqual(code, 2)
            self.assertIn("exists", text)

    def test_reduced_shots_forwarded_and_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                 "--shots-per-address", "4", "--salts", ""])
            self.assertEqual(code, 0)
            self.assertIn("--shots-per-address 4", log.read_text())
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            self.assertTrue(report["reduced_run"])

    def test_cap_refusal_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                    "--batch-size", "11"])  # 7 + 132 > 128
            self.assertEqual(code, 2)
            self.assertIn("refused", text)
            self.assertFalse((tmp / "o").exists())

    def test_baseline12_needs_brot_12(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                    "--brot", "13"])
            self.assertEqual(code, 2)
            self.assertIn("baseline12", text)
            self.assertFalse((tmp / "o").exists())

    def test_probe_failure_refuses_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "kickmix" / "kickmix.py").write_text("raise ImportError('wrong arch')\n")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "d")])
            self.assertEqual(code, 2)
            self.assertIn("refused", text)
            self.assertFalse((tmp / "out").exists())


if __name__ == "__main__":
    unittest.main()
