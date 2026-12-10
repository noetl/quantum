"""tasks/dqi/generate.py fails closed (fake verifiers, small instance)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / "tasks" / "dqi" / "generate.py"
SMALL = ["--m", "15", "--n", "6", "--degree", "4", "--inverse", "kickmix"]


def _module():
    spec = importlib.util.spec_from_file_location("dqi_generate", GENERATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_data(root: Path, status: str, log: Path) -> Path:
    script = root / OFFICIAL_SCRIPTS["dqi"]
    script.parent.mkdir(parents=True)
    script.write_text(
        "import json, os, sys\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[2:]) + '\\n')\n"
        f"status = {status!r}\n"
        "print(json.dumps({'status': status, 'score': 1000.0, 'num_qubits': 1}))\n"
        "sys.exit(0 if status == 'PASS' else 1)\n", encoding="utf-8")
    (root / FIXTURE_MARKER).write_text("fixture\n", encoding="utf-8")
    kx = root / "kickmix"
    kx.mkdir()
    (kx / "kickmix.py").write_text("VERSION = 'stub'\n", encoding="utf-8")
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
                                    "--out", str(Path(tmp) / "dqi.kmb")])
            self.assertEqual(code, 2)
            self.assertIn("blocked", text)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_refuses_when_the_verifier_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "FAIL", tmp / "calls.log")
            target = tmp / "outdir" / "dqi.dev.kmb"
            code, _ = self._run(["--data-dir", str(data), "--out", str(target), *SMALL,
                                 "--num-shots", "256", "--salts", ",s1"])
            self.assertEqual(code, 1)
            self.assertFalse(target.exists())
            self.assertFalse(target.parent.exists())
            self.assertEqual(len((tmp / "calls.log").read_text().splitlines()), 1)

    def test_writes_only_after_every_salt_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            target = tmp / "out" / "dqi.kmb"  # reduced -> forced to a .dev.kmb name
            code, _ = self._run(["--data-dir", str(data), "--out", str(target), *SMALL,
                                 "--num-shots", "256", "--salts", ",s1,s2"])
            self.assertEqual(code, 0)
            self.assertFalse(target.exists())
            dev = tmp / "out" / "dqi.dev.kmb"
            self.assertTrue(dev.is_file())
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 3)
            self.assertNotIn("--salt", calls[0])
            self.assertIn("--salt s2", calls[2])
            self.assertTrue(all("--m 15" in c and "--num-shots 256" in c for c in calls))
            report = json.loads((tmp / "out" / "dqi.dev.report.json").read_text())
            self.assertFalse(report["official_full"])
            self.assertEqual(report["scores"], [1000.0] * 3)
            self.assertAlmostEqual(report["improvement_vs_reference"], 24439466758900.453 / 1000.0)
            circuit = km.Circuit.from_file(str(dev), format="kmb")
            self.assertEqual(len(circuit.register_data), 6 + 15)
            self.assertEqual([p.name for p in (tmp / "out").iterdir() if p.suffix == ".part"], [])

    def test_probe_failure_refuses_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "kickmix" / "kickmix.py").write_text("raise ImportError('wrong arch')\n")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "d.kmb")])
            self.assertEqual(code, 2)
            self.assertIn("refused", text)
            self.assertFalse((tmp / "out").exists())


@unittest.skipIf(km is None, "kickmix is not installed")
class DecoderOptionTests(unittest.TestCase):
    """BM flags build the BM decoder (never pmjb with the flag ignored); conflicting or
    unsupported decoder options are refused before anything is built or written."""

    def setUp(self):
        self.module = _module()

    def params(self, *argv):
        m = self.module
        return m.params_from_args(m.build_parser().parse_args(list(argv)))

    def test_default_is_gu_and_pmjb_has_no_bm_fields(self):
        self.assertEqual(self.params().decoder_impl, "gu")           # the default since gu7
        p = self.params("--decoder", "pmjb")
        self.assertEqual(p.decoder_impl, "pmjb")
        v = p.variant()
        self.assertEqual((v["decoder"], v["pmjb_m"]), ("pmjb", 5))
        for k in ("bm", "bm_bound", "omega_inverse", "bm_depth", "bm_dslack", "bm_sslack", "bm_dbits"):
            self.assertNotIn(k, v)

    def test_bennett_refuses_slotfree_flags(self):
        for argv in (["--bm", "bennett", "--bm-depth", "1"], ["--bm", "bennett", "--bm-dbits", "7"],
                     ["--bm", "bennett", "--bm-depth", "exact"], ["--bm", "bennett", "--bm-exact"]):
            with self.assertRaises(ValueError):
                self.params(*argv)
        self.assertEqual(self.params("--bm", "bennett").decoder_impl, "bm")

    def test_bm_flags_select_bm(self):
        for argv, depth, dbits in ((["--bm-depth", "exact"], 34, 7),
                                   (["--bm-depth", "1"], 1, 7),
                                   (["--bm-dbits", "exact"], 1, None),
                                   (["--bm-exact"], 34, None),
                                   (["--bm", "slotfree"], 1, 7),
                                   (["--decoder", "bm"], 1, 7)):
            p = self.params(*argv)
            self.assertEqual(p.decoder_impl, "bm", argv)
            v = p.variant()
            self.assertEqual((v["decoder"], v["bm"], v["bm_depth"], v["bm_dbits"]),
                             ("bm", "slotfree", depth, dbits), argv)
            self.assertNotIn("pmjb_m", v)
        v = self.params("--bm", "bennett").variant()
        self.assertEqual((v["decoder"], v["bm"]), ("bm", "bennett"))
        self.assertNotIn("bm_depth", v)

    def test_pmjb_m(self):
        self.assertEqual(self.params("--pmjb-m", "4").variant()["pmjb_m"], 4)
        self.assertEqual(self.params("--decoder", "pmjb", "--pmjb-m", "22").pmjb_m, 22)

    def test_pmjb_rev_and_qcap(self):
        from vqcc.dqi_circuit import ROUND5, DqiParams
        p = self.params()
        self.assertEqual((p.pmjb_rev, p.pmjb_qcap), (6, 1048))
        self.assertEqual(self.params("--pmjb-rev", "5"), DqiParams(**ROUND5))
        self.assertEqual(self.params("--pmjb-qcap", "1050").pmjb_qcap, 1050)
        self.assertIsNone(self.params("--pmjb-qcap", "none").pmjb_qcap)
        self.assertEqual(self.params("--pmjb-rev", "6", "--pmjb-qcap", "none").pmjb_rev, 6)

    def test_conflicts_and_bad_values_are_refused(self):
        for argv in (["--decoder", "pmjb", "--bm-depth", "2"],
                     ["--decoder", "pmjb", "--bm-exact"],
                     ["--decoder", "pmjb", "--bm", "bennett"],
                     ["--decoder", "bm", "--pmjb-m", "4"],
                     ["--bm-dbits", "8", "--pmjb-m", "4"],
                     ["--pmjb-m", "4", *SMALL],
                     ["--decoder", "bm", "--pmjb-rev", "5"], ["--pmjb-qcap", "1048", *SMALL],
                     ["--pmjb-rev", "5", "--pmjb-qcap", "1048"], ["--pmjb-qcap", "low"],
                     ["--bm-depth", "2", "--pmjb-qcap", "none"],
                     ["--bm-depth", "deep"],
                     ["--pmjb-m", "0"], ["--pmjb-m", "-3"], ["--pmjb-m", "1"],
                     ["--pmjb-m", "8"], ["--pmjb-m", "10"], ["--pmjb-m", "23"], ["--pmjb-m", "33"]):
            with self.assertRaises(ValueError, msg=argv):
                self.params(*argv)

    def test_main_refuses_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            for argv in (["--pmjb-m", "0"], ["--decoder", "pmjb", "--bm-depth", "exact"]):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = self.module.main(["--data-dir", str(data), "--out",
                                             str(tmp / "out" / "d.kmb"), *argv])
                self.assertEqual(code, 2, argv)
                self.assertIn("refused", out.getvalue())
            self.assertFalse((tmp / "out").exists())
            self.assertFalse((tmp / "calls.log").exists())


if __name__ == "__main__":
    unittest.main()
