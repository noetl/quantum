"""tasks/dfthcsos/generate.py fails closed (fake verifiers, a tiny fake baseline)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock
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


def _fake_data(root: Path, status: str, log: Path, bad_sha: bool = False,
               corrupt: bool = False, no_words: bool = False) -> Path:
    script = root / OFFICIAL_SCRIPTS["dfthcsos"]
    script.parent.mkdir(parents=True)
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        f"sys.path.insert(0, {str(Path(km.__file__).resolve().parent) if km else ''!r})\n"
        "import numpy as np\n"
        "from dfthcsos_recover_fixture import recover_words\n"
        "from vqcc.dfthcsos_submission import submission_sha256\n"
        "with np.load(sys.argv[1] + '/submission.npz') as z:\n"
        "    rows = 76 + z['W'].shape[0] * z['W'].shape[1]\n"
        "words = recover_words(sys.argv[1], rows)\n"
        f"if {corrupt!r}:\n"
        "    words[3, 7] ^= 1\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[2:]) + '\\n')\n"
        f"status = {status!r}\n"
        f"sha = 'bad' if {bad_sha!r} else submission_sha256(sys.argv[1])\n"
        f"extra = {{}} if {no_words!r} else {{'angle_words': words.tolist()}}\n"
        "print(json.dumps({'status': status, 'score': 1000.0, 'lambda_eff': 50.0,\n"
        "                  'toffoli_count': 7.0, 'num_qubits': 9, 'submission_sha256': sha,\n"
        "                  'metrics': {'Lambda': 1.0, 'E_gap': 2.0}, 'resources': {},\n"
        "                  **extra}))\n"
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

    def _official_data(self, tmp):
        """Fake data whose files match (fake) pins, with the launch/probe helpers stubbed."""

        data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
        (data / FIXTURE_MARKER).unlink()
        so = data / "kickmix" / "kickmix.so"
        so.write_bytes(b"fake-so")
        pins = {}
        for rel in self.module.OFFICIAL_VERIFIER_FILES:
            f = data / "verifiers" / rel
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(f"# {rel}\n", encoding="utf-8")
            pins[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
        m = self.module
        saved = (m.OFFICIAL_VERIFIER_FILES, m.OFFICIAL_KICKMIX_SHA256, m.launch_env,
                 m.probe_kickmix, m.builder_kickmix_reason)
        m.OFFICIAL_VERIFIER_FILES = pins
        m.OFFICIAL_KICKMIX_SHA256 = hashlib.sha256(b"fake-so").hexdigest()
        m.launch_env = lambda root, script, official: (root, dict(__import__("os").environ))
        m.probe_kickmix = lambda cwd, env, root: (str(so), None)
        m.builder_kickmix_reason = lambda so_path, sha: None

        def restore():
            (m.OFFICIAL_VERIFIER_FILES, m.OFFICIAL_KICKMIX_SHA256, m.launch_env,
             m.probe_kickmix, m.builder_kickmix_reason) = saved

        self.addCleanup(restore)
        return data, pins

    def _official_run(self, tmp, data):
        out = tmp / "out" / "dfthcsos"
        code, text = self._run(["--data-dir", str(data), "--out", str(out), "--salts", "",
                                "--loader", "unary"])
        self.assertEqual(code, 0, text)
        for path in (out, out.with_name("dfthcsos.dev")):
            if path.exists():
                rep = json.loads(path.with_name(path.name + ".report.json").read_text())
                return path, rep
        self.fail("no output written")

    def test_official_full_when_every_pin_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, _ = self._official_data(tmp)
            path, rep = self._official_run(tmp, data)
            self.assertEqual(path.name, "dfthcsos")
            self.assertTrue(rep["official_full"])
            self.assertEqual(rep["not_official_reasons"], [])

    def test_each_pin_mismatch_is_a_dev_run_with_its_reason(self):
        for rel in self.module.OFFICIAL_VERIFIER_FILES:
            with self.subTest(verifier_file=rel), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                data, pins = self._official_data(tmp)
                self.module.OFFICIAL_VERIFIER_FILES = {**pins, rel: "0" * 64}
                path, rep = self._official_run(tmp, data)
                self.assertEqual(path.name, "dfthcsos.dev")
                self.assertFalse(rep["official_full"])
                self.assertEqual(len(rep["not_official_reasons"]), 1)
                self.assertIn(f"verifier file {rel} sha256", rep["not_official_reasons"][0])
        with self.subTest(kickmix="sha"), tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, _ = self._official_data(tmp)
            self.module.OFFICIAL_KICKMIX_SHA256 = "0" * 64
            path, rep = self._official_run(tmp, data)
            self.assertEqual(path.name, "dfthcsos.dev")
            self.assertEqual(len(rep["not_official_reasons"]), 1)
            self.assertIn("kickmix.so sha256 mismatch", rep["not_official_reasons"][0])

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

    # --- --loader linear (opt-in) --------------------------------------------------------------

    def _gen(self, tmp, data, name, extra):
        out = tmp / "o" / name
        code, text = self._run(["--data-dir", str(data), "--out", str(out), "--salts", ""]
                               + extra)
        self.assertEqual(code, 0, text)
        dev = out.with_name(name + ".dev")
        return dev, json.loads(dev.with_name(dev.name + ".report.json").read_text()), text

    def test_default_loader_is_linear(self):
        self.assertEqual(self.module.LOADERS[-1], "linear")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            argv = ["--batch-size", "5", "--linloader-tries", "1"]
            _, rep_d, text = self._gen(tmp, data, "d", argv)
            _, rep_l, _ = self._gen(tmp, data, "l", ["--loader", "linear"] + argv)
            self.assertEqual(rep_d["params"]["loader"], "linear")
            self.assertIsNotNone(rep_d["linear_loader"])
            self.assertEqual(rep_d["file_sha256"], rep_l["file_sha256"])
            self.assertEqual(rep_d["submission_sha256"], rep_l["submission_sha256"])
            self.assertIn("loaded words == final words", text)
            # jobs default to min(cpu count, 12) and, like tries and seed, are never a refusal
            self.assertEqual(rep_d["linear_loader"]["seed"], 0)

    def test_unary_opt_out_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            _, rep_u, _ = self._gen(tmp, data, "u", ["--loader", "unary"])
            _, rep_v, _ = self._gen(tmp, data, "v", ["--loader", "unary"])
            self.assertEqual(rep_u["params"]["loader"], "unary")
            self.assertIsNone(rep_u["linear_loader"])
            self.assertEqual(rep_u["file_sha256"], rep_v["file_sha256"])
            self.assertEqual(rep_u["submission_sha256"], rep_v["submission_sha256"])
            self.assertIn("kept_levels", rep_u["loaders"][0])

    def test_linear_loader_auto_j_loads_the_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            argv = ["--loader", "linear", "--batch-size", "auto", "--linloader-tries", "1"]
            dev, rep, text = self._gen(tmp, data, "lin", argv)
            self.assertIn("linear loader picked", text)
            j = rep["params"]["batch_size"]
            self.assertIn(j, (4, 5))
            self.assertEqual(rep["params"]["loader"], "linear")
            lin = rep["linear_loader"]
            self.assertEqual(lin["j_candidates"], [4, 5])
            self.assertEqual(lin["orders"], ["given"])  # --words paths keep the given order
            self.assertEqual(lin["bilinear_d"], 0)
            best = min(c["product"] for c in lin["candidates"])
            self.assertEqual(lin["chosen"]["product"], best)
            self.assertEqual(lin["chosen"]["J"], j)
            k = -(-75 // j)
            self.assertEqual(rep["params"]["circuits"], k)
            self.assertEqual([f["seed"] for f in rep["loaders"]], [1000 * i for i in range(k)])
            self.assertEqual(rep["params"]["max_anc"], 128 - 7 - 12 * j)
            # deterministic: a second run (other job count) writes the same files
            _, rep2, _ = self._gen(tmp, data, "lin2", argv + ["--linloader-jobs", "2"])
            self.assertEqual(rep2["file_sha256"], rep["file_sha256"])
            # the files XOR-load the baseline words batch by batch
            with np.load(data / "sample_submission" / "dfthcsos" / "submission.npz") as z:
                words = np.asarray(z["angle_words"], dtype=np.int64)
            pad = np.zeros((words.shape[0], k * j), dtype=np.int64)
            pad[:, :75] = words
            circ = [km.Circuit.from_file(str(dev / f"angle_k_{i}.kmb"), format="kmb")
                    for i in (0, 1)]
            rows, n = words.shape[0], 7
            sim = km.Simulator(batch_size=rows, debug_print=False, seed=1)
            sim.use_same_registers_as(circ[0])
            regs = circ[0].register_data
            addr = np.arange(rows)
            sim.write_across_shots(regs["selection"],
                                   ((addr[None, :] >> np.arange(n)[:, None]) & 1).astype(bool))
            for i, c in enumerate(circ):
                self.assertLessEqual(c.num_qubits, 128)
                sim.do(c)
                self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
                for jj in range(j):
                    got = (1 << np.arange(12)) @ sim.read_across_shots(
                        regs[f"word_{jj}"]).astype(np.int64)
                    self.assertTrue(np.array_equal(got, pad[:, i * j + jj]), (i, jj))

    def test_linear_loader_bilinear_d_recorded_and_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            argv = ["--loader", "linear", "--batch-size", "5", "--linloader-tries", "1",
                    "--linloader-bilinear-d", "3"]
            _, rep, text = self._gen(tmp, data, "linb", argv)
            self.assertEqual(rep["linear_loader"]["bilinear_d"], 3)
            self.assertNotIn("refused", text)

    def test_linear_loader_bilinear_d_cap_boundary(self):
        # 24 passes the cap validation (planning is stubbed: d=24 is far too slow to run here).
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            from vqcc import dfthcsos_linloader as ll
            class PlanningReached(Exception):  # not in generate.py's except tuple, so it propagates
                pass

            stop = PlanningReached("planning reached")
            with mock.patch.object(ll, "plan_family", side_effect=stop):
                with self.assertRaises(PlanningReached) as cm:
                    self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                               "--loader", "linear", "--batch-size", "5",
                               "--linloader-bilinear-d", "24"])
            self.assertIs(cm.exception, stop)

    def test_linloader_library_rejects_bilinear_d_above_cap(self):
        from vqcc import dfthcsos_linloader as ll
        from vqcc import dfthcsos_mcsearch as ms
        cap = ms.MAX_BILINEAR_D
        with self.assertRaises(ValueError):
            ll.construct(np.zeros((16, 1), dtype=np.uint8), 4, 4, bilinear_d=cap + 1)
        with self.assertRaises(ValueError):
            ll.plan_family(np.zeros((16, 2), dtype=np.int64), 1, 2, bilinear_d=cap + 1)

    def test_linear_loader_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            for argv, why in ((["--loader", "linear", "--ancillas", "9"], "pool"),
                              (["--loader", "unary", "--linloader-tries", "2"], "need --loader linear"),
                              (["--loader", "unary", "--linloader-seed", "3"],
                               "need --loader linear"),
                              (["--loader", "unary", "--linloader-seed", "0"],
                               "need --loader linear"),
                              (["--loader", "unary", "--linloader-jobs", "1"],
                               "need --loader linear"),
                              (["--loader", "unary", "--linloader-jobs", "2"],
                               "need --loader linear"),
                              (["--loader", "unary", "--linloader-bilinear-d", "0"],
                               "need --loader linear"),
                              (["--loader", "unary", "--linloader-bilinear-d", "3"],
                               "need --loader linear"),
                              (["--loader", "linear", "--linloader-bilinear-d", "-1"], ">= 0"),
                              (["--loader", "linear", "--linloader-bilinear-d", "25"], "<= 24"),
                              (["--loader", "linear", "--linloader-bilinear-d", "100"], "<= 24"),
                              (["--loader", "linear", "--linloader-tries", "0"], ">= 1"),
                              (["--loader", "linear", "--batch-size", "11"], "no pool")):
                with self.subTest(argv=argv):
                    code, text = self._run(["--data-dir", str(data), "--out",
                                            str(tmp / "o" / "d")] + argv)
                    self.assertEqual(code, 2, text)
                    self.assertIn(why, text)
                    self.assertFalse((tmp / "o").exists())

    def test_loaded_words_must_equal_the_intended_words(self):
        # the official verifier scores whatever clean words the circuits load; the generator
        # compares the recovered angle_words with its own final words and fails closed
        for argv in ([], ["--loader", "linear", "--batch-size", "5", "--linloader-tries", "1"]):
            with self.subTest(argv=argv), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                data = _fake_data(tmp / "data", "PASS", tmp / "calls.log", corrupt=True)
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                        "--salts", ""] + argv)
                self.assertEqual(code, 1, text)
                self.assertIn("load different words than intended at 1 entries", text)
                self.assertIn("row 3, angle 7", text)
                self.assertIn("Nothing was written", text)
                self.assertFalse((tmp / "o").exists())

    def test_missing_loaded_words_fail_closed(self):
        # no angle_words in the payload and no official package to recover them with
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log", no_words=True)
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                    "--salts", ""])
            self.assertEqual(code, 1, text)
            self.assertIn("could not recover the loaded words", text)
            self.assertFalse((tmp / "o").exists())

    def test_words_mismatch_reasons(self):
        mm = self.module._words_mismatch
        w = np.arange(12).reshape(3, 4)
        self.assertIsNone(mm(w.tolist(), w))
        self.assertIn("no angle_words", mm(None, w))
        self.assertIn("shape", mm([[1]], w))
        self.assertIn("not an integer", mm([["a"]], w))
        got = w.copy()
        got[2, 1] += 1
        self.assertIn("row 2, angle 1", mm(got.tolist(), w))

    def test_linear_loader_ordered_branch_loads_the_permuted_words(self):
        # --address-order optimize: when the reordered rows win, the circuits are built on the
        # permuted words, the weights are permuted the same way, and the (fixture) verifier's
        # recovered words equal them (the generator's guard); `given` words would differ
        import vqcc.dfthcsos_linloader as ll

        table = self._table(brot=10, seed=7)
        table["words"][76:][np.random.default_rng(1).random((6, 75)) < 0.7] = 0
        real_price, calls = ll.price, []

        def price(plan, heur):
            pr = real_price(plan, heur)
            calls.append(pr["product"])
            if len(calls) % 2 == 0:  # candidates come as (given, ordered) for a fixed J
                pr["product"] = pr["product"] - 1e12
            return pr

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            path = tmp / "fac.npz"
            np.savez(path, angle_words=table["words"], tree_edges=table["tree_edges"],
                     W=table["W"], H2_I=table["H2_I"], U=np.zeros((2, 3, 76), np.float32),
                     H1_I=np.float32(0.0), brot=np.int64(10))
            ll.price = price
            try:
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                        "--factorization", str(path), "--brot", "10",
                                        "--loader", "linear", "--batch-size", "5",
                                        "--linloader-tries", "1", "--salts", ""])
            finally:
                ll.price = real_price
            self.assertEqual(code, 0, text)
            self.assertEqual(len(calls), 2, text)
            rep = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            ao = rep["address_order"]
            self.assertEqual((ao["mode"], ao["decided_by"], ao["kept"]),
                             ("optimize", "linear-measured", "ordered"))
            self.assertEqual(rep["linear_loader"]["chosen"]["order"], "ordered")
            self.assertFalse(any("skipped" in c for c in rep["linear_loader"]["candidates"]))
            with np.load(tmp / "o" / "d.dev" / "submission.npz") as z:
                w_sub = np.asarray(z["W"])
            self.assertFalse(np.array_equal(w_sub, table["W"]))  # the weights were permuted
            self.assertEqual(sorted(map(tuple, w_sub.reshape(-1, 4).tolist())),
                             sorted(map(tuple, table["W"].reshape(-1, 4).tolist())))
            # the fixture verifier recovered words from the circuits; the guard compared them
            # with the permuted words, and those are not the given rows
            from tests.dfthcsos_recover_fixture import recover_words
            got = recover_words(tmp / "o" / "d.dev", 82)
            self.assertFalse(np.array_equal(got, table["words"]))
            self.assertEqual(sorted(map(tuple, got.tolist())),
                             sorted(map(tuple, table["words"].tolist())))
            sub_fp = rep["submitted_weights_sha256"]
            self.assertNotEqual(sub_fp, rep["words_table"]["weights_sha256"])

    # --- word tables: codex (stubbed build_table), --words-npz, auto (J, ancillas) ------------

    def _table(self, brot=12, seed=3, rows=82):
        rng = np.random.default_rng(seed)
        return {"words": rng.integers(0, 1 << brot, size=(rows, 75)),
                "tree_edges": np.array([[i, i + 1] for i in range(75)], dtype=np.int64),
                "W": rng.normal(size=(2, 3, 4)).astype(np.float32),
                "H2_I": rng.normal(size=(2, 4)).astype(np.float32),
                "metrics": {"err2_mHa": 18.1, "lambda_eff": 49.29}}

    @contextlib.contextmanager
    def _stub_words(self, table_fn):
        calls = []
        stub = types.ModuleType("vqcc.dfthcsos_words")

        def build_table(data_dir, brot, profile):
            calls.append((str(data_dir), brot, profile))
            return table_fn(brot)

        stub.build_table = build_table
        import vqcc
        saved = sys.modules.get("vqcc.dfthcsos_words", False)
        sys.modules["vqcc.dfthcsos_words"] = stub
        vqcc.dfthcsos_words = stub
        try:
            yield calls
        finally:
            if saved is False:
                sys.modules.pop("vqcc.dfthcsos_words", None)
            else:
                sys.modules["vqcc.dfthcsos_words"] = saved
            if hasattr(vqcc, "dfthcsos_words"):
                del vqcc.dfthcsos_words

    def test_words_codex_uses_build_table_and_reports_hashes(self):
        table = self._table()
        with tempfile.TemporaryDirectory() as tmp, self._stub_words(lambda b: table) as calls:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                 "--words", "codex", "--profile", "fast", "--salts", ""])
            self.assertEqual(code, 0)
            self.assertEqual(calls[0][1:], (12, "fast"))
            dev = tmp / "o" / "d.dev"
            with np.load(dev / "submission.npz") as z:
                self.assertEqual(z["U"].shape, (2, 3, 76))
                self.assertEqual(z["U"].dtype, np.float32)
                np.testing.assert_array_equal(z["W"], table["W"])
                np.testing.assert_array_equal(z["H2_I"], table["H2_I"])
                np.testing.assert_array_equal(z["tree_edges"], table["tree_edges"])
                with np.load(data / "sample_submission" / "dfthcsos" / "submission.npz") as b:
                    np.testing.assert_array_equal(z["H1_I"], b["H1_I"])
                    np.testing.assert_array_equal(z["Hsym_lower"], b["Hsym_lower"])
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            info = report["words_table"]
            self.assertEqual(info["method"], "codex")
            self.assertEqual(info["profile"], "fast")
            self.assertEqual(info["words_sha256"], hashlib.sha256(
                np.ascontiguousarray(table["words"], dtype=np.int64).tobytes()).hexdigest())
            digest = hashlib.sha256()
            for a, dt in ((table["W"], np.float32), (table["H2_I"], np.float32),
                          (table["tree_edges"], np.int64)):
                digest.update(np.ascontiguousarray(a, dtype=dt).tobytes())
            self.assertEqual(info["weights_sha256"], digest.hexdigest())
            # gauge not accepted: the submitted hashes equal the input-table hashes
            self.assertEqual(report["submitted_weights_sha256"], info["weights_sha256"])
            self.assertEqual(report["submitted_factorization_sha256"],
                             report["factorization_sha256"])
            self.assertIn("before the gauge", report["hash_scope"]["factorization_sha256"])
            self.assertIn("after the gauge", report["hash_scope"]["submitted_weights_sha256"])
            self.assertEqual(info["metrics"]["err2_mHa"], 18.1)
            # the stubbed words module has no evaluator: the gauge keeps the table, says why
            self.assertEqual(report["gauge"]["mode"], "global")
            self.assertFalse(report["gauge"]["accepted"])
            self.assertIn("skipped", report["gauge"]["reason"])
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "e"),
                                 "--words", "codex", "--profile", "fast", "--salts", "",
                                 "--gauge", "off"])
            self.assertEqual(code, 0)
            report = json.loads((tmp / "o" / "e.dev.report.json").read_text())
            self.assertEqual(report["gauge"], {"mode": "off", "accepted": False})

    def test_words_codex_fails_closed_without_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            saved = sys.modules.get("vqcc.dfthcsos_words", False)
            sys.modules["vqcc.dfthcsos_words"] = None  # makes the import raise ImportError
            try:
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                        "--words", "codex"])
            finally:
                if saved is False:
                    sys.modules.pop("vqcc.dfthcsos_words", None)
                else:
                    sys.modules["vqcc.dfthcsos_words"] = saved
            self.assertEqual(code, 2)
            self.assertIn("dfthcsos_words", text)
            self.assertFalse((tmp / "o").exists())

    def test_words_codex_rejects_bad_tables(self):
        def broken(mutate):
            def fn(brot):
                t = self._table()
                mutate(t)
                return t
            return fn

        cases = {
            "range": lambda t: t["words"].__setitem__((0, 0), 1 << 12),
            "negative": lambda t: t["words"].__setitem__((0, 0), -1),
            "rows": lambda t: t.update(words=t["words"][:-1]),
            "cols": lambda t: t.update(words=t["words"][:, :74]),
            "weights": lambda t: t.update(W=t["W"][:, :, :3]),
            "nan": lambda t: t["H2_I"].__setitem__((0, 0), np.nan),
            "tree": lambda t: t.update(tree_edges=t["tree_edges"][:74]),
            "tree_range": lambda t: t["tree_edges"].__setitem__((0, 1), 76),
            "missing": lambda t: t.pop("W"),
            "tree_dup_child": lambda t: t["tree_edges"].__setitem__((5, 1), 3),
            "tree_cycle": lambda t: t["tree_edges"].__setitem__((5, 1), 0),
            "tree_child_before_parent": lambda t: t.update(
                tree_edges=t["tree_edges"][[1, 0, *range(2, 75)]]),
        }
        for name, mutate in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp, \
                    self._stub_words(broken(mutate)):
                tmp = Path(tmp)
                data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                        "--words", "codex", "--salts", ""])
                self.assertEqual(code, 2, text)
                self.assertIn("refused", text)
                self.assertFalse((tmp / "o").exists())
                self.assertFalse((tmp / "calls.log").exists())  # the verifier never ran

    def test_words_npz_round_trip_and_brot_mismatch(self):
        table = self._table(brot=11, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            path = tmp / "words" / "b11.npz"
            path.parent.mkdir()
            np.savez(path, words=table["words"], tree_edges=table["tree_edges"],
                     W=table["W"], H2_I=table["H2_I"], brot=np.int64(11))
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                 "--words-npz", str(path), "--brot", "11", "--salts", ""])
            self.assertEqual(code, 0)
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            self.assertEqual(report["words_table"]["method"], "words-npz")
            self.assertEqual(report["words_table"]["words_npz"], str(path))
            self.assertEqual(report["params"]["brot"], 11)
            self.assertEqual(report["shape_RBC"], [2, 3, 4])
            self.assertEqual(len(report["factorization_sha256"]), 64)
            # words-npz tables are not gauged: submitted == input factorization hash
            self.assertEqual(report["submitted_factorization_sha256"],
                             report["factorization_sha256"])
            with np.load(tmp / "o" / "d.dev" / "submission.npz") as z:
                np.testing.assert_array_equal(z["W"], table["W"])
                self.assertEqual(z["U"].shape, (2, 3, 76))
            circuit = km.Circuit.from_file(str(tmp / "o" / "d.dev" / "angle_k_0.kmb"),
                                           format="kmb")
            self.assertEqual(len(circuit.register_data["word_0"]), 11)
            # a brot mismatch is refused and nothing is written
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "p" / "d"),
                                    "--words-npz", str(path), "--brot", "12"])
            self.assertEqual(code, 2)
            self.assertIn("brot", text)
            self.assertFalse((tmp / "p").exists())
            # --words-npz and --words codex are mutually exclusive
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "q" / "d"),
                                 "--words-npz", str(path), "--words", "codex", "--brot", "11"])
            self.assertEqual(code, 2)

    def test_profile_default_is_balanced_and_validated(self):
        table = self._table()
        with tempfile.TemporaryDirectory() as tmp, self._stub_words(lambda b: table) as calls:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                 "--words", "codex", "--salts", ""])
            self.assertEqual(code, 0)
            self.assertEqual(calls[0][1:], (12, "balanced"))
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            self.assertEqual(report["words_table"]["profile"], "balanced")
            self.assertEqual(report["params"]["words"], "codex")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "p" / "d"),
                                    "--words", "codex", "--profile", "default", "--salts", ""])
            self.assertEqual(code, 2)
            self.assertIn("--profile", text)
            self.assertFalse((tmp / "p").exists())
            self.assertEqual(len(calls), 1)  # the quantizer never ran

    def test_words_npz_codex_layout_and_report_source(self):
        table = self._table(brot=11, seed=5)
        extra = dict(U=np.zeros((2, 3, 76), np.float32), H1_I=np.zeros(3), Hsym_lower=np.zeros(3))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            path = tmp / "cand.npz"
            np.savez(path, angle_words=table["words"], tree_edges=table["tree_edges"],
                     W=table["W"], H2_I=table["H2_I"], brot=np.int64(11), **extra)
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                 "--words-npz", str(path), "--brot", "11", "--salts", ""])
            self.assertEqual(code, 0)
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            self.assertEqual(report["params"]["words"], "words-npz")
            self.assertEqual(report["words_table"]["method"], "words-npz")
            # both keys, equal: accepted; both keys, different: refused, nothing written
            both = tmp / "both.npz"
            np.savez(both, words=table["words"], angle_words=table["words"],
                     tree_edges=table["tree_edges"], W=table["W"], H2_I=table["H2_I"],
                     brot=np.int64(11))
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "r" / "d"),
                                 "--words-npz", str(both), "--brot", "11", "--salts", ""])
            self.assertEqual(code, 0)
            bad = tmp / "bad.npz"
            np.savez(bad, words=table["words"], angle_words=table["words"] ^ 1,
                     tree_edges=table["tree_edges"], W=table["W"], H2_I=table["H2_I"],
                     brot=np.int64(11))
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "q" / "d"),
                                    "--words-npz", str(bad), "--brot", "11", "--salts", ""])
            self.assertEqual(code, 2)
            self.assertIn("differ", text)
            self.assertFalse((tmp / "q").exists())

    def test_factorization_with_words_plans_exactly_and_orders_addresses(self):
        table = self._table(brot=10, seed=7)
        table["words"][76:][np.random.default_rng(1).random((6, 75)) < 0.7] = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            path = tmp / "fac.npz"
            np.savez(path, angle_words=table["words"], tree_edges=table["tree_edges"],
                     W=table["W"], H2_I=table["H2_I"], U=np.zeros((2, 3, 76), np.float32),
                     H1_I=np.float32(0.0), brot=np.int64(10))
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                    "--factorization", str(path), "--brot", "10",
                                    "--batch-size", "auto", "--ancillas", "auto",
                                    "--salts", "", "--loader", "unary"])
            self.assertEqual(code, 0, text)
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            self.assertEqual(report["params"]["words"], "factorization")
            self.assertEqual(report["words_table"]["method"], "factorization")
            self.assertEqual(report["words_table"]["factorization_source"], "words")
            self.assertEqual(report["plan"]["planner"], "exact")
            self.assertTrue(report["auto_prediction"][0]["exact"])
            self.assertEqual(report["params"]["batch_size"], report["auto_prediction"][0]["J"])
            self.assertEqual(report["address_order"]["mode"], "optimize")
            self.assertIn(report["address_order"]["kept"], ("given", "ordered"))
            self.assertEqual(report["gauge"]["mode"], "off")  # auto: only codex is gauged
            self.assertEqual(report["shape_RBC"], [2, 3, 4])
            k = -(-75 // report["params"]["batch_size"])
            self.assertEqual(report["params"]["circuits"], k)
            self.assertTrue((tmp / "o" / "d.dev" / f"angle_k_{k - 1}.kmb").is_file())
            # the submitted W rows follow the address order: same multiset of rows
            with np.load(tmp / "o" / "d.dev" / "submission.npz") as z:
                self.assertEqual(sorted(map(tuple, z["W"].reshape(-1, 4).tolist())),
                                 sorted(map(tuple, table["W"].reshape(-1, 4).tolist())))
            # given order and the calibrated planner on request
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "p" / "d"),
                                 "--factorization", str(path), "--brot", "10",
                                 "--batch-size", "5", "--address-order", "given",
                                 "--salts", "", "--loader", "unary"])
            self.assertEqual(code, 0)
            report = json.loads((tmp / "p" / "d.dev.report.json").read_text())
            self.assertEqual(report["address_order"], {"mode": "given"})
            with np.load(tmp / "p" / "d.dev" / "submission.npz") as z:
                np.testing.assert_array_equal(z["W"], table["W"])
            # exclusive with --words-npz / --words codex
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "q" / "d"),
                                    "--factorization", str(path), "--words-npz", str(path),
                                    "--brot", "10"])
            self.assertEqual(code, 2)
            self.assertIn("--factorization", text)
            self.assertFalse((tmp / "q").exists())

    def test_factorization_without_words_is_quantized(self):
        table = self._table(brot=9, seed=8)
        rng = np.random.default_rng(2)
        u = rng.normal(size=(2, 3, 76))
        w = rng.normal(size=(2, 3, 4))
        woff = rng.normal(size=(2, 4))
        calls = []
        stub = types.ModuleType("vqcc.dfthcsos_words")

        def build_table(data_dir, brot, profile, factorization=None, tree_edges=None):
            calls.append((brot, profile, factorization, tree_edges))
            return table

        stub.build_table = build_table
        import vqcc
        saved = sys.modules.get("vqcc.dfthcsos_words", False)
        sys.modules["vqcc.dfthcsos_words"] = stub
        vqcc.dfthcsos_words = stub
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
                path = tmp / "state.npz"
                np.savez(path, U=u, w=w, Woff=woff)  # research coordinates, no words, no tree
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                        "--factorization", str(path), "--brot", "9",
                                        "--batch-size", "8", "--salts", ""])
                self.assertEqual(code, 0, text)
                brot, profile, fac, tree = calls[0]
                self.assertEqual((brot, profile, tree), (9, "thorough", None))
                np.testing.assert_allclose(fac["Woff"], woff)
                np.testing.assert_allclose(fac["w"], w)
                report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
                self.assertEqual(report["words_table"]["factorization_source"], "quantized")
                self.assertEqual(report["words_table"]["profile"], "thorough")
                bad = tmp / "bad.npz"
                np.savez(bad, w=w, Woff=woff)  # nothing to quantize
                code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "p" / "d"),
                                        "--factorization", str(bad), "--brot", "9"])
                self.assertEqual(code, 2)
                self.assertIn("neither words nor U", text)
        finally:
            if saved is False:
                sys.modules.pop("vqcc.dfthcsos_words", None)
            else:
                sys.modules["vqcc.dfthcsos_words"] = saved
            if hasattr(vqcc, "dfthcsos_words"):
                del vqcc.dfthcsos_words

    def test_auto_batch_and_ancillas(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "d"),
                                    "--batch-size", "auto", "--ancillas", "auto",
                                    "--salts", "", "--loader", "unary"])
            self.assertEqual(code, 0, text)
            self.assertIn("predicted", text)
            self.assertIn("pred T*Q", text)
            report = json.loads((tmp / "o" / "d.dev.report.json").read_text())
            params = report["params"]
            self.assertEqual(params["batch_size"], report["auto_prediction"][0]["J"])
            self.assertEqual(params["max_anc"], report["auto_prediction"][0]["anc"])
            self.assertEqual(params["circuits"], -(-75 // params["batch_size"]))
            # explicit values keep working next to auto
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "p" / "d"),
                                 "--batch-size", "8", "--ancillas", "auto", "--salts", "",
                                 "--loader", "unary"])
            self.assertEqual(code, 0)
            report = json.loads((tmp / "p" / "d.dev.report.json").read_text())
            self.assertEqual(report["params"]["batch_size"], 8)
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "r" / "d"),
                                    "--batch-size", "many"])
            self.assertEqual(code, 2)
            self.assertFalse((tmp / "r").exists())

    def test_probe_failure_refuses_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "kickmix" / "kickmix.py").write_text("raise ImportError('wrong arch')\n")
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "d")])
            self.assertEqual(code, 2)
            self.assertIn("refused", text)
            self.assertFalse((tmp / "out").exists())


class CTruncateArgumentTests(unittest.TestCase):
    """Refusals happen before any data is touched (no data dir needed)."""

    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = _module().main(argv)
        return code, out.getvalue()

    def test_c_truncate_needs_codex_words(self):
        for extra in ([], ["--words", "nearest"], ["--words", "codex", "--words-npz", "x.npz"]):
            code, text = self._run(["--c-truncate", "30", *extra])
            self.assertEqual(code, 2)
            self.assertIn("--c-truncate needs --words codex", text)

    def test_c_truncate_values_validated(self):
        code, text = self._run(["--words", "codex", "--c-truncate", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--c-truncate must be >= 1", text)
        code, text = self._run(["--words", "codex", "--c-truncate", "5", "--c-refit-iters", "-1"])
        self.assertEqual(code, 2)
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                self._run(["--words", "codex", "--c-truncate", "thirty"])

    def test_save_table_must_be_outside_repo_or_under_submissions(self):
        code, text = self._run(["--words", "codex", "--save-table",
                                str(ROOT / "tasks" / "table.npz")])
        self.assertEqual(code, 2)
        self.assertIn("not under submissions/", text)
        with tempfile.TemporaryDirectory() as tmp:  # outside the repo: passes this check
            code, text = self._run(["--data-dir", str(Path(tmp) / "nope"), "--save-table",
                                    str(Path(tmp) / "t.npz")])
            self.assertEqual(code, 2)
            self.assertIn("blocked", text)  # got past --save-table to the data check

    def test_save_table_refuses_output_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "subs" / "dfthcsos"  # does not exist yet (fresh run)
            dev = out.with_name(out.name + ".dev")
            clashes = [out, out / "submission.npz", out / "ANGLE_0.npy",
                       out.with_name(out.name + ".report.json"),
                       dev, dev / "submission.npz", dev / "ANGLE_0.npy",
                       dev.with_name(dev.name + ".report.json"),
                       out.with_name(out.name + ".part") / "submission.npz",
                       out.with_name(out.name + ".old"),
                       out.with_name(out.name + ".old") / "submission.npz",
                       out.with_name(out.name + ".report.json.part"),
                       Path(tmp) / "subs" / "x" / ".." / "dfthcsos" / "submission.npz"]
            for st in clashes:
                with self.subTest(save_table=str(st)):
                    code, text = self._run(["--data-dir", str(Path(tmp) / "nope"), "--out",
                                            str(out), "--save-table", str(st)])
                    self.assertEqual(code, 2)
                    self.assertIn("collides with the output", text)
                    self.assertIn("Nothing was written.", text)
                    self.assertNotIn("blocked", text)
            self.assertFalse((Path(tmp) / "subs").exists())
            # --out already ending in .dev: no .dev.dev candidate, but itself is guarded.
            code, text = self._run(["--data-dir", str(Path(tmp) / "nope"), "--out", str(dev),
                                    "--save-table", str(dev / "submission.npz")])
            self.assertEqual(code, 2)
            self.assertIn("collides with the output", text)
            # Safe siblings (outside the repo, and under submissions/) get past this check.
            safe = [Path(tmp) / "subs" / "table.npz", Path(tmp) / "subs" / "dfthcsos-table.npz",
                    ROOT / "submissions" / "dfthcsos-collision-test-table.npz"]
            for st in safe:
                with self.subTest(safe=str(st)):
                    code, text = self._run(["--data-dir", str(Path(tmp) / "nope"), "--out",
                                            str(out), "--save-table", str(st)])
                    self.assertEqual(code, 2)
                    self.assertIn("blocked", text)  # reached the data check
                    self.assertFalse(st.exists())

    def test_save_table_rechecked_after_final_out_name(self):
        src = GENERATE.read_text(encoding="utf-8")
        recheck = src.index("_save_table_refusal(save_table, [out])")
        self.assertLess(src.index('out = out.with_name(out.name + ".dev")'), recheck)
        self.assertLess(recheck, src.index("publish_dir_pair(out, staged, report_path, report)"))
        self.assertLess(src.index("publish_dir_pair(out, staged, report_path, report)"),
                        src.index("os.replace(tmp_table, save_table)"))
        self.assertIn('od.with_name(od.name + ".old")', src)


class CTruncateGateAndBlasTests(unittest.TestCase):
    def _get_table(self, metrics):
        from unittest import mock
        from vqcc import dfthcsos_baseline_words as bw, dfthcsos_fit
        with mock.patch.object(bw, "load_baseline", return_value={}), \
                mock.patch.object(dfthcsos_fit, "c_truncate_table",
                                  return_value={"metrics": metrics, "c_truncate": {}}):
            return bw.get_table("unused", 10, "codex", "thorough", None, 30, 1)

    def test_gate_refuses_over_limit_and_missing_metrics(self):
        ok = {"error_1": 0.005, "error_2": 0.0201, "E_gap": 4.0, "Lambda": 298.0}
        for bad in (ok,
                    {**ok, "error_2": 0.0201},
                    {k: v for k, v in ok.items() if k != "error_2"},
                    {**ok, "error_2": 0.0195, "Lambda": 49.0},
                    {**ok, "error_2": 0.0195, "E_gap": 3.914898},
                    {}):
            with self.assertRaisesRegex(ValueError, "violates a competition limit"):
                self._get_table(bad)

    def test_blas_env_pinned_and_restored(self):
        import subprocess
        code = (
            "import importlib.util, os, sys\n"
            f"sys.argv = ['g', '--c-truncate', '3']\n"
            f"spec = importlib.util.spec_from_file_location('g', {str(GENERATE)!r})\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "names = m._BLAS_VARS\n"
            "assert {'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'} <= set(names)\n"
            "assert m.BLAS_PINNED and all(os.environ[n] == '1' for n in names), 'not pinned'\n"
            "assert m.main(['--c-truncate', '3']) == 2\n"  # early refusal path
            "assert os.environ['OMP_NUM_THREADS'] == '7', os.environ['OMP_NUM_THREADS']\n"
            "assert all(n not in os.environ for n in names if n != 'OMP_NUM_THREADS')\n"
            "print('OK')\n")
        env = {**os.environ, "OMP_NUM_THREADS": "7", "PYTHONPATH": str(ROOT)}
        for n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "BLIS_NUM_THREADS"):
            env.pop(n, None)
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                             text=True, cwd=str(ROOT))
        self.assertIn("OK", res.stdout, res.stderr)

    def test_abbreviated_flag_is_rejected(self):
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                _module().main(["--words", "codex", "--c-trunc", "30"])

    def test_save_table_writes_via_part_rename(self):
        # the write block uses <name>.part.npz then os.replace
        src = GENERATE.read_text(encoding="utf-8")
        self.assertIn('save_table.name + ".part.npz"', src)
        self.assertIn("os.replace(tmp_table, save_table)", src)


class GaugeStepTests(unittest.TestCase):
    """--gauge flag parsing and the accept/keep logic of _apply_gauge (no verifier needed)."""

    BASE = {"lambda_eff": 49.04, "Lambda": 298.0, "error_1": 0.0190, "error_2": 0.0193,
            "E_gap": 3.95}
    LIMITS = {"frobenius": 0.020, "lambda": 49.0, "e_gap": 3.914898}

    def setUp(self):
        self.module = _module()

    def test_flag_parsing(self):
        for argv in (["--gauge", "maybe"], ["--gaug", "off"], ["--gauge-starts", "two"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.module.main(argv)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.module.main(["--gauge-starts", "0"]), 2)
        self.assertIn("--gauge-starts must be >= 1", out.getvalue())
        self.assertGreaterEqual(self.module.GAUGE_STARTS, 1)

    def test_decision(self):
        dec = self.module._gauge_decision
        ok = dict(self.BASE, lambda_eff=48.3, Lambda=294.0, error_1=0.0190 + 5e-7)
        self.assertEqual(dec(self.BASE, ok, self.LIMITS), (True, "accepted"))
        for bad, why in ((dict(ok, lambda_eff=49.05), "lambda_eff"),
                         (dict(ok, error_2=0.0193 + 2e-6), "error_2 moved"),
                         (dict(ok, E_gap=3.9), "E_gap"),
                         (dict(ok, Lambda=48.9), "Lambda")):
            accepted, reason = dec(self.BASE, bad, self.LIMITS)
            self.assertFalse(accepted)
            self.assertIn(why, reason)
        # a feasible E_gap that moved more than a gauge can is rejected (keep the table)
        moved = dict(ok, E_gap=3.95 * (1 + 3e-5))
        accepted, reason = dec(self.BASE, moved, self.LIMITS)
        self.assertFalse(accepted)
        self.assertIn("E_gap moved", reason)
        moved_down = dict(ok, E_gap=3.95 - 1e-3)  # still far above the 3.9149 floor
        self.assertFalse(dec(self.BASE, moved_down, self.LIMITS)[0])
        # float32-rounding-sized moves (the round-4 headline: 4.055117010 -> 4.055116862) pass
        head = dict(self.BASE, E_gap=4.055117010)
        self.assertEqual(dec(head, dict(head, lambda_eff=48.3, Lambda=294.0,
                                        E_gap=4.055116862), self.LIMITS), (True, "accepted"))
        self.assertTrue(dec(self.BASE, dict(ok, E_gap=3.95 * (1 - 9e-6)), self.LIMITS)[0])
        over = dict(self.BASE, error_1=0.0205)
        self.assertFalse(dec(over, dict(over, lambda_eff=48.0), self.LIMITS)[0])
        self.assertFalse(dec(self.BASE, {"lambda_eff": 1.0}, self.LIMITS)[0])

    def _weights(self):
        rng = np.random.default_rng(2)
        return {"U": rng.normal(size=(2, 3, 76)).astype(np.float32),
                "W": rng.normal(size=(2, 3, 4)).astype(np.float32),
                "H2_I": rng.normal(size=(2, 4)).astype(np.float32),
                "H1_I": np.float32(1.0), "Hsym_lower": np.zeros(2926, np.float32)}

    def _evaluate(self, error_shift=0.0):
        from vqcc.dfthcsos_gauge import lambda_h2

        calls = []

        def evaluate(params, words, tree, brot, verifier_root=None):
            w = np.asarray(params["W"], np.float64)
            native = np.asarray(params["H2_I"], np.float64) - w.sum(axis=1)
            lam = 60.0 + lambda_h2(w, native)
            calls.append(lam)
            return dict(self.BASE, Lambda=lam, lambda_eff=lam / 6.0,
                        error_1=self.BASE["error_1"] + (error_shift if len(calls) > 1 else 0.0))
        return evaluate, calls

    def test_apply_gauge_accepts_rounded_float32_arrays(self):
        from vqcc.dfthcsos_gauge import global_gauge_polish

        weights = self._weights()
        evaluate, calls = self._evaluate()
        out, entry = self.module._apply_gauge(
            weights, None, None, 10, Path("unused"), starts=2, evaluate=evaluate,
            polish=lambda *a, **k: global_gauge_polish(*a, **k, rounds=2, iters=10))
        self.assertTrue(entry["accepted"], entry)
        self.assertEqual(len(calls), 2)
        self.assertLess(entry["lambda_h2_after"], entry["lambda_h2_before"])
        self.assertEqual(out["W"].dtype, np.float32)
        self.assertEqual(out["H2_I"].dtype, np.float32)
        self.assertIs(out["U"], weights["U"])
        # the submitted bytes are exactly what the second evaluation saw
        w = np.asarray(out["W"], np.float64)
        from vqcc.dfthcsos_gauge import lambda_h2
        self.assertAlmostEqual(60.0 + lambda_h2(w, out["H2_I"] - w.sum(axis=1)), calls[1])

    def test_apply_gauge_keeps_the_table_on_reject_or_error(self):
        from vqcc.dfthcsos_gauge import global_gauge_polish

        weights = self._weights()
        polish = lambda *a, **k: global_gauge_polish(*a, **k, rounds=1, iters=5)  # noqa: E731
        evaluate, _ = self._evaluate(error_shift=1e-5)
        out, entry = self.module._apply_gauge(weights, None, None, 10, Path("unused"),
                                              starts=1, evaluate=evaluate, polish=polish)
        self.assertFalse(entry["accepted"])
        self.assertIn("error_1 moved", entry["reason"])
        self.assertIs(out, weights)

        def broken(*a, **k):
            raise RuntimeError("no verifier")
        out, entry = self.module._apply_gauge(weights, None, None, 10, Path("unused"),
                                              starts=1, evaluate=broken, polish=polish)
        self.assertFalse(entry["accepted"])
        self.assertIn("skipped: RuntimeError", entry["reason"])
        self.assertIs(out, weights)


if __name__ == "__main__":
    unittest.main()
