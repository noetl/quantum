"""Tests for the original invsqrt generator. No competition data is needed."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import kickmix as km
    import numpy as np
except ImportError:  # pragma: no cover
    km = None

from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS

GENERATE = ROOT / "tasks" / "invsqrt" / "generate.py"


def _generate_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("invsqrt_generate", GENERATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_data(root: Path, status: str, log: Path, stub_kickmix: bool = True) -> Path:
    script = root / OFFICIAL_SCRIPTS["invsqrt"]
    script.parent.mkdir(parents=True)
    body = (
        "import json, os, sys\n"
        f"open({str(log) + '.pp'!r}, 'a').write( os.environ.get('PYTHONPATH', '') + '\\n')\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[2:]) + '\\n')\n"
        f"status = {status!r}\n"
        "print(json.dumps({'status': status, 'score': 123456.0, 'num_qubits': 1}))\n"
        "sys.exit(0 if status == 'PASS' else 1)\n"
    )
    script.write_text(body, encoding="utf-8")
    (root / FIXTURE_MARKER).write_text("fixture\n", encoding="utf-8")
    if stub_kickmix:
        kx = root / "kickmix"
        kx.mkdir()
        (kx / "kickmix.py").write_text("VERSION = 'stub'\n", encoding="utf-8")
    return root


@unittest.skipIf(km is None, "kickmix is not installed")
class ModelAndCircuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from vqcc import invsqrt_circuit as ic

        cls.ic = ic
        cls.params = ic.InvSqrtParams()
        cls.design = ic.make_design(cls.params)
        cls.circuit = ic.build_invsqrt_circuit(cls.params)

    def test_model_is_within_tolerance_for_every_x(self) -> None:
        # make_design already ran the bit-exact model over all 3,133,452 inputs.
        self.assertLess(self.design.worst_ratio, 1.0)
        self.assertGreater(self.design.min_margin_turns, 0.0)
        ic = self.ic
        xs = np.arange(1, ic.MAX_X + 1, 997, dtype=np.int64)  # independent strided re-check
        s, _, levels = ic.evaluate_levels(self.params, self.design.tables, xs)
        err, tol = ic.error_ratio(self.params, xs, ic.theta_of(self.params, s, levels[0]))
        self.assertLess(float(np.max(np.abs(err) / tol)), 1.0)

    def test_register_schema(self) -> None:
        regs = self.circuit.register_data
        self.assertEqual(list(regs), ["x"])
        self.assertEqual(len(regs["x"]), 22)
        self.assertTrue(all(isinstance(q, km.q) for q in regs["x"]))

    def test_cost_beats_the_reference(self) -> None:
        stats = self.circuit.operation_statistics()
        cost = self.ic.predicted_cost(self.design, stats.num_toffoli_like,
                                      self.circuit.num_qubits)
        self.assertLess(cost["score"], self.ic.REFERENCE_SCORE)

    def test_circuit_matches_the_model_bit_exactly(self) -> None:
        ic = self.ic
        rng = np.random.default_rng(7)
        edges = [1, 2, 3, 4, 5, ic.MAX_X, ic.MAX_X - 1, 2**20, 2**20 - 1, 2**21, 2**21 + 1]
        for e in range(1, 11):
            edges += [4**e - 1, 4**e, 4**e + 1, 2 * 4**e]
        # interval boundaries: first and last x of several intervals of the top-k split
        w = self.params.w
        for a in (1 << (self.params.k - 2), 300, 511):
            edges += [a << w, (a << w) - 1, ((a + 1) << w) - 1]
        # window corner cases: inputs where a level's two's-complement window borrows from
        # (A < 0) or carries into (A >= 2**win) the high part H, and the extreme row sums
        allx = np.arange(1, ic.MAX_X + 1, dtype=np.int64)
        s_all, X_all, levels_all = ic.evaluate_levels(self.params, self.design.tables, allx)
        A_all = X_all >> self.params.w
        for lvl in range(self.params.degree):
            total = levels_all[lvl] - self.design.tables[lvl][A_all]
            low = self.design.tables[lvl][A_all] & ((1 << self.design.win[lvl]) - 1)
            window = low + total
            for mask in (window < 0, window >= (1 << self.design.win[lvl])):
                idx = np.flatnonzero(mask)
                self.assertGreater(len(idx), 0, f"level {lvl}: window corner case never occurs")
                edges += [int(allx[i]) for i in idx[:: max(1, len(idx) // 12)][:12]]
            edges += [int(allx[np.argmin(total)]), int(allx[np.argmax(total)])]
        xs = np.unique(np.r_[[e for e in edges if 1 <= e <= ic.MAX_X],
                             rng.integers(1, ic.MAX_X + 1, 1500)]).astype(np.int64)
        batch = 128
        pad = (-len(xs)) % batch
        run = np.r_[xs, np.ones(pad, dtype=np.int64)].astype(np.uint64)
        reg = km.array(list(self.circuit.register_data["x"]))
        scratch = km.array([km.q(i) for i in range(self.circuit.num_qubits)
                            if km.q(i) not in set(reg)])
        sim = km.Simulator(batch_size=batch, seed=3)
        phases = []
        for start in range(0, len(run), batch):
            chunk = run[start:start + batch]
            sim.clear_for_shot()
            sim.write_across_shots(reg, (chunk[None, :] >> np.arange(22, dtype=np.uint64)[:, None]) & 1 == 1)
            sim.do(self.circuit)
            got = sim.read_across_shots(reg)
            back = (got.astype(np.uint64) << np.arange(22, dtype=np.uint64)[:, None]).sum(axis=0)
            self.assertTrue(np.array_equal(back, chunk), "x was not restored")
            self.assertFalse(sim.read_across_shots(scratch).any(), "scratch is not clean")
            phases += [sim.read_shot_phase(i) for i in range(batch)]
        s, _, levels = ic.evaluate_levels(self.params, self.design.tables, xs)
        theta = ic.theta_of(self.params, s, levels[0])
        for x, t, phase in zip(xs, theta, phases[:len(xs)]):
            expect = Fraction(int(t), 2**self.params.F)  # turns
            self.assertEqual((Fraction(phase) / 2 - expect) % 1, 0, f"x={x}")


# The raw .kmb bytes are platform-dependent: the pip kickmix build numbers classical bits
# differently (Linux, round 3: 096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b;
# the Mac bytes differ and are not pinned).  The canonical
# fingerprint (SSA-style: every classical-bit write gets a fresh id; immune to the builder's
# free-list reuse order) is identical on every machine.
FROZEN_ENV = {"python": "3.13.18", "numpy": "2.5.5", "host": "Linux-x86_64-glibc2.39"}
# The refit tests evaluate nine (b1, b2) candidates x nine trim offsets over 3.1M inputs: slow,
# and the exact-equality one is only meaningful in the freezing environment.  Opt in with
# VQCC_FREEZE_CHECK=1 (set on the MS-A2 box); ordinary CI skips both.
FREEZE_CHECK = os.environ.get("VQCC_FREEZE_CHECK") == "1"
FROZEN_CANONICAL_FINGERPRINT = "b5299c773ac65e02ff7dc65e0b2f0e7af3eab6071f684fa9376b86943218683c"


@unittest.skipIf(km is None, "kickmix is not installed")
class FrozenTableTests(unittest.TestCase):
    """Reproducibility: the shipped circuit comes from a committed integer table."""

    @classmethod
    def setUpClass(cls) -> None:
        from vqcc import invsqrt_circuit as ic

        cls.ic = ic
        cls.params = ic.InvSqrtParams()

    def test_frozen_file_checks_out(self) -> None:
        ic = self.ic
        path = ic.frozen_path(self.params)
        self.assertTrue(path.is_file())
        doc = json.loads(path.read_text(encoding="ascii"))
        self.assertEqual(doc["params"], ic.params_key(self.params))
        self.assertEqual(ic.tables_sha256(doc["params"], doc["tables"]), doc["sha256"])
        self.assertEqual(len(doc["tables"]), self.params.degree + 1)
        self.assertTrue(all(len(t) == 1 << self.params.k for t in doc["tables"]))
        # tampering is detected
        bad = [list(t) for t in doc["tables"]]
        bad[0][300] += 1
        self.assertNotEqual(ic.tables_sha256(doc["params"], bad), doc["sha256"])

    def test_default_build_uses_the_frozen_table_and_has_the_pinned_hash(self) -> None:
        import hashlib

        ic = self.ic
        design = ic.make_design(self.params)
        frozen = ic.load_frozen_tables(self.params)
        for got, want in zip(design.tables, frozen):
            self.assertTrue(np.array_equal(got, want))
        self.assertLess(design.worst_ratio, 1.0)
        circuit = ic.build_invsqrt_circuit(self.params)
        self.assertEqual(ic.canonical_fingerprint(circuit), FROZEN_CANONICAL_FINGERPRINT)
        self.assertEqual(circuit.num_qubits, 103)

    def test_canonical_fingerprint_ignores_classical_bit_numbering_and_reuse_order(self) -> None:
        ic = self.ic
        # Same data flow; the second text uses different physical bits and reuses them in a
        # different order (the kickmix free list differs between platforms).
        a = ("HMR q85 b0\nCZ q20 q86 if b0\nHMR q3 b1\nBIT_INVERT b1\nCZ q1 q2 if b1\n"
             "BIT_STORE0 b0\nPUSH_CONDITION if b0\nCZ q5 q6\nPOP_CONDITION\nHMR q4 b1\nCZ q5 q6 if b1\n")
        b = ("HMR q85 b9\nCZ q20 q86 if b9\nHMR q3 b4\nBIT_INVERT b4\nCZ q1 q2 if b4\n"
             "BIT_STORE0 b2\nPUSH_CONDITION if b2\nCZ q5 q6\nPOP_CONDITION\nHMR q4 b7\nCZ q5 q6 if b7\n")
        self.assertEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(b))
        self.assertEqual(ic.canonical_kmx_text(a).splitlines()[:5],
                         ["HMR q85 b0", "CZ q20 q86 if b0", "HMR q3 b1", "BIT_INVERT b1", "CZ q1 q2 if b1"])
        # a changed data flow (the read after the re-store uses a stale bit) must differ
        c = a.replace("PUSH_CONDITION if b0", "PUSH_CONDITION if b1")
        self.assertNotEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(c))

    def test_non_matching_params_do_not_use_the_frozen_table(self) -> None:
        other = self.ic.InvSqrtParams(f=(29, 28, 26))
        self.assertIsNone(self.ic.load_frozen_tables(other))

    _refit_cache = None

    @classmethod
    def _refit(cls):
        """ONE refit per test run, shared by both refit tests: (tables, edge hits, design)."""
        if cls._refit_cache is None:
            ic = cls.ic
            design = ic.make_design(cls.params, True)  # runs refit_tables once
            cls._refit_cache = (design.tables, ic.REFIT_STATS["trim_edge_hits"], design)
        return cls._refit_cache

    @unittest.skipUnless(FREEZE_CHECK, "slow refit; set VQCC_FREEZE_CHECK=1")
    def test_refit_passes_the_exhaustive_model_check(self) -> None:
        _, edge_hits, design = self._refit()
        self.assertLess(design.worst_ratio, 1.0)
        self.assertGreater(design.min_margin_turns, 0.0)
        self.assertEqual(edge_hits, 0, "trim window too narrow (selected candidates)")

    @unittest.skipUnless(FREEZE_CHECK, "freeze-environment check; set VQCC_FREEZE_CHECK=1")
    def test_refit_reproduces_the_frozen_table_in_the_freezing_environment(self) -> None:
        # The float64 fit can differ in the last bit with python/numpy/libm/LAPACK, so exact
        # equality is only asserted when explicitly requested, and then the environment must
        # be the recorded one (a mismatch fails loudly instead of comparing the wrong thing).
        ic = self.ic
        doc = json.loads(ic.frozen_path(self.params).read_text(encoding="ascii"))
        self.assertEqual(doc["frozen_env"], FROZEN_ENV)
        self.assertEqual(ic.freeze_env(), doc["frozen_env"])
        refit, _, _ = self._refit()
        frozen = ic.load_frozen_tables(self.params)
        for j, (a, b) in enumerate(zip(refit, frozen)):
            self.assertTrue(np.array_equal(a, b), f"table b_{j} differs from the frozen file")

    def test_degree_zero_with_joint_rounding_does_not_crash(self) -> None:
        # Dispatch-level check (no exhaustive fit): degree 0 must bypass _joint_round
        # even with joint > 0 (it used to raise IndexError on cand[1]).
        from unittest import mock

        ic = self.ic
        p0 = ic.InvSqrtParams(k=9, degree=0, f=(28,), drop=(), joint=1)
        zeros = [np.zeros(1 << p0.k, dtype=np.int64)]

        def fake_trim(params, tables, with_ratio=False):
            if with_ratio:
                n = len(tables[0])
                return tables, np.zeros(n), np.zeros(n, dtype=bool)
            return tables

        with mock.patch.object(ic, "_fit_tables", return_value=zeros), \
                mock.patch.object(ic, "_trim_b0", side_effect=fake_trim) as trim, \
                mock.patch.object(ic, "_joint_round") as joint:
            tables = ic.refit_tables(p0)
        joint.assert_not_called()
        trim.assert_called_once()
        self.assertEqual(len(tables), 1)
        self.assertEqual(len(tables[0]), 1 << p0.k)

    def test_pinned_margin_and_predicted_score(self) -> None:
        ic = self.ic
        design = ic.make_design(self.params)
        self.assertGreater(design.min_margin_turns, 5.16e-12)  # measured 5.1662e-12
        self.assertAlmostEqual(design.worst_ratio, 0.9027, places=3)
        circuit = ic.build_invsqrt_circuit(self.params)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 1578)
        self.assertEqual(circuit.num_qubits, 103)
        cost = ic.predicted_cost(design, 1578, 103)
        self.assertAlmostEqual(cost["score"], 187267.06, delta=1.0)


@unittest.skipIf(km is None, "kickmix is not installed")
class GeneratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _generate_module()

    def _run(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.module.main(argv)
        return code, out.getvalue()

    def test_refuses_without_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "invsqrt.kmb"
            code, text = self._run(["--data-dir", str(Path(tmp) / "nope"), "--out", str(target)])
            self.assertEqual(code, 2)
            self.assertIn("blocked", text)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_refuses_when_the_verifier_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "FAIL", tmp / "calls.log")
            target = tmp / "outdir" / "invsqrt.dev.kmb"
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--shots-per-x", "1", "--salts", ",s1"])
            self.assertEqual(code, 1)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.glob("*")), [])
            # it stopped at the first failing salt
            self.assertEqual(len((tmp / "calls.log").read_text().splitlines()), 1)

    def test_writes_only_after_every_salt_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            target = tmp / "out" / "invsqrt.kmb"  # reduced run -> forced to a .dev.kmb name
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--max-x", "1024", "--shots-per-x", "2", "--batch-size", "4",
                                 "--salts", ",s1,s2"])
            self.assertEqual(code, 0)
            self.assertFalse(target.exists())
            dev = tmp / "out" / "invsqrt.dev.kmb"
            self.assertTrue(dev.is_file())
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 3)
            self.assertNotIn("--salt", calls[0])
            self.assertIn("--salt s1", calls[1])
            self.assertIn("--salt s2", calls[2])
            self.assertTrue(all("--max-x 1024" in c for c in calls))
            report = json.loads((tmp / "out" / "invsqrt.dev.report.json").read_text())
            self.assertFalse(report["official_full"])
            self.assertEqual(report["scores"], [123456.0] * 3)
            self.assertAlmostEqual(report["improvement_vs_reference"], 2076774.233715282 / 123456.0)
            circuit = km.Circuit.from_file(str(dev), format="kmb")
            self.assertEqual(list(circuit.register_data), ["x"])
            self.assertEqual([p.name for p in (tmp / "out").iterdir() if p.suffix == ".part"], [])

    def test_official_kickmix_is_first_on_pythonpath_and_probed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            target = tmp / "out" / "invsqrt.kmb"
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--shots-per-x", "1", "--salts", ","])
            self.assertEqual(code, 0)
            first = Path(str(log) + ".pp").read_text().splitlines()[0].split(os.pathsep)[0]
            self.assertEqual(first, str(data / "kickmix"))
            report = json.loads((tmp / "out" / "invsqrt.dev.report.json").read_text())
            self.assertEqual(report["kickmix_source"], "official")
            self.assertTrue(report["kickmix_file"].startswith(str(data.resolve() / "kickmix"))
                            or report["kickmix_file"].startswith(str(data / "kickmix")))
            self.assertFalse(report["official_full"])
            self.assertEqual(len(report["verifier_sha256"]), 64)
            self.assertTrue(report["python_version"])

    def test_probe_failure_refuses_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "kickmix" / "kickmix.py").write_text("raise ImportError('wrong arch')\n")
            target = tmp / "out" / "invsqrt.kmb"
            code, text = self._run(["--data-dir", str(data), "--out", str(target)])
            self.assertEqual(code, 2)
            self.assertIn("refused", text)
            self.assertIn("AMD box", text)
            self.assertFalse((tmp / "out").exists())
            self.assertFalse((tmp / "calls.log").exists())

    def test_missing_official_so_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log", stub_kickmix=False)
            code, text = self._run(["--data-dir", str(data), "--out", str(tmp / "o" / "i.kmb")])
            self.assertEqual(code, 2)
            self.assertFalse((tmp / "o").exists())

    def test_installed_kickmix_is_dev_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log", stub_kickmix=False)
            target = tmp / "out" / "invsqrt.kmb"
            code, _ = self._run(["--data-dir", str(data), "--out", str(target),
                                 "--kickmix", "installed", "--salts", ""])
            self.assertEqual(code, 0)
            self.assertFalse(target.exists())
            report = json.loads((tmp / "out" / "invsqrt.dev.report.json").read_text())
            self.assertEqual(report["kickmix_source"], "installed")
            self.assertFalse(report["official_full"])
            self.assertNotEqual(Path(str(tmp / "calls.log.pp")).read_text().split(os.pathsep)[0],
                                str(data / "kickmix"))

    def test_official_kickmix_other_file_under_dir_is_not_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")  # kickmix.py stub, no .so
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                 "--shots-per-x", "1", "--salts", ""])
            self.assertEqual(code, 0)
            text = " | ".join(self._report(tmp)["not_official_reasons"])
            self.assertIn("is not exactly the pinned", text)

    def test_verifier_launch_json_is_not_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "verifier_launch.json").write_text("{}", encoding="utf-8")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                 "--shots-per-x", "1", "--salts", ""])
            self.assertEqual(code, 0)
            rep = self._report(tmp)
            self.assertFalse(rep["official_full"])
            self.assertIn("unpinned verifier_launch.json override present",
                          rep["not_official_reasons"])

    def test_official_mode_drops_inherited_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / "calls.log"
            data = _fake_data(tmp / "data", "PASS", log)
            old = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = str(tmp / "shadow")
            try:
                code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                     "--shots-per-x", "1", "--salts", ""])
            finally:
                if old is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = old
            self.assertEqual(code, 0)
            parts = Path(str(log) + ".pp").read_text().splitlines()[0].split(os.pathsep)
            self.assertNotIn(str(tmp / "shadow"), parts)
            self.assertEqual(parts[0], str(data / "kickmix"))
            self.assertTrue(self._report(tmp)["inherited_pythonpath_dropped"])

    def test_canonical_text_conditional_writers(self) -> None:
        from vqcc import invsqrt_circuit as ic

        canon = ic.canonical_kmx_text
        # a conditional HMR: the written bit is the one BEFORE `if`, bM is a read; the new id
        # depends on the old id of that bit and on the condition
        t = canon("HMR q1 b0\nHMR q2 b1\nHMR q3 b0 if b1\nCZ q4 q5 if b0\n").splitlines()
        self.assertEqual(t, ["HMR q1 b0", "HMR q2 b1",
                             "HMR q3 b2 if b1 ; keep b0 cond b1", "CZ q4 q5 if b2"])
        # a writer inside a PUSH_CONDITION scope is conditional too (BIT_STORE, HMR, BIT_INVERT)
        t = canon("HMR q1 b0\nHMR q2 b1\nPUSH_CONDITION if b1\nBIT_STORE0 b0\nHMR q3 b5\n"
                  "BIT_INVERT b0\nPOP_CONDITION\nBIT_INVERT b0\nCZ q1 q2 if b0\n").splitlines()
        self.assertEqual(t, [
            "HMR q1 b0", "HMR q2 b1", "PUSH_CONDITION if b1",
            "BIT_STORE0 b2 ; keep b0 cond b1", "HMR q3 b4 ; keep b3 cond b1",
            "BIT_INVERT b2", "POP_CONDITION",
            "BIT_INVERT b2", "CZ q1 q2 if b2"])
        # (BIT_INVERT is an in-place toggle: it keeps the id, the scope line stays in the text)
        # nested scopes: conditions outermost first, own `if` last
        t = canon("HMR q1 b0\nHMR q2 b1\nHMR q9 b7\nPUSH_CONDITION if b0\nPUSH_CONDITION if b1\n"
                  "BIT_STORE1 b7 if b0\nPOP_CONDITION\nBIT_STORE1 b7\nPOP_CONDITION\n"
                  "BIT_INVERT b7 if b1\n").splitlines()
        self.assertEqual(t[5], "BIT_STORE1 b3 if b0 ; keep b2 cond b0 b1 b0")
        self.assertEqual(t[7], "BIT_STORE1 b4 ; keep b3 cond b0")
        self.assertEqual(t[9], "BIT_INVERT b4 if b1")  # in-place toggle: id kept
        # unbalanced scopes and malformed operands fail closed
        for bad in ("POP_CONDITION\n", "PUSH_CONDITION if b1\n", "HMR q1 b2 b3\n",
                    "HMR q1 b2 if\n", "BIT_STORE0 q3\n", "MYSTERY b3\n", "HMR b1 b2\n"):
            with self.assertRaises(ValueError, msg=bad):
                canon(bad)

    def test_canonical_conditional_writers_renumbering_and_condition_sensitivity(self) -> None:
        from vqcc import invsqrt_circuit as ic

        a = ("HMR q1 b0\nHMR q2 b1\nHMR q3 b0 if b1\nPUSH_CONDITION if b0\nBIT_INVERT b1\n"
             "POP_CONDITION\nCZ q1 q2 if b1\n")
        # same data flow, other physical bit numbers
        b = ("HMR q1 b8\nHMR q2 b3\nHMR q3 b8 if b3\nPUSH_CONDITION if b8\nBIT_INVERT b3\n"
             "POP_CONDITION\nCZ q1 q2 if b3\n")
        self.assertEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(b))
        # only the condition of the conditional HMR differs (b0 instead of b1)
        c = a.replace("HMR q3 b0 if b1", "HMR q3 b0 if b0")
        self.assertNotEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(c))
        # only the scope condition differs
        d = a.replace("PUSH_CONDITION if b0", "PUSH_CONDITION if b1")
        self.assertNotEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(d))
        # dropping the condition from a writer (unconditional) differs from the conditional one
        e = a.replace("HMR q3 b0 if b1", "HMR q3 b0")
        self.assertNotEqual(ic.canonical_kmx_text(a), ic.canonical_kmx_text(e))
        # a conditional writer's old value matters: which earlier bit it keeps
        f = ("HMR q1 b0\nHMR q2 b1\nHMR q4 b2\nHMR q3 b2 if b1\n")
        g = ("HMR q1 b0\nHMR q2 b1\nHMR q4 b2\nHMR q4 b2\nHMR q3 b2 if b1\n")
        self.assertNotEqual(ic.canonical_kmx_text(f), ic.canonical_kmx_text(g))

    def test_canonical_text_of_unconditional_circuits_is_unchanged(self) -> None:
        from vqcc import invsqrt_circuit as ic

        text = "HMR q85 b0\nCZ q20 q86 if b0\nBIT_INVERT b0\nBIT_STORE1 b3\nNEG if b3\nZ q1 if b0\n"
        self.assertEqual(ic.canonical_kmx_text(text),
                         "HMR q85 b0\nCZ q20 q86 if b0\nBIT_INVERT b0\nBIT_STORE1 b1\nNEG if b1\nZ q1 if b0\n")

    def _report(self, tmp, name="invsqrt.dev.report.json"):
        return json.loads((tmp / "out" / name).read_text())

    def test_fixture_hash_mismatch_is_recorded_and_not_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            (data / "kickmix" / "kickmix.so").write_bytes(b"not the official build")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                 "--kickmix", "installed", "--salts", ""])
            self.assertEqual(code, 0)
            self.assertFalse((tmp / "out" / "invsqrt.kmb").exists())
            rep = self._report(tmp)
            self.assertFalse(rep["official_full"])
            text = " | ".join(rep["not_official_reasons"])
            self.assertIn("verifier sha256 mismatch", text)
            self.assertIn("kickmix.so sha256 mismatch", text)
            self.assertEqual(rep["official_verifier_sha256"], self.module.OFFICIAL_VERIFIER_SHA256)
            self.assertEqual(rep["official_kickmix_sha256"], self.module.OFFICIAL_KICKMIX_SHA256)
            self.assertEqual(len(rep["kickmix_so_sha256"]), 64)
            self.assertEqual(len(rep["verifier_sha256"]), 64)

    def test_salt_list_without_empty_salt_is_not_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                 "--salts", "a,b"])
            self.assertEqual(code, 0)
            rep = self._report(tmp)
            self.assertFalse(rep["official_full"])
            self.assertTrue(any("empty" in r for r in rep["not_official_reasons"]))

    def test_batch_size_is_non_default_but_max_workers_is_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                       "--batch-size", "4", "--salts", ""])
            rep = self._report(tmp)
            self.assertTrue(any("--batch-size" in r for r in rep["not_official_reasons"]))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                       "--max-workers", "2", "--salts", ""])
            rep = self._report(tmp)
            self.assertFalse(any("max-workers" in r for r in rep["not_official_reasons"]))
            self.assertFalse(rep["official_full"])  # still a fixture

    def test_output_dir_created_only_after_verification_and_no_parts_left(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "FAIL", tmp / "calls.log")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "deep" / "x" / "invsqrt.kmb"),
                                 "--salts", ""])
            self.assertEqual(code, 1)
            self.assertFalse((tmp / "deep").exists())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = _fake_data(tmp / "data", "PASS", tmp / "calls.log")
            code, _ = self._run(["--data-dir", str(data), "--out", str(tmp / "out" / "invsqrt.kmb"),
                                 "--salts", ""])
            self.assertEqual(code, 0)
            names = sorted(p.name for p in (tmp / "out").iterdir())
            self.assertEqual(names, ["invsqrt.dev.kmb", "invsqrt.dev.report.json"])
            rep = self._report(tmp)
            import hashlib
            self.assertEqual(rep["sha256"], hashlib.sha256((tmp / "out" / "invsqrt.dev.kmb").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
