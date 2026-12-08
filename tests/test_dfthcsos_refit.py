"""Data-free tests of the lambda_eff weight refit (vqcc/dfthcsos_refit.py and its script)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from vqcc import dfthcsos_refit as rf
from vqcc import dfthcsos_words as wm

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dfthcsos_lambda_refit.py"
N, R, B, C, BROT, ELECTRONS = 6, 2, 4, 2, 8, 4


def _script():
    spec = importlib.util.spec_from_file_location("dfthcsos_lambda_refit", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _case():
    """A small random table (words + weights) and reference arrays."""

    rng = np.random.default_rng(11)
    tree = wm.path_tree(N)
    two = rng.integers(0, 1 << BROT, size=(R * B, N - 1))
    words = np.concatenate([rng.integers(0, 1 << BROT, size=(N, N - 1)), two]).astype(np.int64)
    vectors = wm.words_to_vectors(two, tree, BROT).reshape(R, B, N)
    w = (0.3 * rng.standard_normal((R, B, C))).astype(np.float32)
    offsets = 0.2 * rng.standard_normal((R, C))
    x = wm.reconstruct_x(vectors, np.asarray(w, dtype=np.float64)).reshape(-1, N * N)
    noise = 0.02 * rng.standard_normal((N * N, N * N))
    tei = (x.T @ x + noise + noise.T).reshape(N, N, N, N)
    tei = 0.25 * (tei + tei.transpose(1, 0, 2, 3) + tei.transpose(0, 1, 3, 2)
                  + tei.transpose(1, 0, 3, 2))
    sym = rng.standard_normal((N, N))
    ref = {"tei": tei, "h1_thc": 0.5 * (sym + sym.T), "electrons": ELECTRONS, "ecore": 0.0}
    shift = np.diag(rng.standard_normal(N)) * 0.1
    table = {"words": words, "tree_edges": tree, "W": w,
             "H2_I": (offsets + w.astype(np.float64).sum(axis=1)).astype(np.float32),
             "brot": np.asarray(BROT)}
    return table, vectors, ref, shift


def _problem(vectors, ref, shift):
    return rf.build_problem(vectors, ref["tei"], shift, ref["h1_thc"], 0.1, ELECTRONS,
                            ref["ecore"], 8.0)


def _coords(table):
    w = np.asarray(table["W"], dtype=np.float64)
    return w, np.asarray(table["H2_I"], dtype=np.float64) - w.sum(axis=1)


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.table, self.vectors, self.ref, self.shift = _case()
        self.problem = _problem(self.vectors, self.ref, self.shift)
        self.w, self.offsets = _coords(self.table)

    def test_metrics_match_the_dense_formulas(self):
        got = rf.metrics(self.problem, self.w, self.offsets)
        x = wm.reconstruct_x(self.vectors, self.w)
        flat = x.reshape(-1, N * N)
        eye = np.eye(N)
        target = self.ref["tei"] + 0.5 * (self.shift[:, :, None, None] * eye[None, None]
                                          + eye[:, :, None, None] * self.shift[None, None])
        self.assertAlmostEqual(got["error_2"],
                               np.linalg.norm(flat.T @ flat - target.reshape(N * N, N * N)), 9)
        eig, _ = wm.h1_prime_eigensystem(self.ref["h1_thc"], self.shift, 0.1, ELECTRONS,
                                         self.offsets, x)
        lam = np.abs(eig).sum() + wm._lambda_h2(self.w, self.offsets)  # noqa: SLF001
        self.assertAlmostEqual(got["Lambda"], lam, 9)
        gap = 8.0 + ELECTRONS * 0.1 + np.abs(eig).sum() - eig.sum() + 0.5 * np.sum(self.offsets ** 2)
        self.assertAlmostEqual(got["E_gap"], gap, 9)

    def test_gradient_matches_finite_differences_with_both_penalties_active(self):
        now = rf.metrics(self.problem, self.w, self.offsets)
        kw = dict(mu=3.0, eps=1e-2, err2_target=0.5 * now["error_2"],
                  egap_floor=now["E_gap"] + 0.5)
        _, g_w, g_o = rf.value_and_gradient(self.problem, self.w, self.offsets, **kw)
        rng = np.random.default_rng(5)
        h = 1e-6
        for _ in range(3):
            d_w, d_o = rng.standard_normal(self.w.shape), rng.standard_normal(self.offsets.shape)
            hi = rf.value_and_gradient(self.problem, self.w + h * d_w, self.offsets + h * d_o, **kw)
            lo = rf.value_and_gradient(self.problem, self.w - h * d_w, self.offsets - h * d_o, **kw)
            numeric = (hi[0] - lo[0]) / (2 * h)
            analytic = np.sum(g_w * d_w) + np.sum(g_o * d_o)
            self.assertLess(abs(numeric - analytic), 1e-5 * max(1.0, abs(analytic)))

    def test_reencode_keeps_two_body_words_byte_identical(self):
        seen = []

        def one_body(stored_w, native):
            seen.append((stored_w.copy(), native.copy()))
            return np.full((N, N - 1), 7)

        before = self.table["words"].copy()
        table = dict(self.table, w=self.w, Woff=self.offsets)
        out = rf.reencode_table(table, self.w * 1.01, self.offsets + 0.01, one_body)
        self.assertEqual(out["words"][N:].tobytes(), before[N:].tobytes())
        self.assertEqual(out["words"].dtype, before.dtype)
        np.testing.assert_array_equal(out["words"][:N], np.full((N, N - 1), 7))
        np.testing.assert_array_equal(self.table["words"], before)  # input untouched
        self.assertEqual((out["W"].dtype, out["H2_I"].dtype), (np.float32, np.float32))
        w_stored, native = seen[0]
        np.testing.assert_array_equal(w_stored, out["W"].astype(np.float64))
        np.testing.assert_array_equal(native, out["H2_I"].astype(np.float64) - w_stored.sum(axis=1))
        self.assertNotIn("w", out)
        self.assertNotIn("Woff", out)

    def test_parse_stages(self):
        self.assertEqual(rf.parse_stages("1e5:1e-3:10, 1e6:1e-4:20"),
                         (rf.Stage(1e5, 1e-3, 10), rf.Stage(1e6, 1e-4, 20)))
        for bad in ("1e5:1e-3", "0:1e-3:10", "1:0:10", "1:1:0", "1:1:60s", ""):
            with self.assertRaises(ValueError, msg=bad):
                rf.parse_stages(bad)


class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.mod = _script()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = ["--factorization", str(self.dir / "in.npz"), "--data-dir", str(self.dir),
                     "--out", str(self.dir / "out.npz")]

    def test_defaults_are_the_repository_guards(self):
        args = self.mod.parse_args(self.base)
        self.assertEqual((args.err2_target, args.egap_floor), (None, None))
        self.mod.resolve_targets(args)
        self.assertEqual((args.err2_target, args.egap_floor), (19.95, 3.9200))
        self.assertEqual(1e-3 * args.err2_target, round(wm.ERROR2_FEASIBLE_LIMIT, 12))
        with mock.patch.object(wm, "ERROR2_FEASIBLE_LIMIT", 0.0197), \
                mock.patch.object(wm, "E_GAP_FEASIBLE_FLOOR", 3.93):
            args = self.mod.parse_args(self.base)
            self.mod.resolve_targets(args)
        self.assertEqual((args.err2_target, args.egap_floor), (19.7, 3.93))
        args = self.mod.parse_args(self.base + ["--err2-target", "19.94", "--egap-floor", "3.92"])
        self.mod.resolve_targets(args)
        self.assertEqual((args.err2_target, args.egap_floor), (19.94, 3.92))
        self.assertEqual((args.threads, args.one_body, args.jitter), (6, (6, 4), 0.0))
        self.assertEqual(len(rf.parse_stages(args.stages)), 10)

    def test_bad_arguments_are_refused(self):
        inside = str(SCRIPT.parents[1] / "refit.npz")
        for extra in (["--err2-target", "20.5"], ["--egap-floor", "3.9"], ["--threads", "0"],
                      ["--one-body", "6"], ["--out", inside], ["--out", str(self.dir / "in.npz")],
                      ["--out", str(self.dir / "out.bin")], ["--err2", "19"]):
            with self.assertRaises(SystemExit, msg=extra), contextlib.redirect_stderr(io.StringIO()):
                self.mod.parse_args(self.base + extra)

    def _run(self, name, err2_target, error_2=None, error_1=0.0):
        """``main`` on the synthetic case, with the competition loaders replaced."""

        table, _, ref, shift = _case()
        np.savez(self.dir / "in.npz", **table)

        class Inputs:
            pass

        inputs = Inputs()
        inputs.ref, inputs.S, inputs.beta_1, inputs.energy_upper = ref, shift, 0.1, 8.0
        loaded = (None, {"H1_I": 0.0, "Hsym_lower": 0.0}, inputs, None, None)

        def evaluate(params, words, tree, brot, **_):
            vectors = wm.words_to_vectors(words[N:], tree, brot).reshape(R, B, N)
            w, offsets = _coords(params)
            got = rf.metrics(_problem(vectors, ref, shift), w, offsets)
            got["error_1"] = error_1
            got["Lambda"] += 100.0  # the toy system is below the real Lambda floor
            if error_2 is not None:
                got["error_2"] = error_2
            return got

        argv = self.base[:4] + ["--out", str(self.dir / name), "--err2-target", str(err2_target),
                                "--egap-floor", "3.92", "--stages", "1e5:1e-2:15,1e6:1e-3:15"]
        with mock.patch.object(wm, "_build_inputs", return_value=loaded), \
                mock.patch.object(wm, "evaluate", evaluate), \
                mock.patch.dict("os.environ"), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return self.mod.main(argv)

    def test_same_inputs_give_the_same_bytes(self):
        self.assertEqual(self._run("a.npz", 19.5, error_2=0.0), 0)
        self.assertEqual(self._run("b.npz", 19.5, error_2=0.0), 0)
        a, b = (self.dir / "a.npz").read_bytes(), (self.dir / "b.npz").read_bytes()
        self.assertEqual(a, b)
        table = _case()[0]
        with np.load(self.dir / "a.npz") as z:
            self.assertEqual(z["words"][N:].tobytes(), table["words"][N:].tobytes())
            self.assertFalse(np.array_equal(z["W"], table["W"]))
        self.assertIn(self.mod.file_sha256(self.dir / "a.npz"), (self.dir / "a.json").read_text())

    def test_nothing_is_written_when_a_limit_is_missed(self):
        self.assertEqual(self._run("c.npz", 19.5, error_2=0.0196), 2)
        self.assertFalse((self.dir / "c.npz").exists())

    def test_a_looser_error_2_target_does_not_loosen_error_1(self):
        self.assertEqual(self._run("d.npz", 19.94, error_2=0.0, error_1=0.0196), 2)
        self.assertFalse((self.dir / "d.npz").exists())


if __name__ == "__main__":
    unittest.main()
