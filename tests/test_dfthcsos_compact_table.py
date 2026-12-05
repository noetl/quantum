"""Data-free tests of scripts/dfthcsos_compact_table.py: a saved table's stored (custom) tree
is kept, and --lm-quantize can be checkpointed and resumed."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_fit
from vqcc import dfthcsos_words as wm

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dfthcsos_compact_table.py"
N, R, B, C, BROT = 6, 2, 4, 2, 6
OFFICIAL = wm.path_tree(N)  # stand-in for the official tree
CUSTOM = wm.star_tree(N, [0, 4, 1, 5, 2, 3])  # a non-default star ordering


def _script():
    spec = importlib.util.spec_from_file_location("dfthcsos_compact_table", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _problem():
    rng = np.random.default_rng(3)
    ut, wt = rng.standard_normal((R, B, N)), rng.standard_normal((R, B, C))
    uh = cm.unit_rows(ut)
    xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, wt).reshape(-1, N * N)
    m = xs.T @ xs
    u, w = cm.perturb(ut, wt, 0.2, seed=4)
    u = cm.sign_gauge_root(cm.unit_rows(u))
    u[0, 1, 5] = 0.0  # an intended zero word on the custom star
    return m, cm.unit_rows(u), w


def _table(u, w, tree):
    words = wm.angles_to_words(wm.vectors_to_angles(u.reshape(-1, N), tree), BROT)
    words = np.concatenate([np.zeros((N, N - 1), np.int64), words])  # one-body rows (unused)
    return {"words": words, "tree_edges": tree, "W": w.astype(np.float32),
            "H2_I": np.zeros((R, C)), "brot": np.asarray(BROT)}


class TableTreeTest(unittest.TestCase):
    def setUp(self):
        self.m, self.u, self.w = _problem()
        self.calls = []
        self.mod = _script()

    def fake_build_table(self, data_dir, brot, profile, *, factorization, tree_edges=None,
                         one_body=None):
        tree = OFFICIAL if tree_edges is None else np.asarray(tree_edges)
        self.calls.append(None if tree_edges is None else tree.copy())
        tab = _table(np.asarray(factorization["U"]), np.asarray(factorization["w"]), tree)
        met = {"error_1": 0.0, "error_2": 0.0, "Lambda": 1.0, "E_gap": 1.0, "lambda_eff": 1.0}
        return dict(tab, metrics=met, feasible=True, runtime_s=0.0)

    def run_script(self, argv):
        inputs = (None, None, None, None, OFFICIAL)
        with mock.patch.object(wm, "build_table", self.fake_build_table), \
                mock.patch.object(wm, "_build_inputs", return_value=inputs), \
                mock.patch.object(dfthcsos_fit, "load_target",
                                  return_value=(None, None, self.m)), \
                mock.patch("builtins.print"):
            return self.mod.main(["--data-dir", "unused", "--no-price", *argv])

    def test_saved_table_keeps_custom_star_tree(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "src.npz", Path(d) / "out.npz"
            np.savez(src, **_table(self.u, self.w, CUSTOM))
            self.assertEqual(self.run_script([str(src), "--brot", str(BROT), "--out", str(out),
                                              "--lm-quantize", "2", "--lm-steps", "3"]), 0)
            np.testing.assert_array_equal(self.calls[-1], CUSTOM)
            with np.load(out) as z:
                np.testing.assert_array_equal(z["tree_edges"], CUSTOM)
                two = z["words"][N:].reshape(R, B, N - 1)
            self.assertEqual(two[0, 1, 2], 0)  # child 5 is slot 2 of the custom star
            # round trip without moving any row: the words come back unchanged
            out2 = Path(d) / "out2.npz"
            self.assertEqual(self.run_script([str(out), "--brot", str(BROT), "--out",
                                              str(out2)]), 0)
            with np.load(out) as a, np.load(out2) as b:
                np.testing.assert_array_equal(a["tree_edges"], b["tree_edges"])
                np.testing.assert_array_equal(a["words"], b["words"])
            # moving the table to another tree is an explicit choice
            out3 = Path(d) / "out3.npz"
            self.run_script([str(out), "--brot", str(BROT), "--out", str(out3), "--tree",
                             "official"])
            self.assertIsNone(self.calls[-1])
            with np.load(out3) as z:
                np.testing.assert_array_equal(z["tree_edges"], OFFICIAL)

    def test_state_input_defaults_to_official_and_input_tree_needs_a_table(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "state.npz", Path(d) / "out.npz"
            np.savez(src, U=self.u, w=self.w, Woff=np.zeros((R, C)))
            self.run_script([str(src), "--brot", str(BROT), "--out", str(out)])
            self.assertIsNone(self.calls[-1])
            with self.assertRaises(SystemExit):
                self.run_script([str(src), "--brot", str(BROT), "--out", str(out), "--tree",
                                 "input"])

    def test_lm_quantize_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.npz"
            np.savez(src, **_table(self.u, self.w, CUSTOM))
            args = ["--brot", str(BROT), "--lm-quantize", "3", "--lm-steps", "3",
                    "--polish-rounds", "2", "--polish-frac", "0.25"]
            a, b = Path(d) / "a.npz", Path(d) / "b.npz"
            self.run_script([str(src), "--out", str(a), "--lmq-ckpt", str(Path(d) / "ca.npz"),
                             *args])
            # an interrupted run: stop after stage 2, then resume from its checkpoint
            real = cm.lm_quantize

            class Stop(Exception):
                pass

            def cut(*a_, **kw):
                def log(msg):
                    if "stage 2" in msg:
                        raise Stop
                return real(*a_, **dict(kw, log=log))

            ck = Path(d) / "cb.npz"
            with mock.patch.object(cm, "lm_quantize", cut), self.assertRaises(Stop):
                self.run_script([str(src), "--out", str(b), "--lmq-ckpt", str(ck), *args])
            self.assertEqual(int(cm._load_npz(ck)["lmq_stage"]), 2)
            self.run_script([str(src), "--out", str(b), "--lmq-ckpt", str(ck), "--lmq-resume",
                             *args])
            with np.load(a) as x, np.load(b) as y:
                for k in ("words", "W", "tree_edges"):
                    np.testing.assert_array_equal(x[k], y[k])


if __name__ == "__main__":
    unittest.main()
