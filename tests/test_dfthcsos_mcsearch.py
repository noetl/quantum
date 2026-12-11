"""Gap-test search engine on synthetic tables (no competition data)."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc import dfthcsos_mcsearch as ms

try:  # pragma: no cover - optional
    import pysat  # noqa: F401
except Exception:  # noqa: BLE001
    pysat = None


def func_table(n, fns):
    r = np.arange(1 << n)
    x = [(r >> k) & 1 for k in range(n)]
    return np.stack([f(x) for f in fns], axis=1).astype(np.uint8)


class VerifyTests(unittest.TestCase):
    def test_hand_circuit(self):
        # out0 = x0 x1 ^ x2, out1 = x0 x1 x2 (chained), n = 3
        F = func_table(3, [lambda x: (x[0] & x[1]) ^ x[2], lambda x: x[0] & x[1] & x[2]])
        c = ms.Circuit(3, [((1,), (2,)), ((4,), (3,))], [(4, 3), (5,)])
        v = ms.verify(c, F)
        self.assertTrue(v["ok"])
        self.assertEqual(v["ands"], 2)
        self.assertEqual(v["peak_live"], 1)
        bad = ms.Circuit(3, [((1,), (2,)), ((4,), (3,))], [(4,), (5,)])
        self.assertFalse(ms.verify(bad, F)["ok"])
        with self.assertRaises(ValueError):
            ms.verify(ms.Circuit(3, [((5,), (1,))], [(), ()]), F)

    def test_peak_live(self):
        # g0, g1 read by g2; g3 reads g2: peak 2 (g0, g1 alive at g2's time; g2 itself live)
        c = ms.Circuit(2, [((1,), (2,)), ((1,), (0, 2)), ((3,), (4,)), ((5,), (1,))], [(6,)])
        self.assertEqual(ms.peak_live(c), 3)

    def test_bounds(self):
        lb = ms.lower_bounds(128 * 8, 7, 8, 15)
        self.assertAlmostEqual(lb["chained_naive"], 1024 / 52)
        self.assertGreater(lb["chained_ref"], 0)
        self.assertEqual(ms.lower_bounds(256 * 8, 8, 8, 15)["twopool_naive"], float("inf"))

    def test_masks(self):
        au, av = ms.class_masks(["a", "b", "t"], 4, 10, hi_bits=2)
        # n=4: x_lo = signals 1,2; x_hi = 3,4; gate a = 5, b = 6
        self.assertEqual(list(np.nonzero(au[2])[0]), [0, 3, 4, 5])
        self.assertEqual(list(np.nonzero(av[2])[0]), [0, 1, 2, 6])
        au, av = ms.class_masks(["g"] * 5, 3, 3)
        self.assertEqual(list(np.nonzero(au[4])[0]), [0, 1, 2, 3, 6, 7])  # window W-1 = 2


class SearchTests(unittest.TestCase):
    def test_local_search_ip(self):
        # inner product x0x1 ^ x2x3 ^ x4x5 on n=6: MC = 3
        F = func_table(6, [lambda x: (x[0] & x[1]) ^ (x[2] & x[3]) ^ (x[4] & x[5])])
        res = ms.local_search(F, 6, "chained", 8, n_start=6, budget_s=20, seed=1,
                              sweep_iters=50_000)
        self.assertIsNotNone(res["best"])
        self.assertTrue(ms.verify(res["best"], F)["ok"])
        self.assertLessEqual(res["best_n"], 4)

    def test_local_search_random_small(self):
        rng = np.random.default_rng(3)
        F = rng.integers(0, 2, size=(16, 3)).astype(np.uint8)
        for cls, kw in (("chained", {}), ("pool", {"pool": 4}),
                        ("twopool", {"split": (1, 3), "hi_bits": 2})):
            res = ms.local_search(F, 4, cls, 6, n_start=10, budget_s=10, seed=2,
                                  sweep_iters=30_000, **kw)
            self.assertIsNotNone(res["best"], cls)
            v = ms.verify(res["best"], F)
            self.assertTrue(v["ok"], cls)
            self.assertLessEqual(v["peak_live"], 6, cls)

    def test_linear_construct_classes(self):
        rng = np.random.default_rng(5)
        F = rng.integers(0, 2, size=(64, 5)).astype(np.uint8)
        # a degree-2 monomial pool caps the degree at 4 < 6: the span saturates
        with self.assertRaises(RuntimeError):
            ms.linear_construct(F, 6, "pool", 10, K=10, pool_kind="mono")
        for cls, kw in (("pool", {"K": 10, "pool_kind": "rand"}),
                        ("twopool", {"split": (4, 4), "hi_bits": 3})):
            c = ms.linear_construct(F, 6, cls, 10, rng=np.random.default_rng(1), **kw)
            v = ms.verify(c, F)
            self.assertTrue(v["ok"], cls)
            self.assertLessEqual(v["peak_live"], 10)
            # the circuit respects its class read masks
            au, av = ms.class_masks(c.kinds, 6, 10, kw.get("hi_bits", 0))
            for i, (u, w) in enumerate(c.gates):
                self.assertTrue(all(au[i, s] for s in u) and all(av[i, s] for s in w), (cls, i))
            res = ms.local_search(F, 6, cls, 10, n_start=0, budget_s=5, seed=0, init=c,
                                  sweep_iters=20_000, hi_bits=kw.get("hi_bits", 0))
            self.assertLessEqual(res["best_n"], c.num_ands)
            self.assertTrue(ms.verify(res["best"], F)["ok"])

    def test_linear_construct_bilinear_last(self):
        rng = np.random.default_rng(8)
        F = rng.integers(0, 2, size=(64, 4)).astype(np.uint8)
        for t in (0, 8):
            c = ms.linear_construct(F, 6, "pool", 10, K=10, pool_kind="rand",
                                    rng=np.random.default_rng(1), bilinear_t=t)
            v = ms.verify(c, F)
            self.assertTrue(v["ok"], t)
            self.assertLessEqual(v["peak_live"], 10)

    @unittest.skipIf(pysat is None, "python-sat not installed")
    def test_sat_exact(self):
        F = func_table(4, [lambda x: (x[0] & x[1]) ^ (x[2] & x[3]), lambda x: x[0] & x[1] & x[2]])
        res = ms.sat_minimize(F, 4, timeout_s=30)
        self.assertEqual(res["P"], 3)  # x0x1 shared; x2x3; (x0x1)x2
        self.assertTrue(res["proven"])
        self.assertTrue(ms.verify(res["circuit"], F)["ok"])


if __name__ == "__main__":
    unittest.main()
