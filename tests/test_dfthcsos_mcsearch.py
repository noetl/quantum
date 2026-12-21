"""Gap-test search engine on synthetic tables (no competition data)."""

from __future__ import annotations

import unittest
from unittest import mock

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


class BilinearFastTests(unittest.TestCase):
    """Arbitrary-width bilinear last-product search (N > 63 syndrome bits)."""

    def test_gf2_helpers_wide(self):
        rng = np.random.default_rng(3)
        N = 200
        cols = [int.from_bytes(rng.bytes(26), "little") & ((1 << N) - 1) for _ in range(40)]
        sel = [i for i in range(40) if rng.random() < 0.5]
        tgt = 0
        for i in sel:
            tgt ^= cols[i]
        self.assertTrue(ms._gf2_in_span_fast(cols, tgt, N))
        mask = ms._gf2_solve_mask(cols, tgt)
        acc = 0
        for i in range(40):
            if mask >> i & 1:
                acc ^= cols[i]
        self.assertEqual(acc, tgt)
        out = (1 << (N - 1)) | (1 << 3)  # random 40 columns cannot span 200 dims
        self.assertFalse(ms._gf2_in_span_fast(cols, out, N))
        self.assertIsNone(ms._gf2_solve_mask(cols, out))
        self.assertTrue(ms._gf2_in_span_fast(cols, 0, N))

    def _setup(self, R=180, n=8, K=24):
        rng = np.random.default_rng(11)
        F = rng.integers(0, 2, size=(R, 3)).astype(np.uint8)
        gates = ms._monomial_pool(list(range(n)), K, {k: 1 + k for k in range(n)}, 1 + n)
        circ = ms.Circuit(n, list(gates), [() for _ in range(3)], ["p"] * len(gates))
        sig = ms._row_ints(ms.signal_values(circ, R))
        base = ms._Span()
        for x in sig:
            base.add(x)
        return R, sig, base, [pv for pv, _ in base.piv.values()]

    def test_planted_product_found_beyond_63_bits(self):
        R, sig, base, cur = self._setup()
        self.assertGreater(R - len(cur), 63)  # N > 63: the old numba search returned None
        u_side = list(range(len(sig)))
        v_side = [0, 28]
        u0 = (30, 31, 32)
        f = ms._xor_sigs(sig, u0) & sig[28]
        self.assertIsNone(base.express(f))  # a genuinely new product
        bil = ms._bilinear_last_fast(cur, f, R, u_side, v_side, sig, 16, np.random.default_rng(0))
        self.assertIsNotNone(bil)
        y = ms._xor_sigs(sig, bil[0]) & ms._xor_sigs(sig, bil[1])
        self.assertIsNotNone(base.express(f ^ y))
        self.assertEqual(bil[1], (28,))

    def test_degenerate_inputs_return_none(self):
        R, sig, base, cur = self._setup()
        rng = np.random.default_rng(0)
        u_side = list(range(len(sig)))
        self.assertIsNone(ms._bilinear_last_fast(cur, cur[0], R, u_side, [0, 28], sig, 8, rng))  # f in span
        self.assertIsNone(ms._bilinear_last_fast(cur, 1 << 100, R, u_side, [0], sig, 8, rng))  # no v forms

    def test_linear_construct_bilinear_d_wide_tables(self):
        for R in (160, 200):
            F = np.random.default_rng(R).integers(0, 2, size=(R, 4)).astype(np.uint8)
            for d in (3, 6):
                with self.subTest(R=R, d=d):
                    c = ms.linear_construct(F, 8, "pool", 24, K=24, pool_kind="rand",
                                            rng=np.random.default_rng(2), order=list(range(4)),
                                            bilinear_d=d)
                    v = ms.verify(c, F)
                    self.assertTrue(v["ok"])
                    self.assertLessEqual(v["peak_live"], 24)

    def test_linear_construct_bilinear_d_twopool(self):
        R = 180
        F = np.random.default_rng(4).integers(0, 2, size=(R, 3)).astype(np.uint8)
        c = ms.linear_construct(F, 8, "twopool", 24, split=(10, 14), hi_bits=4,
                                rng=np.random.default_rng(1), bilinear_d=4)
        self.assertTrue(ms.verify(c, F)["ok"])

    def test_bilinear_d_zero_is_baseline(self):
        F = np.random.default_rng(9).integers(0, 2, size=(170, 4)).astype(np.uint8)

        def build(**kw):
            return ms.linear_construct(F, 8, "pool", 24, K=24, pool_kind="rand",
                                       rng=np.random.default_rng(5), order=[2, 0, 3, 1], **kw)

        base = build().to_json()
        self.assertEqual(build(bilinear_d=0).to_json(), base)

    def test_bilinear_branch_fires_and_reduces_products(self):
        # Found by a small deterministic search: same rng seed, bilinear_d=0 vs 6.
        F = np.random.default_rng(10000).integers(0, 2, size=(100, 4)).astype(np.uint8)
        calls = {"n": 0, "hit": 0}
        real = ms._bilinear_last_fast

        def spy(*a, **k):
            calls["n"] += 1
            r = real(*a, **k)
            calls["hit"] += r is not None
            return r

        def build(d):
            return ms.linear_construct(F, 8, "pool", 24, K=24, pool_kind="rand",
                                       rng=np.random.default_rng(1), order=list(range(4)),
                                       bilinear_d=d)

        with mock.patch.object(ms, "_bilinear_last_fast", spy):
            c0 = build(0)
            self.assertEqual(calls["n"], 0)  # off: the search is never entered
            c1 = build(6)
        self.assertGreater(calls["n"], 0)
        self.assertGreater(calls["hit"], 0)  # the search found a product, not just ran
        self.assertTrue(ms.verify(c0, F)["ok"])
        self.assertTrue(ms.verify(c1, F)["ok"])
        self.assertLess(len(c1.gates), len(c0.gates))
        self.assertNotEqual(c0.to_json(), c1.to_json())

    def test_bilinear_d_above_cap_refused(self):
        F = np.zeros((16, 1), dtype=np.uint8)
        self.assertEqual(ms.MAX_BILINEAR_D, 24)
        with self.assertRaises(ValueError):
            ms.linear_construct(F, 4, "pool", 4, K=4, bilinear_d=ms.MAX_BILINEAR_D + 1)

    def test_negative_bilinear_d_refused(self):
        F = np.zeros((16, 1), dtype=np.uint8)
        with self.assertRaises(ValueError):
            ms.linear_construct(F, 4, "pool", 4, K=4, bilinear_d=-1)


if __name__ == "__main__":
    unittest.main()
