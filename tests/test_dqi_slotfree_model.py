"""Slot-free BM model (round 4): exact decode, exact reversal, batch model == scalar model."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes
from vqcc.dqi_slotfree_batch import decode_ok, forward
from vqcc.dqi_slotfree_model import (Dirty, SlotFreeOptions,
    dgeom, bm_forward, bm_reverse, is_initial,
                                     locator, proportional)

EXACT = SlotFreeOptions(depth=6, dslack=None, sslack=None, dbits=None)


def _targeted(f, rng, w):
    p = f.p
    kinds = [random_error(f, rng, w)]
    if w:
        start = int(rng.integers(0, p.m))
        kinds.append({(start + k) % p.m: int(rng.integers(1, 1 << p.degree)) for k in range(w)})
        kinds.append({k: 1 for k in range(w)})
        step = max(1, p.m // w)
        kinds.append({(k * step) % p.m: 7 % ((1 << p.degree) - 1) + 1 for k in range(w)})
    return kinds


class SlotFreeModel(unittest.TestCase):
    def roundtrip(self, f, e, o):
        S = syndromes(f, e)
        st = bm_forward(f, S, o)
        self.assertTrue(proportional(f, st.lam, locator(f, e)), e)
        bm_reverse(f, st, S, o)
        self.assertTrue(is_initial(f.p, o, st))

    def test_exact_windows_all_weights_small(self):
        for (m, n, d, reps) in ((15, 6, 4, 150), (31, 8, 5, 80), (63, 10, 6, 40), (255, 16, 8, 20)):
            f = Field(Params(m=m, n=n, degree=d))
            rng = np.random.default_rng(n)
            for w in range(f.p.t + 1):
                for _ in range(reps):
                    for e in _targeted(f, rng, w):
                        self.roundtrip(f, e, EXACT)

    def test_exact_windows_full_instance(self):
        f = Field(Params())
        rng = np.random.default_rng(5)
        for w in list(range(0, 36)):
            for e in _targeted(f, rng, w):
                self.roundtrip(f, e, EXACT)

    def test_default_options_full_instance(self):
        f = Field(Params())
        rng = np.random.default_rng(6)
        o = SlotFreeOptions()
        bad = 0
        for w in range(4, 36):  # w <= 3: the 7-bit Dreg wraps (test_dreg_width)
            for e in _targeted(f, rng, w)[:1] * 1 + [random_error(f, rng, w) for _ in range(3)]:
                try:
                    self.roundtrip(f, e, o)
                except (Dirty, AssertionError):
                    bad += 1
        self.assertEqual(bad, 0)

    def test_dreg_width(self):
        """Exact width is 8 bits for n = 70; the default 7 bits is exact for >= 4 errors and wraps
        (D = 70 - 2 nu > 63 at the end) only for nu <= 3; a wrapped round fails only if it also
        sees Bt_0 != 0 (about 4e-4 of 2-error inputs; verifier weight of nu <= 3: 7e-21)."""

        self.assertEqual(dgeom(70, EXACT), (8, 128, 255))
        self.assertEqual(dgeom(70, SlotFreeOptions()), (7, 64, 127))
        self.assertEqual(dgeom(16, EXACT)[0], 6)
        f = Field(Params())
        rng = np.random.default_rng(12)
        for w in (4, 5):
            for e in [random_error(f, rng, w) for _ in range(3)]:
                self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None))
        # A 2-error input whose wrapped D meets a nonzero Bt_0 (11 of 30,000 random 2-error inputs
        # do; scripts/dqi_dreg_wrap.py): the 7-bit model flags it Dirty, the exact width decodes.
        e = {1574: 3071, 179: 3193}
        with self.assertRaises(Dirty):
            self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None))
        self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None, dbits=None))

    def test_zero_runs_need_stack(self):
        """A zero discrepancy before convergence forces a lossy retain; depth 0 would lose it."""
        f = Field(Params(m=15, n=6, degree=4))
        rng = np.random.default_rng(9)
        seen = 0
        for _ in range(3000):
            e = random_error(f, rng, int(rng.integers(1, 4)))
            info = []
            S = syndromes(f, e)
            st = bm_forward(f, S, EXACT, info)
            if any(s and dl for _, dl, _, s in info):
                seen += 1
                bm_reverse(f, st, S, EXACT)
                self.assertTrue(is_initial(f.p, EXACT, st))
        self.assertGreater(seen, 10)

    def test_batch_matches_scalar(self):
        for p in (Params(), Params(m=31, n=8, degree=5)):
            f = Field(p)
            rng = np.random.default_rng(11)
            errs = [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(150)]
            for o in (SlotFreeOptions(), SlotFreeOptions(1, 0, 0), EXACT, SlotFreeOptions(1, 0, None)):
                S = np.array([syndromes(f, e) for e in errs], dtype=np.int64)
                pos = np.full((len(errs), p.t), -1, dtype=np.int64)
                for k, e in enumerate(errs):
                    pos[k, :len(e)] = list(e)
                res = forward(f, S, o)
                ok = decode_ok(f, res["lam"], pos, np.array([len(e) for e in errs]))
                for k, e in enumerate(errs):
                    try:
                        st = bm_forward(f, list(S[k]), o)
                        dirty = False
                    except Dirty:
                        dirty = True
                    self.assertEqual(bool(res["dirty"][k]), dirty)
                    if not dirty:
                        self.assertEqual(list(res["lam"][k]), st.lam)
                        self.assertEqual(bool(ok[k]), proportional(f, st.lam, locator(f, e)))


if __name__ == "__main__":
    unittest.main()
