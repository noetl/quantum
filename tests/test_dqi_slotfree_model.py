"""Slot-free BM model (round 4): exact decode, exact reversal, batch model == scalar model."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes
from vqcc.dqi_slotfree_batch import decode_ok, forward
import itertools

from vqcc.dqi_slotfree_batch import Tables
from vqcc.dqi_slotfree_model import (Dirty, SlotFreeOptions, bm_forward, bm_reverse, dgeom,
                                     exact_depth, exact_options, is_initial, locator,
                                     max_jump_error, proportional, push_trace, required_depth)


def exact_for(f):
    """The exact decoder for f's size: depth t - 1 (the proven bound), full windows, exact D."""
    return exact_options(f.p.t)


EXACT = exact_options(Params().t)  # full instance: depth 34


def _batch_failures(f, S, pos, w, depth):
    o = SlotFreeOptions(depth=depth, dslack=None, sslack=None, dbits=None)
    res = forward(f, S, o)
    return int((~(decode_ok(f, res["lam"], pos, w) & ~res["dirty"])).sum())


def _all_errors(f):
    """Syndromes / padded positions / weights of EVERY input with <= t errors (vectorised)."""
    p, tb = f.p, Tables(f)
    rows = np.arange(1, p.n + 1, dtype=np.int64)[None, :, None]
    Ss, poss, ws = [], [], []
    for w in range(p.t + 1):
        cl = list(itertools.combinations(range(p.m), w))
        vl = list(itertools.product(range(1, 1 << p.degree), repeat=w))
        combos = np.array(cl, dtype=np.int64).reshape(len(cl), w)
        vals = np.array(vl, dtype=np.int64).reshape(len(vl), w)
        P = np.repeat(combos, len(vals), axis=0)
        V = np.tile(vals, (len(combos), 1))
        if w:
            ex = (tb.log[V][:, None, :] + rows * P[:, None, :]) % p.order
            S = np.bitwise_xor.reduce(tb.exp[ex], axis=2)
        else:
            S = np.zeros((1, p.n), dtype=np.int64)
        pad = np.full((len(S), p.t), -1, dtype=np.int64)
        pad[:, :w] = P
        Ss.append(S)
        poss.append(pad)
        ws.append(np.full(len(S), w))
    return np.concatenate(Ss), np.concatenate(poss), np.concatenate(ws)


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
                        self.roundtrip(f, e, exact_for(f))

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
        (D = r - 2 nu reaches 64) only for nu <= 3.  A wrapped D looks like D <= -2, so the
        wrapped rounds are false push rounds (alpha = 0): one fails if it evicts a nonzero stack
        entry (a genuine earlier push) or meets Bt_0 != 0.  scripts/dqi_dreg_wrap.py 30000:
        5 of 30,000 random 2-error inputs fail, all by eviction (verifier weight of nu <= 3:
        7e-21)."""

        self.assertEqual(dgeom(70, EXACT), (8, 128, 255))
        self.assertEqual(dgeom(70, SlotFreeOptions()), (7, 64, 127))
        self.assertEqual(dgeom(16, EXACT)[0], 6)
        f = Field(Params())
        rng = np.random.default_rng(12)
        for w in (4, 5):
            for e in [random_error(f, rng, w) for _ in range(3)]:
                self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None))
        # A 2-error input whose wrapped round 68 (a false push) evicts the alpha it pushed at
        # round 2: the 7-bit model flags it Dirty, the exact width decodes.
        e = {1574: 3071, 179: 3193}
        with self.assertRaisesRegex(Dirty, r"^round 68: A erasure"):
            self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None))
        self.roundtrip(f, e, SlotFreeOptions(depth=1, dslack=None, sslack=None, dbits=None))

    def test_exact_depth_is_t_minus_1(self):
        self.assertEqual(exact_depth(35), 34)
        self.assertEqual(EXACT, SlotFreeOptions(depth=34, dslack=None, sslack=None, dbits=None))
        self.assertEqual([exact_depth(t) for t in (0, 1, 2, 3)], [1, 1, 1, 2])

    def test_codex_stack_counterexample(self):
        """Codex review: a weight-4 promised input with three push rounds (4, 5, 6), all with a
        nonzero alpha.  Depth 2 with full windows and exact D is NOT exact: push 3 (round 6)
        evicts round 4's alpha into A, whose erasure then fails.  Depth 3 (and t - 1) decode."""
        f = Field(Params())
        e = {0: 1, 585: 1198, 1170: 1, 1755: 937}
        S = syndromes(f, e)
        self.assertEqual(push_trace(f, S), [(4, True), (5, True), (6, True)])
        self.assertEqual(required_depth(f, S), 3)
        with self.assertRaisesRegex(Dirty, r"^round 6: A erasure"):
            bm_forward(f, S, SlotFreeOptions(depth=2, dslack=None, sslack=None, dbits=None))
        self.roundtrip(f, e, SlotFreeOptions(depth=3, dslack=None, sslack=None, dbits=None))
        self.roundtrip(f, e, EXACT)

    def test_max_jump_needs_t_minus_1(self):
        """Adversarial maximum jump on the full instance: S_0..S_33 = 0, one jump 0 -> 35 at
        round 34, then 34 push rounds (35..68) whose first alpha is nonzero: depth 33 fails,
        depth 34 = t - 1 decodes and reverses exactly (the bound is tight)."""
        f = Field(Params())
        rng = np.random.default_rng(34)
        for _ in range(3):
            pos = sorted(rng.choice(f.p.m, size=f.p.t, replace=False).tolist())
            e = max_jump_error(f, pos)
            S = syndromes(f, e)
            self.assertFalse(any(S[: f.p.t - 1]))
            self.assertNotEqual(S[f.p.t - 1], 0)
            tr = push_trace(f, S)
            self.assertEqual([r for r, _ in tr], list(range(f.p.t, 2 * f.p.t - 1)))
            self.assertEqual(required_depth(f, S), 34)
            with self.assertRaises(Dirty):
                bm_forward(f, S, SlotFreeOptions(depth=33, dslack=None, sslack=None, dbits=None))
            self.roundtrip(f, e, EXACT)

    def test_exact_depth_exhaustive_small_fields(self):
        """EVERY input with <= t errors: GF(8) (m 7, n 4: 1,079 inputs) and GF(16) (m 15, n 6:
        1,559,476 inputs).  Depth t - 1 never fails (dirty or wrong decode); depth t - 2 >= 1
        fails on some (6,300 for GF(16)), so t - 1 is the exact bound there."""
        for (m, n, d, below) in ((7, 4, 3, None), (15, 6, 4, 6300)):
            f = Field(Params(m=m, n=n, degree=d))
            S, pos, w = _all_errors(f)
            self.assertEqual(_batch_failures(f, S, pos, w, exact_depth(f.p.t)), 0)
            if below is not None:
                self.assertEqual(_batch_failures(f, S, pos, w, exact_depth(f.p.t) - 1), below)

    def test_exact_depth_adversarial_larger_fields(self):
        """GF(32) / GF(64) (t = 4 / 5): random weight-t inputs plus maximum-jump inputs; depth
        t - 1 never fails, depth t - 2 fails on the maximum-jump inputs."""
        for (m, n, d) in ((31, 8, 5), (63, 10, 6)):
            f = Field(Params(m=m, n=n, degree=d))
            rng = np.random.default_rng(m)
            jumps = [max_jump_error(f, sorted(rng.choice(m, size=f.p.t, replace=False).tolist()))
                     for _ in range(100)]
            errs = jumps + [random_error(f, rng, w) for w in range(f.p.t + 1) for _ in range(2000)]
            S = np.array([syndromes(f, e) for e in errs], dtype=np.int64)
            pos = np.full((len(errs), f.p.t), -1, dtype=np.int64)
            for k, e in enumerate(errs):
                pos[k, :len(e)] = list(e)
            w = np.array([len(e) for e in errs])
            self.assertEqual(_batch_failures(f, S, pos, w, exact_depth(f.p.t)), 0)
            self.assertGreater(_batch_failures(f, S[:100], pos[:100], w[:100],
                                               exact_depth(f.p.t) - 1), 50)

    def test_zero_runs_need_stack(self):
        """A zero discrepancy before convergence forces a lossy retain; depth 0 would lose it."""
        f = Field(Params(m=15, n=6, degree=4))
        rng = np.random.default_rng(9)
        seen = 0
        for _ in range(3000):
            e = random_error(f, rng, int(rng.integers(1, 4)))
            info = []
            S = syndromes(f, e)
            st = bm_forward(f, S, exact_for(f), info)
            if any(s and dl for _, dl, _, s in info):
                seen += 1
                bm_reverse(f, st, S, exact_for(f))
                self.assertTrue(is_initial(f.p, exact_for(f), st))
        self.assertGreater(seen, 10)

    def test_batch_matches_scalar(self):
        for p in (Params(), Params(m=31, n=8, degree=5)):
            f = Field(p)
            rng = np.random.default_rng(11)
            errs = [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(150)]
            for o in (SlotFreeOptions(), SlotFreeOptions(1, 0, 0), exact_for(f),
                      SlotFreeOptions(1, 0, None)):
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
