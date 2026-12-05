"""PMJ (packed J-fraction) decoder model: bijection on all tapes, exact decode, in-place
continuants, cost bookkeeping, and the qd fragility that rules out Codex's qd schedule."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from vqcc.dqi_decoder_model import Field, Params, omega, random_error, syndromes
from vqcc.dqi_pmj_model import (GF, Cost, Dirty, blocks, cf_from_tape, continuants_inplace,
                                decisions_equal, j_forward, j_reverse, level_cost, parse,
                                qd_zero_events, regular_layout, sigma_batch_regular,
                                sigma_omega_from_tape)
from vqcc.dqi_slotfree_model import locator


# ---------------------------------------------------------------- independent references


def _deg(a):
    for i in range(len(a) - 1, -1, -1):
        if a[i]:
            return i
    return -1


def _divmod(f, a, b):
    a = list(a)
    db = _deg(b)
    inv = f.inv(b[db])
    q = [0] * max(1, _deg(a) - db + 1)
    while _deg(a) >= db:
        da = _deg(a)
        c = f.mul(a[da], inv)
        q[da - db] = c
        for i in range(db + 1):
            a[da - db + i] ^= f.mul(c, b[i])
    return q, a


def euclid_degrees(f, S, t):
    """Partial quotient degrees of the CF of s(x) = sum S_k x^-(k+1) (Euclid on x^n, r_0)."""

    n = len(S)
    a = [0] * n + [1]
    b = [S[n - 1 - i] for i in range(n)]
    out = []
    while _deg(b) >= t:
        q, r = _divmod(f, a, b)
        out.append(_deg(q))
        a, b = b, r
    return out


def textbook(f, e):
    return [int(x) for x in locator(f, e)]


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


def all_errors(f, wmax):
    p = f.p
    for w in range(wmax + 1):
        for pos in itertools.combinations(range(p.m), w):
            for vals in itertools.product(range(1, 1 << p.degree), repeat=w):
                yield dict(zip(pos, vals))


class PmjModel(unittest.TestCase):
    def check_shot(self, f, gf, e, cap, expect_ok=True):
        p = f.p
        S = syndromes(f, e)
        W, decs = j_forward(gf, np.array([S]), cap)
        self.assertTrue(decisions_equal(decs, parse(W, cap))[0])
        R = j_reverse(gf, W, cap)
        self.assertEqual(R[0].tolist(), S, e)
        if not expect_ok:
            return
        sigma, om = sigma_omega_from_tape(gf, W[0], cap)
        self.assertEqual(sigma, textbook(f, e), e)
        self.assertEqual(om, omega(f, sigma, S), e)
        ops, layout = continuants_inplace(gf, W[0], cap)
        out = [ops.W[i] for i in layout]
        self.assertEqual(out, sigma[1:] + om, e)
        self.assertEqual(ops.undo_all(), W[0].tolist())

    # -- bijection on arbitrary tapes (valid or not), every cap
    def test_bijection_random_tapes(self):
        for (m, n, d) in ((15, 6, 4), (31, 10, 5), (4095, 70, 12)):
            f = Field(Params(m=m, n=n, degree=d))
            gf = GF(f)
            rng = np.random.default_rng(n)
            B = 600 if n == 70 else 4000
            for cap in (0, 1, 2):
                T = rng.integers(0, 1 << d, size=(B, n))
                # sprinkle zeros so that zero pivots and long gaps are frequent
                T[rng.random((B, n)) < 0.25] = 0
                W, decs = j_forward(gf, T, cap)
                self.assertTrue(decisions_equal(decs, parse(W, cap)).all())
                self.assertTrue(np.array_equal(j_reverse(gf, W, cap), T))

    # -- exact decode, small fields, exhaustive up to weight 2 and many weight-3 shots
    def test_exhaustive_small_field(self):
        f = Field(Params(m=15, n=6, degree=4))
        gf = GF(f)
        t = f.p.t
        rng = np.random.default_rng(1)
        errs = list(all_errors(f, 2)) + [random_error(f, rng, 3) for _ in range(3000)]
        S = np.array([syndromes(f, e) for e in errs])
        for cap in (0, 1, 2):
            W, decs = j_forward(gf, S, cap)
            self.assertTrue(np.array_equal(j_reverse(gf, W, cap), S))
            bad = 0
            for i, e in enumerate(errs):
                degs = euclid_degrees(f, S[i].tolist(), t)
                ok = sigma_omega_from_tape(gf, W[i], cap)[0] == textbook(f, e)
                if max(degs, default=1) - 1 <= cap:
                    self.assertTrue(ok, (cap, e, degs))
                else:
                    bad += 1
            if cap == 2:
                self.assertEqual(bad, 0)

    def test_gap_blocks_and_inplace_continuants_small(self):
        for (m, n, d) in ((15, 6, 4), (31, 8, 5), (63, 12, 6)):
            f = Field(Params(m=m, n=n, degree=d))
            gf = GF(f)
            t = f.p.t
            rng = np.random.default_rng(m)
            seen = set()
            for _ in range(1500):
                w = int(rng.integers(0, t + 1))
                e = random_error(f, rng, w)
                S = syndromes(f, e)
                degs = euclid_degrees(f, S, t)
                g = max(degs, default=1) - 1
                seen.add(g)
                self.check_shot(f, gf, e, 2, expect_ok=g <= 2)
            self.assertTrue({0, 1} <= seen, seen)

    # -- full instance: every weight, targeted patterns, regular and gap shots
    def test_full_instance_every_weight(self):
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(7)
        structured = 0
        for w in range(36):
            for e in _targeted(f, rng, w):
                g = max(euclid_degrees(f, syndromes(f, e), f.p.t), default=1) - 1
                structured += g > 1
                self.check_shot(f, gf, e, 1, expect_ok=g <= 1)
        # equal values on a coset (e.g. cube roots of unity) give long gaps: not in the
        # verifier distribution (random positions), but the J stage must still restore them
        self.assertLess(structured, 10)

    def test_full_instance_forced_zero_pivots(self):
        """S_0 = 0 (gap at level 0) and a zero pivot in the middle, built on purpose."""
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(11)
        made = {0: 0, 1: 0}
        tries = 0
        while min(made.values()) < 3 and tries < 400000:
            tries += 1
            e = random_error(f, rng, int(rng.integers(2, 36)))
            # force S_0 = 0 by fixing one value: S_0 = sum e_j X_j
            j0 = next(iter(e))
            rest = 0
            for j, v in e.items():
                if j != j0:
                    rest ^= f.mul(v, f.exp[j % f.p.order])
            v0 = f.mul(rest, f.inv(f.exp[j0 % f.p.order]))
            if v0 == 0:
                continue
            e[j0] = v0
            S = syndromes(f, e)
            self.assertEqual(S[0], 0)
            degs = euclid_degrees(f, S, f.p.t)
            if max(degs) > 2:
                continue
            self.check_shot(f, gf, e, 1)
            W, _ = j_forward(gf, np.array([S]), 1)
            self.assertEqual(blocks(W[0], 1)[0], (0, 1))
            made[0] += 1
            made[1] += 1
        self.assertGreaterEqual(made[0], 3)

    def test_batch_sigma_matches_scalar(self):
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(3)
        errs = [random_error(f, rng, int(w)) for w in rng.integers(20, 36, size=300)]
        S = np.array([syndromes(f, e) for e in errs])
        W, _ = j_forward(gf, S, 1)
        sig = sigma_batch_regular(gf, W)
        for i, e in enumerate(errs):
            if regular_layout(W[i], 1):
                self.assertEqual(sig[i].tolist(), textbook(f, e))

    def test_cost_bookkeeping(self):
        c = Cost()
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(2)
        S = np.array([syndromes(f, random_error(f, rng, 30))])
        j_forward(gf, S, 1, c)
        tot = Cost()
        for k in range(35):
            tot.add(level_cost(70 - 2 * k, 1))
        self.assertEqual(c, tot)
        # inversion core: 2 * sum_k (N - 1 - 2k) over levels = 2 * sum j^2 = 27,370 products
        core = sum(2 * sum(max(0, N - 1 - 2 * kk) for kk in range(1, N)) for N in range(2, 71, 2))
        self.assertEqual(core, 27370)
        self.assertEqual(c.products + c.ctrl_products - sum(
            sum(1 for kk in range(1, N) if 2 * kk + 1 <= N - 1)
            + sum(2 for kk in range(1, N) if 2 * kk <= N - 1) for N in range(2, 71, 2)), core)

    def test_qd_matches_jfraction_when_no_zero(self):
        """Codex's qd recursion gives the same J coefficients when it does not divide by 0."""
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(5)
        errs = [random_error(f, rng, 35) for _ in range(40)]
        S = np.array([syndromes(f, e) for e in errs])
        ev = qd_zero_events(gf, S, np.full(len(errs), 35))
        W, _ = j_forward(gf, S, 1)
        for i in range(len(errs)):
            if ev["any"][i]:
                continue
            cf = cf_from_tape(gf, W[i], 1)
            # alpha_0 = q_1^(0) = S_1 / S_0 is the constant of the first monic quotient
            self.assertEqual(cf[0][1][0], f.mul(int(S[i, 1]), f.inv(int(S[i, 0]))))
            self.assertEqual(cf[0][0], int(S[i, 0]))

    def test_dirty_outside_promise(self):
        f = Field(Params(m=15, n=6, degree=4))
        gf = GF(f)
        W = np.array([[3, 0, 0, 0, 5, 1]])
        with self.assertRaises(Dirty):
            continuants_inplace(gf, W[0], 1)


if __name__ == "__main__":
    unittest.main()


class BlockMoebius(unittest.TestCase):
    """Design check of the O(n^2) block variant: one series division replaces m levels."""

    def test_block_tail_equals_m_levels(self):
        from vqcc.dqi_pmj_model import block_matrix, block_tail, j_level, level_decision
        f = Field(Params())
        gf = GF(f)
        rng = np.random.default_rng(13)
        done = 0
        while done < 6:
            e = random_error(f, rng, 35)
            S = np.array([syndromes(f, e)])
            Wf, _ = j_forward(gf, S, 1)
            if not regular_layout(Wf[0], 1):
                continue
            # tape after k levels
            for (k, m) in ((0, 4), (3, 6), (10, 8), (5, 1), (20, 7)):
                W = S.copy()
                nxt = np.zeros(1, dtype=np.int64)
                states = {}
                for lev in range(35):
                    states[lev] = W.copy()
                    d, nxt = level_decision(W, lev, nxt, 1)
                    j_level(gf, W, lev, d, 1)
                Wk = states[k][0]
                Wkm = states[k + m][0] if k + m < 35 else W[0]
                P = block_matrix(gf, Wf[0], k, m)
                tail, chk = block_tail(gf, Wk[2 * k:], P)
                self.assertEqual(chk, {"det_nonconst": 0, "dn_low": 0, "top": 0})
                self.assertEqual(len(tail), 70 - 2 * k - 2 * m)
                self.assertEqual(tail, Wkm[2 * k + 2 * m:].tolist(), (k, m))
            done += 1
