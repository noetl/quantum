"""Classical model of the original dqi decoder: exact decode over many shots.

Scale with VQCC_DQI_MODEL_SHOTS (default small for a quick suite).  The full gate
(>= 20,000 verifier-distributed shots) runs with VQCC_DQI_MODEL_SHOTS=20000.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from vqcc.dqi_decoder_model import (Field, Params, bm_forward, chien, chien_fast, decode,
                                    decode_phase, omega, omega_inplace_forward,
                                    omega_inplace_reverse, random_error, syndromes, update_top)

SHOTS = int(os.environ.get("VQCC_DQI_MODEL_SHOTS", "300"))
FULL = Params()


def _verifier():
    root = os.environ.get("VQCC_DATA_DIR")
    if not root:
        return None
    path = Path(root) / "verifiers" / "dqi" / "verify_submission_dqi.py"
    if not path.is_file():
        return None
    try:
        import kickmix  # noqa: F401
    except ImportError:
        return None
    spec = importlib.util.spec_from_file_location("_dqi_verifier", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dqi_verifier"] = mod
    spec.loader.exec_module(mod)
    return mod


class SmallInstance(unittest.TestCase):
    def test_all_weights_gf16(self):
        p = Params(m=15, n=6, degree=4)
        f = Field(p)
        rng = np.random.default_rng(1)
        for w in range(p.t + 1):
            for _ in range(200):
                e = random_error(f, rng, w)
                self.assertEqual(decode(f, syndromes(f, e)), e)

    def test_gf32(self):
        p = Params(m=31, n=8, degree=5)
        f = Field(p)
        rng = np.random.default_rng(2)
        for w in range(p.t + 1):
            for _ in range(100):
                e = random_error(f, rng, w)
                S = syndromes(f, e)
                self.assertEqual(decode(f, S), e)
                self.assertEqual(chien(f, *self._lo(f, S)), e)

    @staticmethod
    def _lo(f, S):
        Lam = bm_forward(f, S)[0]
        return Lam, omega(f, Lam, S)


class FullInstance(unittest.TestCase):
    def test_edges(self):
        f = Field(FULL)
        rng = np.random.default_rng(3)
        cases = [{}, {0: 1}, {4094: 4095}, {0: 7, 4094: 9}]
        cases.append(dict(zip(range(35), rng.integers(1, 4096, 35).tolist())))
        cases.append(dict(zip(range(4060, 4095), rng.integers(1, 4096, 35).tolist())))
        cases.append(dict(zip(range(0, 4095, 117), rng.integers(1, 4096, 35).tolist())))
        for e in cases:
            self.assertEqual(decode(f, syndromes(f, e)), e)

    def test_slow_chien_matches(self):
        f = Field(FULL)
        rng = np.random.default_rng(4)
        e = random_error(f, rng, 35)
        S = syndromes(f, e)
        Lam = bm_forward(f, S)[0]
        Om = omega(f, Lam, S)
        self.assertEqual(chien(f, Lam, Om), chien_fast(f, Lam, Om))

    @staticmethod
    def _textbook_states(f, S):
        """Unbounded textbook BM: per step r, (Lam, x^m B, next discrepancy) after the update."""
        n, W = f.p.n, f.p.t + 1
        size = n + W + 4
        Lam = [1] + [0] * (size - 1)
        B = [1] + [0] * (size - 1)
        L, m, b = 0, 1, 1
        out = []

        def disc(Lm, r):
            d = 0
            for i in range(min(r, size - 1) + 1):
                d ^= f.mul(Lm[i], S[r - i])
            return d

        for r in range(n):
            d = disc(Lam, r)
            if d == 0:
                m += 1
            else:
                c = f.mul(d, f.inv(b))
                T = Lam[:]
                for i in range(size - m):
                    Lam[i + m] ^= f.mul(c, B[i])
                if 2 * L <= r:
                    L, B, b, m = r + 1 - L, T, d, 1
                else:
                    m += 1
            Bsh = [0] * m + B[: size - m]
            out.append((Lam[:], Bsh, disc(Lam, r + 1) if r + 1 < n else 0))
        return out

    def test_last_swap_flag_zero(self):
        """f_{n-1} == 0 for every <= t error pattern (any weight, targeted and random, several
        (m, n, degree)), so the circuit drops its qubit, swap and L update.  bm_forward also
        asserts it."""
        rng = np.random.default_rng(11)
        for p in (FULL, Params(m=15, n=6, degree=4), Params(m=31, n=8, degree=5)):
            f = Field(p)
            for w in range(p.t + 1):
                for _ in range(max(2, SHOTS // 36)):
                    S = syndromes(f, random_error(f, rng, w))
                    flags = bm_forward(f, S)[5]
                    self.assertEqual(flags[-1], 0, f"{p} w={w}")
        # targeted: consecutive positions, and positions at the field's wrap-around
        f = Field(FULL)
        for w in (FULL.t - 1, FULL.t):
            for start in (0, FULL.m - w):
                e = {start + k: 1 + k for k in range(w)}
                self.assertEqual(bm_forward(f, syndromes(f, e))[5][-1], 0)

    def test_bound_windows(self):
        """deg Lam <= L, L monotone <= nu; the cyclic Bt never wraps when it is used.

        Against an unbounded textbook BM: whenever the next discrepancy is nonzero (so Bt will be
        read), x^m B has degree <= t (nothing wrapped) and the circuit's Bt / Lam have exactly the
        textbook support (they are scalar multiples of it)."""
        f = Field(FULL)
        W = FULL.t + 1
        rng = np.random.default_rng(5)
        for w in (0, 1, 17, 34, 35):
            e = random_error(f, rng, w)
            S = syndromes(f, e)
            ref = self._textbook_states(f, S)
            seen, used = [], [0]

            def check(r, Lam, Bt, b, L, fl):
                seen.append(L)
                tl, tb, dnext = ref[r]
                if dnext != 0:
                    used[0] += 1
                    self.assertTrue(all(x == 0 for x in tb[W:]), f"w={w} r={r}: x^m B wrapped")
                    self.assertTrue(all(x == 0 for x in tl[W:]))
                    self.assertEqual([i for i in range(W) if Bt[i]], [i for i in range(W) if tb[i]])
                    self.assertEqual([i for i in range(W) if Lam[i]], [i for i in range(W) if tl[i]])

            bm_forward(f, S, check)
            self.assertEqual(seen[-1], w)
            self.assertEqual(seen, sorted(seen))
            if w:
                self.assertGreater(used[0], 0)

    def test_inplace_omega(self):
        """Omega stored in the S registers: equals the fresh Omega, Lam_0 != 0 (and not always 1),
        and the reverse restores the syndromes exactly."""
        f = Field(FULL)
        rng = np.random.default_rng(8)
        not_one = 0
        for w in list(range(36)) * max(1, SHOTS // 36):
            S = syndromes(f, random_error(f, rng, w))
            Lam = bm_forward(f, S)[0]
            self.assertNotEqual(Lam[0], 0)
            not_one += Lam[0] != 1
            R = omega_inplace_forward(f, Lam, S)
            self.assertEqual(R[:FULL.t], omega(f, Lam, S))
            self.assertEqual(omega_inplace_reverse(f, Lam, R)[:FULL.t], S[:FULL.t])
        self.assertGreater(not_one, 0)

    def test_every_weight_random(self):
        f = Field(FULL)
        rng = np.random.default_rng(6)
        for w in range(36):
            for _ in range(max(1, SHOTS // 36 // 4)):
                e = random_error(f, rng, w)
                self.assertEqual(decode(f, syndromes(f, e)), e)

    def test_update_bound_half(self):
        """B1: the BM update runs over i <= ceil(r/2).  bm_forward(bm_bound="half") asserts on every
        step that each omitted c*Bt_i is 0; here it runs over every weight 0..t (random and
        targeted: consecutive / wrap-around / spread positions, equal values), on the full and
        small instances, and Lam / flags / slots equal the "full" run exactly."""
        rng = np.random.default_rng(31)
        for p in (FULL, Params(m=15, n=6, degree=4), Params(m=31, n=8, degree=5),
                  Params(m=15, n=4, degree=4)):
            f = Field(p)
            cases = []
            for w in range(p.t + 1):
                cases += [random_error(f, rng, w) for _ in range(max(2, SHOTS // 36))]
                cases.append({k: 1 + k % (p.order) for k in range(w)})
                cases.append({p.m - 1 - k: 1 for k in range(w)})
                cases.append({(k * (p.m // max(w, 1))) % p.m: (5 * k + 3) % p.order + 1
                              for k in range(w)})
                if w:
                    cases.append({k: 1 for k in range(w)})
            for e in cases:
                S = syndromes(f, e)
                half = bm_forward(f, S, bm_bound="half")
                full = bm_forward(f, S, bm_bound="full")
                self.assertEqual(half[0], full[0])
                self.assertEqual(half[4:], full[4:])
                self.assertEqual(decode(f, S), e)
        self.assertEqual(sum(update_top(r, 35, "full") + 1 for r in range(70)), 1925)
        self.assertEqual(sum(update_top(r, 35, "half") + 1 for r in range(70)), 1295)
        self.assertTrue(all(update_top(r, 35, "half") <= update_top(r, 35, "full")
                            for r in range(70)))

    def test_verifier_distribution(self):
        v = _verifier()
        if v is None:
            self.skipTest("needs VQCC_DATA_DIR and kickmix")
        import kickmix as km
        spec = v.ProblemSpecDQI.benchmark_instance(num_shots=SHOTS)
        tables = v.FieldTables(km.GF2Field(12))
        rng = np.random.default_rng(20261202)
        S, M, ph = v.sample_shots(spec, tables, rng, SHOTS)
        f = Field(FULL)
        bad = 0
        for s in range(SHOTS):
            bm_forward(f, S[s].tolist(), bm_bound="half")  # asserts the B1 bound on each step
            e, phase = decode_phase(f, S[s].tolist(), M[s].tolist())
            if phase != int(ph[s]):
                bad += 1
        self.assertEqual(bad, 0)


if __name__ == "__main__":
    unittest.main()
