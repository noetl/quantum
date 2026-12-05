#!/usr/bin/env python3
"""Part B gate (2): Codex's SolveO (A O == B mod sigma) — correctness and product count.

    python scripts/dqi_solveo_probe.py --exhaustive 4 --t 4        # every square-free locator, GF(16)
    nice -n 10 python scripts/dqi_solveo_probe.py --shots 2000      # full instance, verifier shots

sigma = E^2 + x O^2 (char 2), d = deg O, gcd(E, O) = 1 for square-free sigma with sigma_0 != 0.
SolveO(B) = A with A O == B mod sigma, deg A < deg sigma:
    B = P O + r                (deg r < d)
    Q E^2 == r  (mod O)        (deg Q < d; E invertible mod O)
    A = P + x Q O + (r + Q E^2) / O
Applied twice it gives R = Omega / O^2 = Omega / sigma' mod sigma (the Part A scan polynomial).

Counting.  Every field product of a schoolbook step on the ACTUAL (trimmed) degrees is counted, so
the data-dependent alignment (deg O, deg B, quotient lengths) is treated as free: an
UNDERESTIMATE of any static circuit.  The modular inverse of E^2 mod O is an extended Euclid
on the actual degrees (remainder and one cofactor, one inverse per step).  Erasing B (needed for
an in-place B -> A unless a cleverer schedule exists) is counted separately: B ^= A O mod sigma.
Gate: both SolveO applications <= ~1,150 products on the full instance.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402


class Cnt:
    def __init__(self):
        self.mul = 0
        self.inv = 0


def trim(a):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return a


def padd(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)])


def pmul(f, c, a, b, sparse_b=False):
    a, b = trim(a), trim(b)
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if sparse_b and j % 2:  # E^2 has only even coefficients (structurally zero)
                continue
            c.mul += 1
            out[i + j] ^= f.mul(x, y)
    return trim(out)


def pdivmod(f, c, a, b):
    a, b = trim(a), trim(b)
    c.inv += 1
    inv = f.inv(b[-1])
    db = len(b) - 1
    a = a + [0]
    q = [0] * max(0, len(trim(a)) - db)
    for k in range(len(trim(a)) - 1 - db, -1, -1):
        dig = f.mul(a[k + db], inv)
        c.mul += 1
        q[k] = dig
        for i in range(db + 1):
            c.mul += 1
            a[k + i] ^= f.mul(dig, b[i])
    return trim(q), trim(a)


def inv_mod(f, c, a, m):
    """a^-1 mod m by the extended Euclid on actual degrees (remainders + one cofactor)."""

    r0, r1, s0, s1 = trim(m), trim(a), [], [1]
    while len(r1) > 1:
        q, r = pdivmod(f, c, r0, r1)
        r0, r1 = r1, r
        s0, s1 = s1, padd(s0, pmul(f, c, q, s1))
    if not r1:
        raise ZeroDivisionError("not invertible")
    c.inv += 1
    g = f.inv(r1[0])
    c.mul += len(s1)
    return trim([f.mul(g, x) for x in s1])


def fsqrt(f, a):
    for _ in range(f.p.degree - 1):
        a = f.mul(a, a)
    return a


def split(f, sig):
    E = trim([fsqrt(f, sig[i]) for i in range(0, len(sig), 2)])
    O = trim([fsqrt(f, sig[i]) for i in range(1, len(sig), 2)])
    return E, O


def solve_o(f, c, sig, E, O, B):
    E2 = [0] * (2 * len(E) - 1)
    for i, x in enumerate(E):
        E2[2 * i] = f.mul(x, x)  # squaring: linear (free)
    P, r = pdivmod(f, c, B, O)
    if len(O) == 1:  # d = 0: everything is 0 mod O
        Q = []
    else:
        E2m = pdivmod(f, c, E2, O)[1]
        G = inv_mod(f, c, E2m, O)
        Q = pdivmod(f, c, pmul(f, c, r, G), O)[1]
    QE2 = pmul(f, c, Q, E2, sparse_b=True)
    num = padd(r, QE2)
    D, rem = pdivmod(f, c, num, O)
    assert not rem, "r + Q E^2 not divisible by O"
    xQO = [0] + pmul(f, c, Q, O)
    return padd(padd(P, trim(xQO)), D)


def check(f, sig, B, A, O):
    c = Cnt()
    prod = pmul(f, c, A, O)
    return trim(pdivmod(f, c, prod, sig)[1]) == trim(pdivmod(f, c, B, sig)[1])


def erase_cost(f, sig, A, O):
    c = Cnt()
    prod = pmul(f, c, A, O)
    pdivmod(f, c, prod, sig)
    return c.mul, c.inv


def locator(f, roots):
    poly = [1]
    for x in roots:
        nxt = poly + [0]
        for i in range(len(poly)):
            nxt[i + 1] ^= f.mul(poly[i], x)
        poly = nxt
    return poly


def exhaustive(degree, t):
    """Every square-free locator prod (1 + X x) with <= t distinct nonzero X, every B basis vector
    (linearity) plus random B: SolveO(B) O == B mod sigma, deg A < deg sigma, and the inverse map
    A -> A O mod sigma returns B (bijection on deg < nu)."""

    p = Params(m=(1 << degree) - 1, n=2 * t, degree=degree)
    f = Field(p)
    rng = np.random.default_rng(1)
    nz = list(range(1, 1 << degree))
    count = bad = 0
    for k in range(1, t + 1):
        for roots in itertools.combinations(nz, k):
            sig = locator(f, roots)
            E, O = split(f, sig)
            nu = len(sig) - 1
            if not O:  # sigma = E^2: impossible for square-free (sigma' = O^2 != 0)
                bad += 1
                continue
            tests = [[0] * i + [1] for i in range(nu)] + [
                trim(rng.integers(0, 1 << degree, size=nu).tolist()) for _ in range(2)]
            for B in tests:
                c = Cnt()
                A = solve_o(f, c, sig, E, O, B)
                count += 1
                if len(A) > nu or not check(f, sig, B, A, O):
                    bad += 1
    return dict(field=f"GF(2^{degree})", t=t, cases=count, bad=bad)


def full(shots, seed):
    from dqi_clifford_scan_probe import bm
    from dqi_slotfree_rates import weight_probs
    from vqcc.dqi_slotfree_batch import sample

    p = Params()
    f = Field(p)
    rng = np.random.default_rng(seed)
    S_all, _, _ = sample(f, rng, weight_probs(p), shots)
    one, two, era, inv2, shared, bad = [], [], [], [], [], 0
    for k in range(shots):
        S = [int(v) for v in S_all[k]]
        sig, _ = bm(f, S)
        nu = len(sig) - 1
        if nu < 2:
            continue
        Om = []
        for kk in range(nu):
            acc = 0
            for i in range(kk + 1):
                acc ^= f.mul(sig[i], S[kk - i])
            Om.append(acc)
        E, O = split(f, sig)
        c1 = Cnt()
        C = solve_o(f, c1, sig, E, O, Om)
        c2 = Cnt()
        R = solve_o(f, c2, sig, E, O, C)
        if not (check(f, sig, Om, C, O) and check(f, sig, C, R, O)):
            bad += 1
        one.append(c1.mul)
        two.append(c1.mul + c2.mul)
        inv2.append(c1.inv + c2.inv)
        e1 = erase_cost(f, sig, C, O)
        e2 = erase_cost(f, sig, R, O)
        era.append(e1[0] + e2[0])
        cs = Cnt()
        E2 = [0] * (2 * len(E) - 1)
        for i, x in enumerate(E):
            E2[2 * i] = f.mul(x, x)
        if len(O) > 1:
            inv_mod(f, cs, pdivmod(f, cs, E2, O)[1], O)
        shared.append(cs.mul)
    a = np.array(two)
    return dict(shots=len(two), bad=bad, solveo1_mean=float(np.mean(one)),
                solveo2_mean=float(a.mean()), solveo2_max=int(a.max()), solveo2_min=int(a.min()),
                inverses2_mean=float(np.mean(inv2)), erase2_mean=float(np.mean(era)),
                in_place_total_mean=float(a.mean() + np.mean(era)),
                e2modO_plus_inverse_mean=float(np.mean(shared)),
                solveo2_shared_inverse_mean=float(a.mean() - np.mean(shared)), gate=1150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exhaustive", type=int, default=0, help="field degree for the exhaustive test")
    ap.add_argument("--t", type=int, default=4)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()
    if args.exhaustive:
        print(json.dumps(exhaustive(args.exhaustive, args.t)))
    if args.shots:
        print(json.dumps(full(args.shots, args.seed)))


if __name__ == "__main__":
    main()
