#!/usr/bin/env python3
"""Part B gate (1): right-to-left 'prepend' transducer on the continued-fraction (K-type) tape.

    python scripts/dqi_kprepend_probe.py --exhaustive 2:8 3:6 4:5     # field degree:length
    nice -n 10 python scripts/dqi_kprepend_probe.py --shots 200       # full instance, verifier shots

Tape.  A sequence s_0..s_{n-1} over GF(2^b) is F = sum s_r x^-(r+1); its continued fraction
F = 1/(b_1 + 1/(b_2 + ...)) is written block by block, a partial denominator
b = ell (x^d + q_{d-1} x^{d-1} + ... + q_0) of degree d as the 2d words
[0]*(d-1) + [ell, q_{d-1}, ..., q_0], the last block truncated to the precision left, and an
all-zero remainder when the tail vanishes.  ``encode`` is the reference (from scratch);
``--exhaustive`` checks it is a bijection on all q^n tapes.

Prepend.  K(s_r, s_{r+1}, ...) from (s_r, K(s_{r+1}, ...)): F' = (s_r + F)/x, i.e. the Moebius
map G0(z) = (z + s_r)/x pushed through the partial denominators of F (Raney / Gosper).  The
pushed map always has determinant ~x and stays in two families (derived in the narrow summary):

    A(lam, a):  z -> (lam z + a) / x        (a tail; no pending output)
    B(kap, rho): z -> kap x z / (1 + rho z) (may carry a constant: the last emitted block is
                                             'open', its constant term still pending)

Transitions per input block b (degree d, b = ell x + beta0 when d = 1); a merge consumes the next
block too:

    A, a = 0        emit open  x b / lam                                  -> B(1/lam, 0)
    A, a != 0, d>=2 emit x/a; emit (a^2/lam)(bt - bt0)/x, bt = b + lam/a  -> A(a^2/lam, a^2 bt0/lam)
    A, a != 0, d=1  c = beta0 + lam/a; emit x/a + lam/(a^2 ell); K = a^2 ell/lam
        c != 0      emit open K((ell/c) x + 1)                            -> B(K ell/c^2, 1/c)
        c == 0      merge: emit open K(1 + ell x b_next)                  -> B(K ell, 0)
    B, d >= 2       close (+0); bh = b + rho; emit (bh - bh0)/(kap x)     -> A(1/kap, bh0/kap)
    B, d = 1        open constant += kap/ell; c = beta0 + rho; K = ell/kap
        c != 0      emit open K((ell/c) x + 1)                            -> B(K ell/c^2, 1/c)
        c == 0      merge: emit open K(1 + ell x b_next)                  -> B(K ell, 0)

The word offset (output - input) is 0 in A and +2 in B: bounded, so an in-place streaming form
needs a 2-word buffer.  The end of the tape (partial last block, zero tail) is handled here by a
flush that applies the final state to the known part of the tail (exact series arithmetic) and
re-encodes it; that end cell is not reduced to word-level operations.

The script checks transducer == reference prepend on every (s_r, tape) for small fields and
lengths, and on all 70 rounds of full-instance shots, and counts the cases (per block visit) and
the field inversions / products of this formulation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402


def make_field(degree):
    return Field(Params(m=(1 << degree) - 1, n=2, degree=degree))


# ----------------------------------------------------------------------------- series helpers
# A tail series z is a list z[0..P-1] = coefficients of x^-1 .. x^-P (precision P).


def inv_series(f, c, P):
    """1/(c0 + c1 y + ...) to P terms (c0 != 0)."""

    i0 = f.inv(c[0])
    u = [0] * P
    for j in range(P):
        acc = 1 if j == 0 else 0
        for k in range(1, j + 1):
            if k < len(c):
                acc ^= f.mul(c[k], u[j - k])
        u[j] = f.mul(acc, i0)
    return u


def encode_tail(f, z, P):
    """K-tape (P words) of a tail known to precision P."""

    z = list(z[:P]) + [0] * max(0, P - len(z))
    tape = []
    while len(tape) < P:
        rem = P - len(tape)
        z = z[:rem]
        nzi = next((i for i, v in enumerate(z) if v), None)
        if nzi is None:
            tape += [0] * rem
            break
        d = nzi + 1
        c = z[nzi:]
        u = inv_series(f, c, rem - d + 1)  # 1/z = x^d * sum u_j x^-j, j <= rem - d known
        ell = u[0]
        il = f.inv(ell)
        blk = [0] * (d - 1) + [ell] + [f.mul(u[j], il) for j in range(1, d + 1) if j < len(u)]
        if rem < 2 * d:
            tape += blk[:rem]
            break
        tape += blk[: 2 * d]
        z = u[d + 1:]  # fractional part: coefficient of x^-(j-d) is u_j
    return tape


def encode(f, seq):
    return encode_tail(f, list(seq), len(seq))


def parse(tape):
    """complete blocks [(d, ell, [q_{d-1}..q_0])] and the partial tail words."""

    blocks, i, n = [], 0, len(tape)
    while i < n:
        j = i
        while j < n and tape[j] == 0:
            j += 1
        if j == n:
            return blocks, tape[i:]
        d = j - i + 1
        if i + 2 * d > n:
            return blocks, tape[i:]
        blocks.append((d, tape[j], list(tape[j + 1: i + 2 * d])))
        i += 2 * d
    return blocks, []


def raw(f, blk):
    """raw polynomial (low first) of a block."""

    d, ell, qs = blk
    poly = [f.mul(ell, q) for q in reversed(qs)] + [ell]
    return poly


def tail_series(f, words, P):
    """series of the tail encoded by a partial-block word list, to precision P = len(words)."""

    if not any(words):
        return [0] * P
    d = next(i for i, v in enumerate(words) if v) + 1
    ell = words[d - 1]
    qs = words[d:]
    c = [1] + qs  # b / (ell x^d) = 1 + q_{d-1} y + ... (known part)
    u = inv_series(f, c, P - d + 1)
    il = f.inv(ell)
    return [0] * (d - 1) + [f.mul(il, v) for v in u][: P - d + 1]


def poly_to_block(f, poly):
    d = len(poly) - 1
    ell = poly[-1]
    il = f.inv(ell)
    return [0] * (d - 1) + [ell] + [f.mul(il, poly[k]) for k in range(d - 1, -1, -1)]


# ----------------------------------------------------------------------------- transducer


class Out:
    def __init__(self, f):
        self.f = f
        self.polys = []  # emitted raw polys
        self.open = False

    def emit(self, poly, open_=False):
        assert not self.open, "emit while a block is open"
        self.polys.append(list(poly))
        self.open = open_

    def close(self, const):
        assert self.open
        self.polys[-1][0] ^= const
        self.open = False

    def words(self):
        w = []
        for p in self.polys:
            w += poly_to_block(self.f, p)
        return w


def prepend_stream(f, s, tape, stats=None):
    n = len(tape)
    blocks, tail = parse(tape)
    out = Out(f)
    st = ("A", 1, s)  # A(lam, a)
    i = 0
    mul, inv = f.mul, f.inv

    def rec(case):
        if stats is not None:
            stats[case] += 1

    while i < len(blocks):
        blk = blocks[i]
        d, ell, qs = blk
        b = raw(f, blk)
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if st[0] == "A":
            lam, a = st[1], st[2]
            if a == 0:
                rec("A0")
                il = inv(lam)
                out.emit([0] + [mul(il, v) for v in b], open_=True)
                st = ("B", il, 0)
                i += 1
                continue
            ia = inv(a)
            if d >= 2:
                rec("A1d2")
                out.emit([0, ia])
                bt = list(b)
                bt[0] ^= mul(lam, ia)
                k = mul(mul(a, a), inv(lam))
                out.emit([mul(k, v) for v in bt[1:]])
                st = ("A", k, mul(k, bt[0]))
                i += 1
                continue
            beta0 = b[0]
            c = beta0 ^ mul(lam, ia)
            out.emit([mul(mul(lam, mul(ia, ia)), inv(ell)), ia])
            K = mul(mul(mul(a, a), ell), inv(lam))
            if c != 0:
                rec("A1d1c")
                ic = inv(c)
                out.emit([K, mul(K, mul(ell, ic))], open_=True)
                st = ("B", mul(mul(K, ell), mul(ic, ic)), ic)
                i += 1
                continue
            if nxt is None:  # merge needs the next block: leave to the flush
                rec("A1d1m_end")
                st = ("Am", K, ell)
                i += 1
                break
            rec("A1d1m")
            bn = raw(f, nxt)
            out.emit([K] + [mul(mul(K, ell), v) for v in bn], open_=True)
            st = ("B", mul(K, ell), 0)
            i += 2
            continue
        kap, rho = st[1], st[2]
        bh = list(b)
        bh[0] ^= rho
        if d >= 2:
            rec("Bd2")
            out.close(0)
            ik = inv(kap)
            out.emit([mul(ik, v) for v in bh[1:]])
            st = ("A", ik, mul(ik, bh[0]))
            i += 1
            continue
        il = inv(ell)
        out.close(mul(kap, il))
        c = bh[0]
        K = mul(ell, inv(kap))
        if c != 0:
            rec("Bd1c")
            ic = inv(c)
            out.emit([K, mul(K, mul(ell, ic))], open_=True)
            st = ("B", mul(mul(K, ell), mul(ic, ic)), ic)
            i += 1
            continue
        if nxt is None:
            rec("Bd1m_end")
            st = ("Am", K, ell)
            i += 1
            break
        rec("Bd1m")
        bn = raw(f, nxt)
        out.emit([K] + [mul(mul(K, ell), v) for v in bn], open_=True)
        st = ("B", mul(K, ell), 0)
        i += 2
    # ---- flush: the rest of the input is a partial block / zero tail (or, after a pending merge,
    # the blocks from index i on plus the tail), known to precision P
    rest_words = []
    for blk in blocks[i:]:
        rest_words += [0] * (blk[0] - 1) + [blk[1]] + blk[2]
    rest_words += list(tail)
    P = len(rest_words)
    z = series_of_words(f, rest_words, P)
    done = len(out.words())
    remaining = n + 1 - done
    if stats is not None:
        stats["flush_" + st[0]] += 1
    if st[0] == "A":
        lam, a = st[1], st[2]
        g = [a] + [mul(lam, v) for v in z]  # (lam z + a)/x, precision P + 1
        return out.words() + encode_tail(f, g, P + 1)[:remaining]
    if st[0] == "Am":  # pending merge: remainder K(1 + ell x / z), z the tail (val <= -1)
        K, ell = st[1], st[2]
        # output so far ends with a closed block; next output = CF of 1/(K (1 + ell x / z))
        # = K^-1 z / (z + ell x) ... encode the tail T with 1/T = K + K ell x / z
        T = moebius_series(f, z, P, num=(1, 0), den=(K, mul(K, ell)), xpow=-1)
        return out.words() + encode_tail(f, T, remaining)[:remaining]
    kap, rho = st[1], st[2]
    # G(z) = kap x z / (1 + rho z): constant term kap z_1, tail known to precision P - 1
    g = series_kxz(f, z, P, kap, rho)
    w = out.words()
    if P >= 1:
        out.close(g[0])
        w = out.words()
        return w + encode_tail(f, g[1:], P - 1)[: n + 1 - len(w)]
    # P == 0: the open block's constant is beyond the precision
    return w[: n + 1]


def series_of_words(f, words, P):
    """series of the tail encoded by arbitrary K-words (complete blocks + partial), precision P."""

    blocks, tail = parse(words)
    z = tail_series(f, tail, len(tail)) if tail else []
    prec = len(tail)
    for blk in reversed(blocks):
        b = raw(f, blk)  # z_new = 1/(b + z): precision prec + 2d
        d = blk[0]
        newp = prec + 2 * d
        # 1/(b + z) = x^-d / ell * 1/(1 + (b_low + z)/(ell x^d))
        ell = blk[1]
        il = f.inv(ell)
        # c(y): (b + z) / (ell x^d) as a series in y = 1/x: coefficients
        c = [0] * (newp - d + 1)
        for k in range(d + 1):
            if d - k < len(c):
                c[d - k] ^= f.mul(b[k], il)
        for j, v in enumerate(z):  # z_j at x^-(j+1) -> y^(d + j + 1)
            if d + j + 1 < len(c):
                c[d + j + 1] ^= f.mul(v, il)
        u = inv_series(f, c, newp - d + 1)
        z = [0] * (d - 1) + [f.mul(il, v) for v in u][: newp - d + 1]
        z = (z + [0] * newp)[:newp]
        prec = newp
    return (z + [0] * P)[:P]


def series_kxz(f, z, P, kap, rho):
    """kap x z / (1 + rho z): returns [const, x^-1, ...], P terms (const first)."""

    # 1/(1 + rho z) = sum (rho z)^k ; compute w = z/(1 + rho z) to precision P
    one = [1] + [0] * P  # series in y: 1 + rho z(y) where z = sum z_j y^(j+1)
    den = [1] + [f.mul(rho, v) for v in z][:P]
    iv = inv_series(f, den, P + 1)
    zs = [0] + list(z[:P])  # z as series in y with y^0 coefficient 0
    w = [0] * (P + 1)
    for i, x in enumerate(zs):
        if x:
            for j in range(P + 1 - i):
                w[i + j] ^= f.mul(x, iv[j])
    # x w: coefficient of x^0 is w_1, of x^-k is w_{k+1}
    return [f.mul(kap, v) for v in w[1:P + 1]]


def moebius_series(f, z, P, num, den, xpow):
    """T with 1/T = K + K ell x / z (num/den params unused beyond K, Kl)."""

    K, Kl = den
    # 1/T = (K z + Kl x)/z  ->  T = z / (K z + Kl x) = (z/x) / (Kl + K z / x)
    zs = [0] + list(z[:P])  # y-series of z
    # z/x as y-series: coefficient y^(j+2) = z_j  -> shift by one more
    zx = [0] + zs  # y^0.. ; z/x = sum z_j y^(j+2)
    dd = [Kl] + [0] * (P + 1)
    for j in range(1, len(zx)):
        if j < len(dd):
            dd[j] ^= f.mul(K, zx[j])
    iv = inv_series(f, dd, P + 2)
    t = [0] * (P + 2)
    for i, x in enumerate(zx):
        if x:
            for j in range(P + 2 - i):
                t[i + j] ^= f.mul(x, iv[j])
    return t[1:]  # coefficients of x^-1, x^-2, ...


# ----------------------------------------------------------------------------- checks


def exhaustive(degree, n):
    f = make_field(degree)
    q = 1 << degree
    seen = set()
    bad = 0
    stats = Counter()
    for seq in itertools.product(range(q), repeat=n):
        tape = encode(f, seq)
        seen.add(tuple(tape))
        for s in range(q):
            ref = encode(f, (s,) + seq)
            got = prepend_stream(f, s, tape, stats)
            if got != ref:
                bad += 1
    return dict(field=f"GF(2^{degree})", n=n, tapes=q ** n, bijective=len(seen) == q ** n,
                prepend_checks=q ** (n + 1), bad=bad, cases=dict(stats))


def full(shots, seed):
    from dqi_slotfree_rates import weight_probs
    from vqcc.dqi_slotfree_batch import sample

    p = Params()
    f = Field(p)
    rng = np.random.default_rng(seed)
    S_all, _, _ = sample(f, rng, weight_probs(p), shots)
    stats = Counter()
    bad = 0
    rounds = 0
    for k in range(shots):
        S = [int(v) for v in S_all[k]]
        tape = encode(f, S[p.n - 1:])  # tape of the last symbol only... build right to left
        tape = [S[-1]] if False else encode(f, [S[-1]])
        for r in range(p.n - 2, -1, -1):
            got = prepend_stream(f, S[r], tape, stats)
            ref = encode(f, S[r:])
            rounds += 1
            if got != ref:
                bad += 1
                got = ref
            tape = got
    return dict(shots=shots, rounds=rounds, bad=bad, cases=dict(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exhaustive", nargs="*", default=[])
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    for spec in args.exhaustive:
        dg, n = map(int, spec.split(":"))
        print(json.dumps(exhaustive(dg, n)), flush=True)
    if args.shots:
        print(json.dumps(full(args.shots, args.seed)))


if __name__ == "__main__":
    main()
