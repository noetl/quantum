#!/usr/bin/env python3
"""Part A probe: Clifford position scan with R = Omega / Lam' mod Lam (classical, model level).

    nice -n 10 python scripts/dqi_clifford_scan_probe.py --shots 100000 --procs 8
    python scripts/dqi_clifford_scan_probe.py --costs

Claim checked.  If the scan held R = Omega * (Lam')^-1 mod Lam next to Lam, then at a root x_j of
Lam, R(x_j) = e_j (narrow sense, char 2: e_j = Omega(x_j) / Lam'(x_j); a nonzero scaling of Lam
cancels), so the DQI phase (-1)^<M_j, e_j> becomes (-1)^(flag_j * <M_j, R(x_j)>): CZs between the
zero-test flag (11 ANDs, deleted by MBU) and the bits of R(x_j), each classically conditioned on
an M_j bit.  Clifford apart from the zero test: 11 T per position.

Per shot (verifier distribution) the script checks
  * R(x_j) == e_j at every error position and Lam(x_j) == 0 there;
  * on a subsample, all 4095 positions: the root set is the error set, and the Clifford phase
    sum_j flag_j <M_j, R(x_j)> equals sum_j <M_j, e_j> for a random classical M;
  * Lam = E^2 + x O^2, gcd(E, O) = 1, Psi = x U^2 + V^2 == 1/Lam' mod Lam (U E + V O = 1);
  * statistics that size the reversible R computations: nu, deg E, deg O, O_0 == 0, the partial
    quotient degrees and step count of the half-size Euclid on (E, O);
and prints the cost table of every R / Psi route considered (``--costs`` prints only that).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402

# ---------------------------------------------------------------- polynomial helpers (low first)


def trim(a):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return a


def padd(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)])


def pmul(f, a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= f.mul(x, y)
    return trim(out)


def pscale(f, a, c):
    return trim([f.mul(c, x) for x in a])


def pdivmod(f, a, b):
    a, b = trim(a), trim(b)
    inv = f.inv(b[-1])
    q = [0] * max(0, len(a) - len(b) + 1)
    a = list(a)
    while len(trim(a)) >= len(b):
        a = trim(a)
        k = len(a) - len(b)
        c = f.mul(a[-1], inv)
        q[k] = c
        for i, y in enumerate(b):
            a[k + i] ^= f.mul(c, y)
    return trim(q), trim(a)


def pmod(f, a, b):
    return pdivmod(f, a, b)[1]


def pev(f, a, x):
    acc = 0
    for c in reversed(a):
        acc = f.mul(acc, x) ^ c
    return acc


def xgcd(f, a, b, quot_degs=None):
    """(g, u, v) with u a + v b = g; records the partial quotient degrees."""

    r0, r1, u0, u1, v0, v1 = trim(a), trim(b), [1], [], [], [1]
    while r1:
        q, r = pdivmod(f, r0, r1)
        if quot_degs is not None:
            quot_degs.append(len(q) - 1)
        r0, r1 = r1, r
        u0, u1 = u1, padd(u0, pmul(f, q, u1))
        v0, v1 = v1, padd(v0, pmul(f, q, v1))
    return r0, u0, v0


def fsqrt(f, a):
    for _ in range(f.p.degree - 1):
        a = f.mul(a, a)
    return a


def bm(f, S):
    """Textbook BM: (Lam, L), Lam_0 = 1."""

    C, B, L, m, b = [1], [1], 0, 1, 1
    for r in range(len(S)):
        d = 0
        for i in range(min(L, len(C) - 1) + 1):
            d ^= f.mul(C[i], S[r - i])
        if d == 0:
            m += 1
            continue
        coef = f.mul(d, f.inv(b))
        T = list(C)
        C = padd(C, [0] * m + pscale(f, B, coef))
        if 2 * L <= r:
            L, B, b, m = r + 1 - L, T, d, 1
        else:
            m += 1
    return trim(C), L


def sq_interleave(f, V, U):
    """x U^2 + V^2 (coefficients: even = V_i^2, odd = U_i^2)."""

    out = [0] * (2 * max(len(U), len(V)) + 2)
    for i, c in enumerate(V):
        out[2 * i] = f.mul(c, c)
    for i, c in enumerate(U):
        out[2 * i + 1] = f.mul(c, c)
    return trim(out)


# ---------------------------------------------------------------- per-shot checks

_PROBS = None


def work(task):
    seed, count, full_every = task
    p = Params()
    f = Field(p)
    from vqcc.dqi_slotfree_batch import sample

    rng = np.random.default_rng(seed)
    S_all, pos_all, _ = sample(f, rng, _PROBS, count)
    out = dict(shots=count, r_ok=0, r_bad=0, psi_ok=0, psi_bad=0, gcd_bad=0, phase_ok=0,
               phase_bad=0, roots_ok=0, roots_bad=0, o0_zero=0, nongeneric_euclid=0,
               nu=[0] * 36, degE=[0] * 19, degO=[0] * 19, qdeg=[0] * 20, steps=[0] * 40)
    xs = [f.exp[(p.order - j) % p.order] for j in range(p.m)]  # x_j = alpha^-j
    for k in range(count):
        S = [int(v) for v in S_all[k]]
        pos = [int(v) for v in pos_all[k] if v >= 0]
        Lam, _ = bm(f, S)
        nu = len(Lam) - 1
        out["nu"][nu] += 1
        if nu == 0:
            continue
        Om = []
        for kk in range(nu):
            acc = 0
            for i in range(kk + 1):
                acc ^= f.mul(Lam[i], S[kk - i])
            Om.append(acc)
        Om = trim(Om)
        dLam = trim([Lam[i] if i % 2 == 1 else 0 for i in range(1, len(Lam))])  # Lam'
        g, _, psi = xgcd(f, Lam, dLam)
        psi = pscale(f, pmod(f, psi, Lam), f.inv(g[0]))
        R = pmod(f, pmul(f, Om, psi), Lam)
        ok = True
        for j in pos:
            x = xs[j]
            e = f.mul(pev(f, Om, x), f.inv(pev(f, dLam, x)))
            if pev(f, Lam, x) != 0 or e == 0 or pev(f, R, x) != e:
                ok = False
                break
        out["r_ok" if ok else "r_bad"] += 1
        E = trim([fsqrt(f, Lam[i]) for i in range(0, len(Lam), 2)])
        O = trim([fsqrt(f, Lam[i]) for i in range(1, len(Lam), 2)])
        out["degE"][len(E) - 1] += 1
        out["degO"][max(0, len(O) - 1)] += 1
        if not O or O[0] == 0:
            out["o0_zero"] += 1
        if O:
            qd = []
            gg, U, V = xgcd(f, E, O, qd)
            if len(gg) != 1:
                out["gcd_bad"] += 1
            else:
                ci = f.inv(gg[0])
                U, V = pscale(f, U, ci), pscale(f, V, ci)
                psi2 = pmod(f, sq_interleave(f, V, U), Lam)
                out["psi_ok" if psi2 == psi else "psi_bad"] += 1
                for d in qd:
                    out["qdeg"][min(d, 19)] += 1
                out["steps"][min(len(qd), 39)] += 1
                if any(d != 1 for d in qd[1:]):
                    out["nongeneric_euclid"] += 1
        if full_every and k % full_every == 0:
            M = rng.integers(0, 1 << p.degree, size=p.m)
            roots, ph_c = set(), 0
            for j in range(p.m):
                x = xs[j]
                if pev(f, Lam, x) == 0:  # flag_j
                    roots.add(j)
                    ph_c ^= bin(pev(f, R, x) & int(M[j])).count("1") & 1
            out["roots_ok" if roots == set(pos) else "roots_bad"] += 1
            # verifier phase from the TRUE error values (recomputed from S via the error
            # positions: e solves the Vandermonde system; here Forney on the true positions,
            # which equals the true values because roots == positions and BM is exact)
            ph_v = 0
            for j in pos:
                x = xs[j]
                e = f.mul(pev(f, Om, x), f.inv(pev(f, dLam, x)))
                ph_v ^= bin(e & int(M[j])).count("1") & 1
            out["phase_ok" if ph_c == ph_v else "phase_bad"] += 1
    return out


def merge(a, b):
    if a is None:
        return b
    for k, v in b.items():
        a[k] = [x + y for x, y in zip(a[k], v)] if isinstance(v, list) else a[k] + v
    return a


# ---------------------------------------------------------------- cost table

MUL, INV, ZT = 42, 66, 11
POS = 4095
BASE = dict(Q=1770, T=676_398, scan=327_600)


def ratio(Q, T, base_ratio=9.5070):
    return base_ratio * (BASE["Q"] ** 2 * BASE["T"]) / (Q ** 2 * T)


def costs():
    scan_cliff = POS * ZT
    scan_psi = POS * (ZT + 12)
    save_r = BASE["scan"] - scan_cliff
    save_psi = BASE["scan"] - scan_psi
    # (a) extended in-place Omega (words 35..69 -> 0 by the key equation): per word 35 products
    #     + the 2-product rescale.  Per run (compute, or uncompute).
    ext = 35 * (35 + 2)
    # (b) Psi from the half-size Bezout of (E, O), as a fixed-schedule BM on u = O/E (36 terms):
    #     in-place series division, d-sums + updates with half windows, B's evaluator Theta,
    #     36 inverses.  Workspace u 36 + C 19 + B 19 = 74 words.
    sdiv = sum(min(k, 17) for k in range(1, 36))
    hbm = 2 * sum((r + 1) // 2 + 1 for r in range(36))
    theta = 18 * 19 // 2
    bez = sdiv + hbm + theta
    # (c) R = Omega * Psi mod Lam: schoolbook 35 x 37 product, top-aligned reduction (36 digits x
    #     (1 + 35)), barrel shifts of Lam; 72 words for the unreduced product.
    prod = 35 * 37 + 36 * 36
    shift = 2 * 6 * 36 * 12
    # (e) direct pair-coordinate R (= SolveO o SolveO), schoolbook, top-aligned O, out of place:
    #     W mod O 2 x 18 x 17, G = 1/E mod O (half-size BM ~450), H = r G mod O twice
    #     2 x (289 + 289), E H twice 2 x 306, exact O divisions 2 x 289.  In place additionally
    #     erases W: W ^= R O^2 mod Lam, 2 x 306 + 2 x 289.
    solve = 2 * 18 * 17 + 450 + 2 * (289 + 289) + 2 * 306 + 2 * 289
    erase = 2 * 306 + 2 * 289
    rows = []

    def row(name, scan_save, mul, inv, other, words, note):
        T = BASE["T"] - scan_save + 2 * (mul * MUL + inv * INV + other)
        Q = BASE["Q"] + 12 * words
        rows.append(dict(route=name, scan_saving=scan_save, products_per_run=mul,
                         inverses_per_run=inv, extra_words=words, T=T, Q=Q,
                         ratio=round(ratio(Q, T), 3), note=note))

    row("R-scan: ext. Omega + half Bezout + Omega*Psi mod Lam", save_r, ext + bez + prod, 37,
        shift, 74 + 72 - 35, "workspace 74 + 72 words minus the 35 freed syndrome words")
    row("  same, workspace free (lower bound of this route)", save_r, ext + bez + prod, 37,
        shift, 0, "ignores the 111 missing words")
    row("Psi-scan (23 T/pos): ext. Omega + half Bezout", save_psi, ext + bez, 36, 0, 74 - 35,
        "Psi (37 w) in the freed words, Bezout workspace extra")
    row("  same, workspace free", save_psi, ext + bez, 36, 0, 0, "lower bound")
    row("R-scan, SolveO x2 at Codex's CLAIMED 1,020 products, in place", save_r, 1020, 34,
        34 * ZT, 0, "= Part B gate (2); not demonstrated")
    row("R-scan, direct SolveO x2 (our schoolbook count) + erase W, in place", save_r,
        solve + erase, 19, shift, 54, "scratch G, H_e, H_o ~54 words")
    row("  same, scratch free", save_r, solve + erase, 19, shift, 0, "lower bound")
    return dict(scan_clifford=scan_cliff, scan_psi=scan_psi, saving_r=save_r,
                saving_psi=save_psi, ext_omega_products=ext, half_bezout_products=bez,
                omega_psi_modlam_products=prod, solveo2_products=solve, erase_products=erase,
                rows=rows)


def _init(probs):
    global _PROBS
    _PROBS = probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--full-every", type=int, default=250,
                    help="all-4095-position phase/root check every k-th shot")
    ap.add_argument("--costs", action="store_true", help="print only the cost table")
    ap.add_argument("--json")
    args = ap.parse_args()
    c = costs()
    if not args.costs:
        from dqi_slotfree_rates import weight_probs

        probs = weight_probs(Params())
        tasks, left, s = [], args.shots, 0
        while left > 0:
            n = min(args.chunk, left)
            tasks.append((args.seed * 1000 + s, n, args.full_every))
            left -= n
            s += 1
        t0, tot = time.time(), None
        with mp.Pool(args.procs, initializer=_init, initargs=(probs,)) as pool:
            for i, r in enumerate(pool.imap_unordered(work, tasks)):
                tot = merge(tot, r)
                if (i + 1) % 8 == 0:
                    print(f"{i + 1}/{len(tasks)} chunks, {time.time() - t0:.0f}s", flush=True)
        print(json.dumps(tot))
        if args.json:
            Path(args.json).expanduser().write_text(json.dumps(dict(stats=tot, costs=c), indent=1))
    for r in c["rows"]:
        print(f"{r['ratio']:7.3f}x  Q {r['Q']:5d}  T {r['T']:8d}  {r['route']}")
    if args.costs:
        print(json.dumps({k: v for k, v in c.items() if k != "rows"}))


if __name__ == "__main__":
    main()
